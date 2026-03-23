from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Any


_TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fffA-Za-z0-9_]+")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _split_long_line(line: str, chunk_chars: int) -> list[str]:
    return [line[i : i + chunk_chars] for i in range(0, len(line), chunk_chars)] or [""]


def split_into_chunks(content: str, *, chunk_chars: int = 900, overlap_chars: int = 120) -> list[str]:
    text = content.strip()
    if not text:
        return []

    paragraphs: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if len(line) <= chunk_chars:
            paragraphs.append(line)
            continue
        paragraphs.extend(_split_long_line(line, chunk_chars))

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = paragraph if not current else f"{current}\n{paragraph}"
        if len(candidate) <= chunk_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            overlap = current[-overlap_chars:] if overlap_chars > 0 else ""
            current = f"{overlap}\n{paragraph}".strip()
            if len(current) > chunk_chars:
                chunks.extend(_split_long_line(current, chunk_chars))
                current = ""
        else:
            chunks.extend(_split_long_line(paragraph, chunk_chars))
            current = ""

    if current:
        chunks.append(current)

    return [chunk.strip() for chunk in chunks if chunk.strip()]


def _extract_query_terms(keyword: str) -> list[str]:
    normalized = keyword.strip().lower()
    if not normalized:
        return []

    terms: list[str] = []
    for token in _TOKEN_PATTERN.findall(normalized):
        if len(token) >= 2:
            terms.append(token)
        if re.fullmatch(r"[\u4e00-\u9fff]{3,}", token):
            terms.extend(token[i : i + 2] for i in range(len(token) - 1))

    deduped: list[str] = []
    for term in terms:
        if term not in deduped:
            deduped.append(term)
    return deduped[:24]


def ensure_index_db(index_file: Path) -> None:
    index_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(index_file)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(path, kind)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL,
                kind TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(path, kind, chunk_index)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_kind ON documents(kind)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_updated ON documents(updated_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON document_chunks(path)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_kind ON document_chunks(kind)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_updated ON document_chunks(updated_at)")
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts
            USING fts5(content, path UNINDEXED, kind UNINDEXED, chunk_index UNINDEXED)
            """
        )
        conn.commit()
    finally:
        conn.close()


def upsert_document(
    index_file: Path,
    *,
    path: str,
    kind: str,
    content: str,
    chunk_chars: int = 900,
    overlap_chars: int = 120,
) -> None:
    ensure_index_db(index_file)
    updated_at = now_iso()
    chunks = split_into_chunks(content, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
    conn = sqlite3.connect(index_file)
    try:
        conn.execute(
            """
            INSERT INTO documents(path, kind, content, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(path, kind)
            DO UPDATE SET content = excluded.content, updated_at = excluded.updated_at
            """,
            (path, kind, content, updated_at),
        )
        conn.execute("DELETE FROM document_chunks WHERE path = ? AND kind = ?", (path, kind))
        conn.execute("DELETE FROM document_chunks_fts WHERE path = ? AND kind = ?", (path, kind))
        for chunk_index, chunk in enumerate(chunks):
            conn.execute(
                """
                INSERT INTO document_chunks(path, kind, chunk_index, content, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (path, kind, chunk_index, chunk, updated_at),
            )
            conn.execute(
                """
                INSERT INTO document_chunks_fts(content, path, kind, chunk_index)
                VALUES (?, ?, ?, ?)
                """,
                (chunk, path, kind, chunk_index),
            )
        conn.commit()
    finally:
        conn.close()


def get_document_chunks(index_file: Path, *, path: str, kind: str) -> list[dict[str, Any]]:
    ensure_index_db(index_file)
    conn = sqlite3.connect(index_file)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT path, kind, chunk_index, content, updated_at
            FROM document_chunks
            WHERE path = ? AND kind = ?
            ORDER BY chunk_index ASC
            """,
            (path, kind),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def delete_document(index_file: Path, *, path: str, kind: str | None = None) -> None:
    ensure_index_db(index_file)
    conn = sqlite3.connect(index_file)
    try:
        if kind is None:
            conn.execute("DELETE FROM documents WHERE path = ?", (path,))
            conn.execute("DELETE FROM document_chunks WHERE path = ?", (path,))
            conn.execute("DELETE FROM document_chunks_fts WHERE path = ?", (path,))
        else:
            conn.execute("DELETE FROM documents WHERE path = ? AND kind = ?", (path, kind))
            conn.execute("DELETE FROM document_chunks WHERE path = ? AND kind = ?", (path, kind))
            conn.execute("DELETE FROM document_chunks_fts WHERE path = ? AND kind = ?", (path, kind))
        conn.commit()
    finally:
        conn.close()


def delete_missing_documents(index_file: Path, root: Path) -> int:
    ensure_index_db(index_file)
    conn = sqlite3.connect(index_file)
    removed = 0
    try:
        rows = conn.execute("SELECT path, kind FROM documents").fetchall()
        for path, kind in rows:
            if not (root / path).exists():
                conn.execute("DELETE FROM documents WHERE path = ? AND kind = ?", (path, kind))
                conn.execute("DELETE FROM document_chunks WHERE path = ? AND kind = ?", (path, kind))
                conn.execute("DELETE FROM document_chunks_fts WHERE path = ? AND kind = ?", (path, kind))
                removed += 1
        conn.commit()
    finally:
        conn.close()
    return removed


def search_documents(index_file: Path, keyword: str, top_k: int = 10) -> list[dict[str, Any]]:
    ensure_index_db(index_file)
    conn = sqlite3.connect(index_file)
    conn.row_factory = sqlite3.Row
    terms = _extract_query_terms(keyword)
    if not terms:
        return recent_documents(index_file, top_k=top_k)

    try:
        rows: list[sqlite3.Row] = []
        fts_query = " OR ".join(f'"{term}"' for term in terms)
        try:
            rows = conn.execute(
                """
                SELECT path, kind, chunk_index, content, updated_at, bm25(document_chunks_fts) AS rank
                FROM document_chunks_fts
                WHERE document_chunks_fts MATCH ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_query, top_k),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []

        if rows:
            results = [dict(row) for row in rows]
            for item in results:
                item["_score"] = 1.0 / (1.0 + abs(float(item.pop("rank", 0.0))))
            return results

        where = " OR ".join("content LIKE ?" for _ in terms)
        rows = conn.execute(
            f"""
            SELECT path, kind, chunk_index, content, updated_at
            FROM document_chunks
            WHERE {where}
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            tuple(f"%{term}%" for term in terms) + (top_k * 3,),
        ).fetchall()
        scored: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            content = str(item.get("content", "")).lower()
            item["_score"] = float(sum(content.count(term) for term in terms))
            if item["_score"] > 0:
                scored.append(item)
        scored.sort(key=lambda entry: float(entry.get("_score", 0.0)), reverse=True)
        return scored[:top_k]
    finally:
        conn.close()


def recent_documents(index_file: Path, top_k: int = 10) -> list[dict[str, Any]]:
    ensure_index_db(index_file)
    conn = sqlite3.connect(index_file)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT path, kind, chunk_index, content, updated_at
            FROM document_chunks
            ORDER BY updated_at DESC, path ASC, chunk_index ASC
            LIMIT ?
            """,
            (top_k,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def index_stats(index_file: Path) -> dict[str, int]:
    ensure_index_db(index_file)
    conn = sqlite3.connect(index_file)
    try:
        total = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunk_total = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
        chapter_count = conn.execute(
            "SELECT COUNT(DISTINCT path) FROM documents WHERE kind = 'chapter'"
        ).fetchone()[0]
        setting_count = conn.execute(
            "SELECT COUNT(DISTINCT path) FROM documents WHERE kind = 'setting'"
        ).fetchone()[0]
        outline_count = conn.execute(
            "SELECT COUNT(DISTINCT path) FROM documents WHERE kind = 'outline'"
        ).fetchone()[0]
        return {
            "documents": int(total),
            "chunks": int(chunk_total),
            "chapter_files": int(chapter_count),
            "setting_files": int(setting_count),
            "outline_files": int(outline_count),
        }
    finally:
        conn.close()
