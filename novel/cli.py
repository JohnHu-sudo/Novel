from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import yaml

from .backends import (
    cosine_similarity,
    embed_texts,
    generate_text,
    has_embedding_backend,
    has_llm_backend,
    has_rerank_backend,
    rerank_scores,
)
from .config import default_config, load_config, validate_config
from .project import detect_project_root, init_project
from .runtime import (
    delete_missing_documents,
    index_stats,
    now_iso,
    recent_documents,
    search_documents,
    upsert_document,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="novel", description="Novel CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Initialize a single-book project")
    init_parser.add_argument("name", help="Book name / directory name")
    init_parser.add_argument("--force", action="store_true", help="Allow existing directory")
    init_parser.set_defaults(func=_handle_init)

    config_parser = subparsers.add_parser("config", help="Config commands")
    config_sub = config_parser.add_subparsers(dest="config_cmd", required=True)
    config_sub.add_parser("check", help="Validate config.yaml").set_defaults(func=_handle_config_check)

    setting_parser = subparsers.add_parser("setting", help="Setting layer commands")
    setting_sub = setting_parser.add_subparsers(dest="setting_cmd", required=True)
    setting_sub.add_parser("build", help="Create or fill setting files").set_defaults(func=_handle_setting_build)
    setting_sub.add_parser("sync", help="Sync setting to runtime state/index").set_defaults(func=_handle_setting_sync)

    plan_parser = subparsers.add_parser("plan", help="Plan layer commands")
    plan_sub = plan_parser.add_subparsers(dest="plan_cmd", required=True)
    p0 = plan_sub.add_parser("idea", help="Generate top-level outlines from one idea")
    p0.add_argument("--idea", required=True, help="One-sentence novel idea")
    p0.add_argument("--genre", default="", help="Optional genre hint")
    p0.add_argument("--tone", default="", help="Optional tone hint")
    p0.add_argument("--target-volumes", type=int, default=3, help="Target volume count hint")
    p0.add_argument("--overwrite", action="store_true", help="overwrite existing outline files")
    p0.set_defaults(func=_handle_plan_idea)
    p1 = plan_sub.add_parser("volumes", help="Generate volume outlines")
    p1.add_argument("range", metavar="RANGE", help="1 or 1-3")
    p1.add_argument("--overwrite", action="store_true", help="overwrite existing files")
    p1.set_defaults(func=_handle_plan_volumes)
    p2 = plan_sub.add_parser("stories", help="Generate story units")
    p2.add_argument("range", metavar="RANGE", help="1 or 1-3")
    p2.add_argument("--overwrite", action="store_true", help="overwrite existing files")
    p2.add_argument("--allow-fallback", action="store_true", help="allow generating fallback stories when the volume outline is empty")
    p2.set_defaults(func=_handle_plan_stories)
    p3 = plan_sub.add_parser("chapters", help="Generate chapter beats")
    p3.add_argument("range", metavar="RANGE", help="1 or 1-3")
    p3.add_argument("--overwrite", action="store_true", help="overwrite existing files")
    p3.set_defaults(func=_handle_plan_chapters)
    p4 = plan_sub.add_parser("backfill", help="Backfill chapter contracts and scenes")
    p4.add_argument("range", metavar="RANGE", help="1 or 1-3")
    p4.add_argument("--overwrite", action="store_true", help="overwrite existing brief/scene fields")
    p4.set_defaults(func=_handle_plan_backfill)

    write_parser = subparsers.add_parser("write", help="Write chapter(s)")
    write_parser.add_argument("range", metavar="RANGE", help="1 or 10-12")
    write_parser.add_argument("--fast", action="store_true")
    write_parser.add_argument("--minimal", action="store_true")
    write_parser.add_argument("--dry-run", action="store_true")
    write_parser.add_argument("--no-rag", action="store_true")
    write_parser.add_argument("--skip-existing", action="store_true")
    write_parser.set_defaults(func=_handle_write)

    validate_parser = subparsers.add_parser("validate", help="Validation commands")
    validate_sub = validate_parser.add_subparsers(dest="validate_cmd", required=True)
    validate_sub.add_parser("setting", help="Validate settings").set_defaults(func=_handle_validate_setting)
    validate_sub.add_parser("outline", help="Validate outline").set_defaults(func=_handle_validate_outline)
    vc = validate_sub.add_parser("consistency", help="Validate chapter consistency")
    vc.add_argument("range", metavar="RANGE", help="1 or 1-50")
    vc.set_defaults(func=_handle_validate_consistency)

    review_parser = subparsers.add_parser("review", help="Quality review")
    review_parser.add_argument("range", metavar="RANGE", help="1 or 1-10")
    review_parser.add_argument("--focus", metavar="CHECKER")
    review_parser.set_defaults(func=_handle_review)

    polish_txt_parser = subparsers.add_parser("polish-txt", help="Polish markdown chapters into plain txt files")
    polish_txt_parser.add_argument("path", help="Project root or chapters directory")
    polish_txt_parser.set_defaults(func=_handle_polish_txt)

    query_parser = subparsers.add_parser("query", help="Runtime query")
    query_parser.add_argument("question", help="Natural-language query")
    query_parser.add_argument("--top-k", type=int, default=10)
    query_parser.add_argument("--raw", action="store_true")
    query_parser.set_defaults(func=_handle_query)

    auto_parser = subparsers.add_parser("autopilot", help="Loop small-batch generation")
    auto_parser.add_argument("--target-chapters", type=int, default=None)
    auto_parser.add_argument("--target-words", type=int, default=None)
    auto_parser.add_argument("--batch-size", type=int, default=None)
    auto_parser.add_argument("--max-rounds", type=int, default=None)
    auto_parser.add_argument("--with-review", action="store_true")
    auto_parser.set_defaults(func=_handle_autopilot)

    pipeline_parser = subparsers.add_parser("pipeline", help="Run the top-level pipeline agent")
    pipeline_parser.add_argument("--idea", default="", help="Core novel idea")
    pipeline_parser.add_argument("--genre", default="", help="Optional genre hint")
    pipeline_parser.add_argument("--tone", default="", help="Optional tone hint")
    pipeline_parser.add_argument("--style", default="", help="Optional style hint")
    pipeline_parser.add_argument("--target-volumes", type=int, default=None, help="Target volume count")
    pipeline_parser.add_argument("--target-chapters", type=int, default=None, help="Target chapter count to generate/write")
    pipeline_parser.add_argument("--with-review", action="store_true", help="Run review after writing chapters")
    pipeline_parser.add_argument("--with-polish-txt", action="store_true", help="Export plain txt after writing chapters")
    pipeline_parser.add_argument("--continue-writing", action="store_true", help="Inspect current project files, build document memory, and continue from the next needed step")
    pipeline_parser.add_argument("--restart", action="store_true", help="Ignore saved pipeline state and restart from step 1")
    pipeline_parser.set_defaults(func=_handle_pipeline)

    subparsers.add_parser("resume", help="Resume last task").set_defaults(func=_handle_resume)
    subparsers.add_parser("dashboard", help="Reserved dashboard command").set_defaults(func=_handle_dashboard)

    rag_parser = subparsers.add_parser("rag", help="RAG maintenance commands")
    rag_sub = rag_parser.add_subparsers(dest="rag_cmd", required=True)
    rr = rag_sub.add_parser("rebuild", help="Rebuild index")
    rr.add_argument("range", metavar="RANGE", help="1, 1-10, or all")
    rr.set_defaults(func=_handle_rag_rebuild)
    rag_sub.add_parser("stats", help="Show index stats").set_defaults(func=_handle_rag_stats)
    rag_sub.add_parser("gc", help="Clean stale index entries").set_defaults(func=_handle_rag_gc)

    return parser


def _parse_range(value: str, *, allow_all: bool = False) -> list[int] | str:
    token = value.strip().lower()
    if allow_all and token == "all":
        return "all"
    if re.fullmatch(r"\d+", token):
        return [int(token)]
    m = re.fullmatch(r"(\d+)-(\d+)", token)
    if not m:
        raise ValueError(f"Invalid range: {value}")
    start = int(m.group(1))
    end = int(m.group(2))
    if start > end:
        raise ValueError(f"Range start must be <= end: {value}")
    return list(range(start, end + 1))


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists() or path.read_text(encoding="utf-8").strip() == "":
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _dump_yaml(path: Path, data: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _strip_markdown_to_plain_text(text: str) -> str:
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"^```[^\n]*\n", "", raw, flags=re.MULTILINE)
    raw = raw.replace("\n```", "\n")
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        stripped = re.sub(r"^#{1,6}\s*", "", stripped)
        stripped = re.sub(r"^>\s*", "", stripped)
        stripped = re.sub(r"^[-*+]\s+", "", stripped)
        stripped = re.sub(r"^\d+\.\s+", "", stripped)
        stripped = re.sub(r"`([^`]*)`", r"\1", stripped)
        stripped = re.sub(r"\*\*([^*]+)\*\*", r"\1", stripped)
        stripped = re.sub(r"\*([^*]+)\*", r"\1", stripped)
        stripped = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", stripped)
        stripped = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", stripped)
        lines.append(stripped)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + ("\n" if text.strip() else "")


def _polish_text_to_txt(cfg: dict[str, Any], text: str) -> tuple[str, bool]:
    plain = _strip_markdown_to_plain_text(text)
    if not plain.strip() or not has_llm_backend(cfg):
        return plain, False
    llm_cfg = dict(cfg.get("llm", {}))
    llm_cfg["timeout_seconds"] = min(max(45, int(llm_cfg.get("timeout_seconds", 180))), 90)
    llm_cfg["retries"] = min(max(0, int(llm_cfg.get("retries", 2))), 1)
    llm_cfg["max_tokens"] = min(max(1800, int(llm_cfg.get("max_tokens", 3200))), 2600)
    polish_cfg = dict(cfg)
    polish_cfg["llm"] = llm_cfg
    polished = generate_text(
        polish_cfg,
        system_prompt=(
            "You are a Chinese fiction copy editor. "
            "Polish the text into clean Chinese plain text only. "
            "Fix typos, wrong characters, malformed phrases, punctuation, and obvious awkward wording. "
            "Preserve plot facts, order, paragraph structure, names, and meaning. "
            "Do not add scenes, do not delete important content, do not output markdown."
        ),
        user_prompt=(
            "Rewrite the following chapter as clean Chinese plain text for TXT export.\n"
            "Rules:\n"
            "1) Output plain text only.\n"
            "2) Keep the chapter content and paragraph order unchanged.\n"
            "3) Fix错字、假字、乱码、病句和重复啰嗦的小问题。\n"
            "4) Remove markdown markers such as #, -, >, and code fences.\n\n"
            f"Chapter source:\n{_truncate(plain, 8000)}"
        ),
        max_tokens=int(llm_cfg["max_tokens"]),
        timeout_seconds=int(llm_cfg["timeout_seconds"]),
    )
    polished = _strip_markdown_to_plain_text(_strip_fenced_block(polished))
    return polished or plain, True


def _resolve_polish_txt_paths(target: Path) -> tuple[Path, Path, dict[str, Any]]:
    resolved = target.resolve()
    try:
        project_paths = detect_project_root(resolved)
        cfg = load_config(project_paths.config_file)
        output_dir = project_paths.root / "chapters_txt"
        return project_paths.chapters, output_dir, cfg
    except Exception:
        pass
    if resolved.is_dir() and resolved.name.lower() == "chapters":
        try:
            project_paths = detect_project_root(resolved.parent)
            cfg = load_config(project_paths.config_file)
            output_dir = project_paths.root / "chapters_txt"
            return resolved, output_dir, cfg
        except Exception:
            cfg = default_config()
            return resolved, resolved.parent / "chapters_txt", cfg
    if resolved.is_dir():
        cfg = default_config()
        return resolved, resolved.parent / "chapters_txt", cfg
    raise RuntimeError(f"Path does not exist or is not a directory: {resolved}")


def _default_state() -> dict[str, Any]:
    return {
        "version": 2,
        "synced_at": "",
        "characters": [],
        "factions": [],
        "timeline": [],
        "cheats": [],
        "chapter_facts": [],
    }


def _load_state(path: Path) -> dict[str, Any]:
    state = _default_state()
    if not path.exists():
        return state
    try:
        loaded = json.loads(path.read_text(encoding="utf-8") or "{}")
    except Exception:
        return state
    if not isinstance(loaded, dict):
        return state
    state.update({k: v for k, v in loaded.items() if v is not None})
    for key in ("characters", "factions", "timeline", "cheats", "chapter_facts"):
        if not isinstance(state.get(key), list):
            state[key] = []
    return state


def _normalize_text_value(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _slugify_identifier(value: str, fallback: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return base or fallback


def _merge_list_field(existing: Any, incoming: Any) -> list[Any]:
    merged: list[Any] = []
    for source in (existing, incoming):
        if not isinstance(source, list):
            continue
        for item in source:
            if item not in merged:
                merged.append(item)
    return merged


def _merge_relation_lists(existing: Any, incoming: Any) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for source in (existing, incoming):
        if not isinstance(source, list):
            continue
        for rel in source:
            if not isinstance(rel, dict):
                continue
            target = _normalize_text_value(rel.get("target"))
            rel_type = _normalize_text_value(rel.get("type"))
            note = _normalize_text_value(rel.get("note"))
            if not target and not rel_type:
                continue
            key = (target, rel_type, note)
            if key in seen:
                continue
            seen.add(key)
            clean = {"target": target, "type": rel_type}
            if note:
                clean["note"] = note
            merged.append(clean)
    return merged


def _merge_record(existing: dict[str, Any], incoming: dict[str, Any], *, list_keys: set[str] | None = None) -> dict[str, Any]:
    merged = dict(existing)
    list_keys = list_keys or set()
    for key, value in incoming.items():
        if value is None:
            continue
        if isinstance(value, str):
            value = value.strip()
            if not value:
                continue
        if key == "relations":
            merged[key] = _merge_relation_lists(existing.get(key), value)
            continue
        if key in list_keys:
            merged[key] = _merge_list_field(existing.get(key), value)
            continue
        merged[key] = value
    return merged


def _ensure_factions_from_characters(characters: list[dict[str, Any]], existing_factions: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_faction(item: Any) -> None:
        if isinstance(item, dict):
            name = _normalize_text_value(item.get("name"))
            if not name:
                return
            key = name.casefold()
            if key in seen:
                return
            seen.add(key)
            clean = {"name": name}
            for extra_key in ("role", "goal", "status", "note"):
                extra_val = _normalize_text_value(item.get(extra_key))
                if extra_val:
                    clean[extra_key] = extra_val
            merged.append(clean)
        else:
            name = _normalize_text_value(item)
            if not name:
                return
            key = name.casefold()
            if key in seen:
                return
            seen.add(key)
            merged.append({"name": name})

    for faction in existing_factions or []:
        add_faction(faction)
    for character in characters:
        add_faction(character.get("faction"))

    return merged


def _normalize_timeline_event(event: dict[str, Any], chapter_no: int) -> dict[str, Any] | None:
    summary = _normalize_text_value(event.get("summary") or event.get("event") or event.get("title"))
    if not summary:
        return None
    event_chapter = event.get("chapter")
    try:
        normalized_chapter = int(event_chapter) if event_chapter is not None else int(chapter_no)
    except Exception:
        normalized_chapter = int(chapter_no)
    event_id = _normalize_text_value(event.get("id")) or f"chapter-{normalized_chapter:04d}-{_slugify_identifier(summary, 'event')}"
    normalized = {
        "id": event_id,
        "chapter": normalized_chapter,
        "summary": summary,
    }
    for key in ("type", "impact", "location", "time"):
        value = _normalize_text_value(event.get(key))
        if value:
            normalized[key] = value
    actors = _merge_list_field([], event.get("actors"))
    if actors:
        normalized["actors"] = actors
    return normalized


def _merge_state(base_state: dict[str, Any], delta: dict[str, Any], *, chapter_no: int | None = None) -> dict[str, Any]:
    state = _default_state()
    state.update(base_state if isinstance(base_state, dict) else {})

    characters_by_id: dict[str, dict[str, Any]] = {}
    for item in state.get("characters", []):
        if not isinstance(item, dict):
            continue
        item_id = _normalize_text_value(item.get("id"))
        if item_id:
            characters_by_id[item_id] = dict(item)
    for item in delta.get("characters", []):
        if not isinstance(item, dict):
            continue
        item_id = _normalize_text_value(item.get("id")) or _slugify_identifier(_normalize_text_value(item.get("name")), "character")
        incoming = dict(item)
        incoming["id"] = item_id
        existing = characters_by_id.get(item_id, {})
        characters_by_id[item_id] = _merge_record(existing, incoming, list_keys={"skills"})
    state["characters"] = list(characters_by_id.values())

    cheats_by_id: dict[str, dict[str, Any]] = {}
    for item in state.get("cheats", []):
        if not isinstance(item, dict):
            continue
        item_id = _normalize_text_value(item.get("id"))
        if item_id:
            cheats_by_id[item_id] = dict(item)
    for item in delta.get("cheats", []):
        if not isinstance(item, dict):
            continue
        item_id = _normalize_text_value(item.get("id")) or _slugify_identifier(_normalize_text_value(item.get("name")), "cheat")
        incoming = dict(item)
        incoming["id"] = item_id
        existing = cheats_by_id.get(item_id, {})
        cheats_by_id[item_id] = _merge_record(existing, incoming, list_keys={"rules"})
    state["cheats"] = list(cheats_by_id.values())

    factions = _merge_list_field(state.get("factions", []), delta.get("factions", []))
    state["factions"] = _ensure_factions_from_characters(state["characters"], factions)

    timeline_by_id: dict[str, dict[str, Any]] = {}
    for item in state.get("timeline", []):
        if not isinstance(item, dict):
            continue
        normalized = _normalize_timeline_event(item, int(item.get("chapter") or 0 or chapter_no or 0))
        if normalized:
            timeline_by_id[normalized["id"]] = normalized
    for item in delta.get("timeline", []):
        if not isinstance(item, dict):
            continue
        normalized = _normalize_timeline_event(item, int(chapter_no or 0))
        if normalized:
            timeline_by_id[normalized["id"]] = _merge_record(timeline_by_id.get(normalized["id"], {}), normalized, list_keys={"actors"})
    state["timeline"] = sorted(timeline_by_id.values(), key=lambda item: (int(item.get("chapter", 0)), _normalize_text_value(item.get("id"))))

    state["version"] = 2
    state["synced_at"] = now_iso()
    return state


def _save_state(paths, state: dict[str, Any]) -> None:
    paths.state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    upsert_document(paths.index_file, path=str(paths.state_file.relative_to(paths.root)), kind="runtime", content=json.dumps(state, ensure_ascii=False, indent=2))


def _write_log(log_dir: Path, prefix: str, content: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = log_dir / f"{prefix}-{ts}.md"
    out.write_text(content, encoding="utf-8")
    return out


def _pipeline_state_file(paths) -> Path:
    return paths.runtime / "pipeline_state.json"


def _pipeline_max_tokens(cfg: dict[str, Any]) -> int:
    _ = cfg
    return 65536


def _pipeline_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    merged = dict(cfg)
    llm_cfg = dict(cfg.get("llm", {}))
    llm_cfg["max_tokens"] = _pipeline_max_tokens(cfg)
    llm_cfg["timeout_seconds"] = max(int(llm_cfg.get("timeout_seconds", 180) or 180), 180)
    merged["llm"] = llm_cfg
    return merged


def _pipeline_inputs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "idea": str(args.idea).strip(),
        "genre": str(getattr(args, "genre", "") or "").strip(),
        "tone": str(getattr(args, "tone", "") or "").strip(),
        "style": str(getattr(args, "style", "") or "").strip(),
        "target_volumes": int(getattr(args, "target_volumes", 0) or 0),
        "target_chapters": int(getattr(args, "target_chapters", 0) or 0),
        "target_volumes_explicit": getattr(args, "target_volumes", None) is not None,
        "target_chapters_explicit": getattr(args, "target_chapters", None) is not None,
        "with_review": bool(getattr(args, "with_review", False)),
        "with_polish_txt": bool(getattr(args, "with_polish_txt", False)),
        "continue_writing": bool(getattr(args, "continue_writing", False)),
    }


def _config_target_volumes(cfg: dict[str, Any]) -> int:
    project = cfg.get("project", {}) if isinstance(cfg.get("project"), dict) else {}
    pipeline_cfg = project.get("pipeline", {}) if isinstance(project.get("pipeline"), dict) else {}
    autopilot_cfg = project.get("autopilot", {}) if isinstance(project.get("autopilot"), dict) else {}
    for source in (pipeline_cfg, autopilot_cfg, project):
        try:
            value = int(source.get("target_volumes", 0) or 0)
        except Exception:
            value = 0
        if value > 0:
            return value
    return 0


def _config_target_chapters(cfg: dict[str, Any]) -> int:
    project = cfg.get("project", {}) if isinstance(cfg.get("project"), dict) else {}
    pipeline_cfg = project.get("pipeline", {}) if isinstance(project.get("pipeline"), dict) else {}
    autopilot_cfg = project.get("autopilot", {}) if isinstance(project.get("autopilot"), dict) else {}
    for source in (pipeline_cfg, autopilot_cfg, project):
        try:
            value = int(source.get("target_chapters", 0) or 0)
        except Exception:
            value = 0
        if value > 0:
            return value
    return 0


def _load_raw_config_file(config_file: Path) -> dict[str, Any]:
    if not config_file.exists():
        return {}
    try:
        loaded = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _config_has_explicit_path(raw_cfg: dict[str, Any], dotted_path: str) -> bool:
    cur: Any = raw_cfg
    for part in dotted_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur.get(part)
    return True


def _nested_value(data: dict[str, Any], dotted_path: str) -> Any:
    cur: Any = data
    for part in dotted_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur.get(part)
    return cur


def _config_has_nondefault_target(raw_cfg: dict[str, Any], dotted_path: str) -> bool:
    if not _config_has_explicit_path(raw_cfg, dotted_path):
        return False
    raw_value = _nested_value(raw_cfg, dotted_path)
    default_value = _nested_value(default_config(), dotted_path)
    return raw_value != default_value


def _infer_target_volumes(paths, saved_inputs: dict[str, Any] | None = None) -> int:
    if isinstance(saved_inputs, dict):
        try:
            value = int(saved_inputs.get("target_volumes", 0) or 0)
            if value > 0:
                return value
        except Exception:
            pass
    candidates: list[int] = []
    for pattern in ("volume-*.md", "volume-*-stories.yml", "volume-*-chapters.yml"):
        for path in paths.outline.glob(pattern):
            match = re.search(r"volume-(\d+)", path.name)
            if match:
                candidates.append(int(match.group(1)))
    return max(candidates) if candidates else 1


def _infer_target_chapters(paths, saved_inputs: dict[str, Any] | None = None) -> int:
    if isinstance(saved_inputs, dict):
        try:
            value = int(saved_inputs.get("target_chapters", 0) or 0)
            if value > 0:
                return value
        except Exception:
            pass
    candidates: list[int] = _existing_chapter_numbers(paths.chapters)
    for path in paths.outline.glob("volume-*-chapters.yml"):
        chapters = _load_yaml(path).get("chapters", [])
        if not isinstance(chapters, list):
            continue
        for item in chapters:
            if not isinstance(item, dict):
                continue
            try:
                number = int(item.get("chapter", 0) or 0)
            except Exception:
                number = 0
            if number > 0:
                candidates.append(number)
    if not candidates:
        return 1
    return max(candidates) + 1


def _max_planned_chapter(paths) -> int:
    maximum = 0
    for path in paths.outline.glob("volume-*-chapters.yml"):
        chapters = _load_yaml(path).get("chapters", [])
        if not isinstance(chapters, list):
            continue
        for item in chapters:
            if not isinstance(item, dict):
                continue
            try:
                number = int(item.get("chapter", 0) or 0)
            except Exception:
                number = 0
            if number > maximum:
                maximum = number
    return maximum


def _infer_pipeline_idea(paths, saved_inputs: dict[str, Any] | None = None) -> str:
    if isinstance(saved_inputs, dict):
        idea = str(saved_inputs.get("idea", "") or "").strip()
        if idea:
            return idea
    for path in (
        paths.outline / "global-outline.md",
        paths.setting / "plot_blueprint.md",
        paths.setting / "world.md",
    ):
        if not path.exists():
            continue
        text = _strip_markdown_to_plain_text(_read_text(path)).strip()
        if text:
            return _truncate(text.replace("\n", " "), 240)
    return "Continue the current novel project from existing files."


def _resolve_pipeline_inputs(paths, cfg: dict[str, Any], raw_cfg: dict[str, Any], raw_inputs: dict[str, Any], saved_state: dict[str, Any]) -> dict[str, Any]:
    inputs = dict(raw_inputs)
    saved_inputs = saved_state.get("inputs") if isinstance(saved_state.get("inputs"), dict) else {}
    if inputs.get("continue_writing"):
        if not inputs["idea"]:
            inputs["idea"] = _infer_pipeline_idea(paths, saved_inputs)
        if not inputs["genre"]:
            inputs["genre"] = str(saved_inputs.get("genre", "") or "").strip()
        if not inputs["tone"]:
            inputs["tone"] = str(saved_inputs.get("tone", "") or "").strip()
        if not inputs["style"]:
            inputs["style"] = str(saved_inputs.get("style", "") or "").strip()
        if int(inputs.get("target_volumes", 0) or 0) <= 0:
            config_target_volumes = _config_target_volumes(cfg)
            if _config_has_nondefault_target(raw_cfg, "project.pipeline.target_volumes") or _config_has_nondefault_target(raw_cfg, "project.autopilot.target_volumes") or _config_has_nondefault_target(raw_cfg, "project.target_volumes"):
                inputs["target_volumes"] = config_target_volumes if config_target_volumes > 0 else _infer_target_volumes(paths, saved_inputs)
            else:
                inputs["target_volumes"] = _infer_target_volumes(paths, saved_inputs)
        if int(inputs.get("target_chapters", 0) or 0) <= 0:
            config_target_chapters = _config_target_chapters(cfg)
            if _config_has_nondefault_target(raw_cfg, "project.pipeline.target_chapters") or _config_has_nondefault_target(raw_cfg, "project.autopilot.target_chapters") or _config_has_nondefault_target(raw_cfg, "project.target_chapters"):
                inputs["target_chapters"] = config_target_chapters if config_target_chapters > 0 else _infer_target_chapters(paths, saved_inputs)
            else:
                inputs["target_chapters"] = _infer_target_chapters(paths, saved_inputs)
        return inputs

    if not inputs["idea"]:
        raise RuntimeError("`novel pipeline` requires `--idea` unless `--continue-writing` is enabled.")
    if int(inputs.get("target_volumes", 0) or 0) <= 0:
        config_target_volumes = _config_target_volumes(cfg)
        if _config_has_nondefault_target(raw_cfg, "project.pipeline.target_volumes") or _config_has_nondefault_target(raw_cfg, "project.autopilot.target_volumes") or _config_has_nondefault_target(raw_cfg, "project.target_volumes"):
            inputs["target_volumes"] = config_target_volumes if config_target_volumes > 0 else 3
        else:
            inputs["target_volumes"] = 3
    if int(inputs.get("target_chapters", 0) or 0) <= 0:
        config_target_chapters = _config_target_chapters(cfg)
        if _config_has_nondefault_target(raw_cfg, "project.pipeline.target_chapters") or _config_has_nondefault_target(raw_cfg, "project.autopilot.target_chapters") or _config_has_nondefault_target(raw_cfg, "project.target_chapters"):
            inputs["target_chapters"] = config_target_chapters if config_target_chapters > 0 else 10
        else:
            inputs["target_chapters"] = 10
    return inputs


def _load_pipeline_state(paths) -> dict[str, Any]:
    path = _pipeline_state_file(paths)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _save_pipeline_state(paths, state: dict[str, Any]) -> None:
    state["updated_at"] = now_iso()
    _pipeline_state_file(paths).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _pipeline_progress_bar(current: int, total: int, *, width: int = 24) -> str:
    total = max(1, total)
    current = max(0, min(current, total))
    filled = int(round((current / total) * width))
    return "#" * filled + "-" * max(0, width - filled)


def _format_pipeline_progress(index: int, total: int, step_name: str) -> str:
    return f"[pipeline] [{index}/{total}] [{_pipeline_progress_bar(index, total)}] {step_name}"


def _shell_quote(value: Any) -> str:
    text = str(value)
    return '"' + text.replace('"', '\\"') + '"'


def _format_pipeline_range(end: int) -> str:
    end = max(1, int(end))
    return "1" if end == 1 else f"1-{end}"


def _pipeline_command_for_step(step_id: str, inputs: dict[str, Any], *, volume_range: str, write_range: str) -> str:
    if step_id == "config_check":
        return "novel config check"
    if step_id == "setting_build":
        return "novel setting build"
    if step_id == "validate_setting":
        return "novel validate setting"
    if step_id == "plan_idea":
        parts = [
            "novel plan idea",
            f"--idea {_shell_quote(inputs['idea'])}",
            f"--target-volumes {inputs['target_volumes']}",
            "--overwrite",
        ]
        if inputs["genre"]:
            parts.append(f"--genre {_shell_quote(inputs['genre'])}")
        if inputs["tone"]:
            parts.append(f"--tone {_shell_quote(inputs['tone'])}")
        return " ".join(parts)
    if step_id == "plan_stories":
        return f"novel plan stories {volume_range} --overwrite --allow-fallback"
    if step_id == "plan_chapters":
        return f"novel plan chapters {volume_range} --overwrite"
    if step_id == "plan_backfill":
        return f"novel plan backfill {volume_range} --overwrite"
    if step_id == "validate_outline":
        return "novel validate outline"
    if step_id == "setting_sync":
        return "novel setting sync"
    if step_id == "rag_rebuild":
        return "novel rag rebuild all"
    if step_id == "write":
        return f"novel write {write_range}"
    if step_id == "review":
        return f"novel review {write_range}"
    if step_id == "polish_txt":
        return "novel polish-txt ."
    return f"# unknown-step {step_id}"


def _pipeline_doc_candidates(paths) -> list[Path]:
    files: list[Path] = []
    for folder in (paths.setting, paths.outline, paths.chapters):
        if folder.exists():
            for pattern in ("*.md", "*.yml", "*.yaml", "*.json"):
                files.extend(sorted(folder.glob(pattern)))
    if paths.state_file.exists():
        files.append(paths.state_file)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in files:
        resolved = path.resolve()
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def _pipeline_fallback_doc_summary(path: Path, text: str) -> str:
    normalized = _strip_markdown_to_plain_text(text)
    preview = _truncate(normalized.replace("\n", " "), 220)
    return f"{path.name}: {preview}" if preview else f"{path.name}: empty"


def _summarize_pipeline_doc(paths, cfg: dict[str, Any], path: Path) -> dict[str, str]:
    raw = _read_text(path)
    rel = str(path.relative_to(paths.root))
    if not raw.strip():
        return {"path": rel, "summary": f"{rel}: empty"}
    if not has_llm_backend(cfg):
        return {"path": rel, "summary": _pipeline_fallback_doc_summary(path, raw)}
    summary_cfg = _pipeline_cfg(cfg)
    try:
        summary = generate_text(
            summary_cfg,
            system_prompt=(
                "You summarize novel project documents for an orchestrator agent. "
                "Return concise Chinese plain text only. "
                "Mention the document role, current progress, key facts, and what the next pipeline step must know."
            ),
            user_prompt=(
                f"Document path: {rel}\n\n"
                "Summarize this document for pipeline continuation.\n"
                "Keep it under 180 Chinese characters if possible.\n\n"
                f"Document content:\n{_truncate(raw, 12000)}"
            ),
            max_tokens=1200,
            timeout_seconds=max(120, int(summary_cfg.get("llm", {}).get("timeout_seconds", 180))),
        ).strip()
        return {"path": rel, "summary": summary or _pipeline_fallback_doc_summary(path, raw)}
    except Exception as exc:  # noqa: BLE001
        _write_log(paths.logs / "write", "pipeline-memory-error", f"{rel}: {exc}\n")
        return {"path": rel, "summary": _pipeline_fallback_doc_summary(path, raw)}


def _chapter_plan_backfilled(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    required = ("summary", "done_when", "opening_state", "ending_state", "hook")
    if not all(str(item.get(key, "")).strip() for key in required):
        return False
    scenes = item.get("scenes")
    return isinstance(scenes, list) and bool(scenes)


def _pipeline_has_meaningful_content(path: Path, *, min_chars: int = 24) -> bool:
    if not path.exists():
        return False
    normalized = _strip_markdown_to_plain_text(_read_text(path))
    compact = re.sub(r"\s+", "", normalized)
    return len(compact) >= min_chars


def _pipeline_project_snapshot(paths, inputs: dict[str, Any]) -> dict[str, Any]:
    target_volumes = inputs["target_volumes"]
    target_chapters = inputs["target_chapters"]
    setting_files = [
        paths.setting / "world.md",
        paths.setting / "plot_blueprint.md",
        paths.setting / "characters.yml",
        paths.setting / "cheats.yml",
    ]
    setting_ready = all(_pipeline_has_meaningful_content(fp) for fp in setting_files)
    global_outline = paths.outline / "global-outline.md"
    global_outline_ready = _pipeline_has_meaningful_content(global_outline)
    volume_md_ready = all(
        _pipeline_has_meaningful_content(paths.outline / f"volume-{volume_no:02d}.md")
        for volume_no in range(1, target_volumes + 1)
    )
    story_ready = True
    chapter_ready = True
    backfill_ready = True
    story_counts: dict[str, int] = {}
    chapter_counts: dict[str, int] = {}
    for volume_no in range(1, target_volumes + 1):
        stories = _load_yaml(paths.outline / f"volume-{volume_no:02d}-stories.yml").get("stories", [])
        story_counts[f"volume_{volume_no:02d}"] = len(stories) if isinstance(stories, list) else 0
        if not isinstance(stories, list) or not stories:
            story_ready = False
        chapters = _load_yaml(paths.outline / f"volume-{volume_no:02d}-chapters.yml").get("chapters", [])
        chapter_counts[f"volume_{volume_no:02d}"] = len(chapters) if isinstance(chapters, list) else 0
        if not isinstance(chapters, list) or not chapters:
            chapter_ready = False
            backfill_ready = False
        elif not all(_chapter_plan_backfilled(item) for item in chapters):
            backfill_ready = False
    chapter_numbers = _existing_chapter_numbers(paths.chapters)
    existing_chapter_count = len(chapter_numbers)
    existing_chapter_max = max(chapter_numbers) if chapter_numbers else 0
    planned_chapter_max = _max_planned_chapter(paths)
    if planned_chapter_max < target_chapters:
        chapter_ready = False
        backfill_ready = False
    txt_files = sorted((paths.root / "chapters_txt").glob("*.txt")) if (paths.root / "chapters_txt").exists() else []
    return {
        "setting_ready": setting_ready,
        "global_outline_ready": global_outline_ready,
        "volume_md_ready": volume_md_ready,
        "plan_idea_ready": global_outline_ready,
        "story_ready": story_ready,
        "chapter_ready": chapter_ready,
        "backfill_ready": backfill_ready,
        "story_counts": story_counts,
        "chapter_counts": chapter_counts,
        "existing_chapter_count": existing_chapter_count,
        "existing_chapter_max": existing_chapter_max,
        "planned_chapter_max": planned_chapter_max,
        "write_complete": existing_chapter_count >= target_chapters,
        "txt_complete": bool(txt_files) and len(txt_files) >= existing_chapter_count and existing_chapter_count > 0,
    }


def _collect_pipeline_memory(paths, cfg: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    snapshot = _pipeline_project_snapshot(paths, inputs)
    docs = _pipeline_doc_candidates(paths)
    memories: list[dict[str, str]] = []
    total = len(docs)
    for index, path in enumerate(docs, start=1):
        print(f"[pipeline-memory] [{index}/{max(total, 1)}] summarize {path.relative_to(paths.root)}")
        memories.append(_summarize_pipeline_doc(paths, cfg, path))
    return {"snapshot": snapshot, "documents": memories}


def _pipeline_default_plan(inputs: dict[str, Any], project_memory: dict[str, Any] | None = None) -> dict[str, Any]:
    snapshot = project_memory.get("snapshot", {}) if isinstance(project_memory, dict) else {}
    volume_range = _format_pipeline_range(inputs["target_volumes"])
    start_chapter = 1
    if inputs.get("continue_writing") and isinstance(snapshot, dict):
        start_chapter = int(snapshot.get("existing_chapter_max", 0) or 0) + 1
    start_chapter = max(1, min(start_chapter, inputs["target_chapters"]))
    write_range = str(start_chapter) if start_chapter == inputs["target_chapters"] else f"{start_chapter}-{inputs['target_chapters']}"
    step_notes = {
        "config_check": "Validate backend and token configuration before starting long-running generation.",
        "setting_build": "Prepare setting-layer files so later planning steps always have inputs to read.",
        "validate_setting": "Check the setting layer before outline generation.",
        "plan_idea": "Generate top-level outline from the current idea, tone, genre, and style hints.",
        "plan_volumes": "Fill missing volume markdown outlines before story expansion.",
        "plan_stories": "Expand volumes into story units and allow fallback if some volume text is still thin.",
        "plan_chapters": "Split story units into chapter plans.",
        "plan_backfill": "Fill chapter contracts and scenes before writing.",
        "validate_outline": "Verify the outline layer is complete before writing.",
        "setting_sync": "Sync files into runtime state and retrieval index.",
        "rag_rebuild": "Rebuild retrieval so the writer can see the latest planning files.",
        "write": "Write the requested batch of chapters.",
    }
    if inputs["with_review"]:
        step_notes["review"] = "Run a quick quality scan on the generated chapter range."
    return {
        "summary": "Use the existing layered CLI as execution primitives and run a resumable top-level pipeline.",
        "volume_range": volume_range,
        "write_range": write_range,
        "step_notes": step_notes,
    }


def _generate_pipeline_agent_plan(paths, cfg: dict[str, Any], inputs: dict[str, Any], project_memory: dict[str, Any] | None = None) -> dict[str, Any]:
    fallback = _pipeline_default_plan(inputs, project_memory)
    if not has_llm_backend(cfg):
        return fallback
    planner_cfg = _pipeline_cfg(cfg)
    try:
        memory_payload = project_memory if isinstance(project_memory, dict) else {}
        raw = generate_text(
            planner_cfg,
            system_prompt=(
                "You are a top-level novel pipeline agent. "
                "You receive user intent and must decide how to orchestrate the existing CLI workflow. "
                "Return JSON only with keys: summary, volume_range, write_range, step_notes. "
                "step_notes must be an object keyed by step id. Keep notes short and action-oriented."
            ),
            user_prompt=(
                "Available steps:\n"
                "- config_check\n"
                "- setting_build\n"
                "- validate_setting\n"
                "- plan_idea\n"
                "- plan_volumes\n"
                "- plan_stories\n"
                "- plan_chapters\n"
                "- plan_backfill\n"
                "- validate_outline\n"
                "- setting_sync\n"
                "- rag_rebuild\n"
                "- write\n"
                "- review\n"
                "- polish_txt\n\n"
                f"User inputs:\n{json.dumps(inputs, ensure_ascii=False, indent=2)}\n\n"
                f"Current project memory:\n{json.dumps(memory_payload, ensure_ascii=False, indent=2)}\n\n"
                "Rules:\n"
                "1) volume_range must stay within 1..target_volumes.\n"
                "2) write_range must stay within 1..target_chapters.\n"
                "3) If continue_writing=true, use current file state and document memory to avoid redoing completed heavy steps.\n"
                "4) Do not invent new steps.\n"
                "5) Prefer using the full available max_tokens budget for the planning answer.\n"
                "6) Return JSON only."
            ),
            max_tokens=_pipeline_max_tokens(planner_cfg),
            timeout_seconds=max(180, int(planner_cfg.get("llm", {}).get("timeout_seconds", 180))),
        )
        plan = _parse_llm_json_object(raw)
        if not isinstance(plan, dict):
            return fallback
        volume_range = str(plan.get("volume_range") or fallback["volume_range"]).strip()
        write_range = str(plan.get("write_range") or fallback["write_range"]).strip()
        try:
            _parse_range(volume_range)
        except Exception:
            volume_range = fallback["volume_range"]
        try:
            _parse_range(write_range)
        except Exception:
            write_range = fallback["write_range"]
        step_notes = plan.get("step_notes", {})
        if not isinstance(step_notes, dict):
            step_notes = {}
        return {
            "summary": str(plan.get("summary") or fallback["summary"]).strip() or fallback["summary"],
            "volume_range": volume_range,
            "write_range": write_range,
            "step_notes": {str(k): str(v).strip() for k, v in step_notes.items() if str(v).strip()},
        }
    except Exception as exc:  # noqa: BLE001
        _write_log(paths.logs / "write", "pipeline-plan-error", f"{exc}\n")
        return fallback


def _build_pipeline_steps(inputs: dict[str, Any], plan: dict[str, Any], project_memory: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    volume_range = str(plan.get("volume_range") or _format_pipeline_range(inputs["target_volumes"]))
    write_range = str(plan.get("write_range") or _format_pipeline_range(inputs["target_chapters"]))
    snapshot = project_memory.get("snapshot", {}) if isinstance(project_memory, dict) else {}
    ordered_ids = [
        "config_check",
        "setting_build",
        "validate_setting",
        "plan_idea",
        "plan_volumes",
        "plan_stories",
        "plan_chapters",
        "plan_backfill",
        "validate_outline",
        "setting_sync",
        "rag_rebuild",
        "write",
    ]
    if inputs["with_review"]:
        ordered_ids.append("review")
    if inputs["with_polish_txt"]:
        ordered_ids.append("polish_txt")
    names = {
        "config_check": "Config Check",
        "setting_build": "Setting Build",
        "validate_setting": "Validate Setting",
        "plan_idea": "Plan Idea",
        "plan_volumes": "Plan Volumes",
        "plan_stories": "Plan Stories",
        "plan_chapters": "Plan Chapters",
        "plan_backfill": "Plan Backfill",
        "validate_outline": "Validate Outline",
        "setting_sync": "Setting Sync",
        "rag_rebuild": "RAG Rebuild",
        "write": "Write Chapters",
        "review": "Review Chapters",
        "polish_txt": "Export TXT",
    }
    precompleted: set[str] = set()
    if inputs.get("continue_writing") and isinstance(snapshot, dict):
        if bool(snapshot.get("setting_ready")):
            precompleted.add("setting_build")
        if bool(snapshot.get("global_outline_ready")):
            precompleted.add("plan_idea")
        if bool(snapshot.get("volume_md_ready")):
            precompleted.add("plan_volumes")
        if bool(snapshot.get("story_ready")):
            precompleted.add("plan_stories")
        if bool(snapshot.get("chapter_ready")):
            precompleted.add("plan_chapters")
        if bool(snapshot.get("backfill_ready")):
            precompleted.add("plan_backfill")
        if bool(snapshot.get("write_complete")):
            precompleted.add("write")
        if bool(snapshot.get("txt_complete")):
            precompleted.add("polish_txt")
    steps: list[dict[str, Any]] = []
    notes = plan.get("step_notes", {}) if isinstance(plan.get("step_notes"), dict) else {}
    for step_id in ordered_ids:
        steps.append(
            {
                "id": step_id,
                "name": names.get(step_id, step_id),
                "command": _pipeline_command_for_step(step_id, inputs, volume_range=volume_range, write_range=write_range),
                "note": str(notes.get(step_id) or "").strip(),
                "status": "completed" if step_id in precompleted else "pending",
                "error": "",
            }
        )
    return steps


def _default_pipeline_state(inputs: dict[str, Any], plan: dict[str, Any], steps: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "version": 2,
        "status": "pending",
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "inputs": inputs,
        "planner_summary": str(plan.get("summary") or "").strip(),
        "last_completed_step": "",
        "steps": steps,
        "agent_round": 0,
        "last_completed_command": "",
        "last_failed_command": "",
        "command_batches": [],
        "command_history": [],
    }


def _pipeline_command_catalog() -> list[dict[str, str]]:
    return [
        {"command": "novel config check", "purpose": "validate config and backend readiness"},
        {"command": "novel setting build", "purpose": "prepare missing setting-layer files"},
        {"command": "novel setting sync", "purpose": "sync setting and runtime state into index"},
        {"command": "novel plan idea --idea \"...\" --genre \"...\" --tone \"...\" --target-volumes N", "purpose": "generate the global outline, volume 01, and setting core"},
        {"command": "novel plan volumes 1-N", "purpose": "generate missing volume markdown outlines"},
        {"command": "novel plan stories 1-N --allow-fallback", "purpose": "generate story units for volumes"},
        {"command": "novel plan chapters 1-N", "purpose": "generate chapter plans for volumes"},
        {"command": "novel plan backfill 1-N", "purpose": "repair chapter briefs and scenes"},
        {"command": "novel validate setting", "purpose": "validate setting files"},
        {"command": "novel validate outline", "purpose": "validate outline-layer completeness"},
        {"command": "novel rag rebuild all", "purpose": "refresh retrieval index"},
        {"command": "novel write A-B --skip-existing", "purpose": "write missing chapter markdown files"},
        {"command": "novel review A-B", "purpose": "review generated chapters"},
    ]


def _pipeline_target_words(cfg: dict[str, Any]) -> int:
    return int(cfg.get("project", {}).get("autopilot", {}).get("target_words", 300000))


def _pipeline_done_status(paths, cfg: dict[str, Any], inputs: dict[str, Any], snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    snap = snapshot or _pipeline_project_snapshot(paths, inputs)
    chapter_count = int(snap.get("existing_chapter_count", 0) or 0)
    words = _count_current_words(paths.chapters) if paths.chapters.exists() else 0
    target_chapters = max(1, int(inputs.get("target_chapters", 1) or 1))
    target_words = _pipeline_target_words(cfg)
    return {
        "chapter_count": chapter_count,
        "word_count": words,
        "target_chapters": target_chapters,
        "target_words": target_words,
        "outline_ready": bool(snap.get("story_ready")) and bool(snap.get("chapter_ready")) and bool(snap.get("backfill_ready")),
        "done_by_target": chapter_count >= target_chapters and words >= target_words,
    }


def _pipeline_fallback_commands(paths, inputs: dict[str, Any], snapshot: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    commands: list[str] = ["novel config check"]
    preserve_existing = bool(inputs.get("continue_writing"))
    overwrite_flag = "" if preserve_existing else " --overwrite"
    volume_range = _format_pipeline_range(inputs["target_volumes"])
    planned_chapter_max = int(snapshot.get("planned_chapter_max", 0) or 0)
    existing_chapter_max = int(snapshot.get("existing_chapter_max", 0) or 0)
    start_chapter = max(1, existing_chapter_max + 1) if preserve_existing else 1
    end_chapter = max(start_chapter, int(inputs.get("target_chapters", start_chapter) or start_chapter))
    writable_end = min(end_chapter, max(planned_chapter_max, start_chapter - 1))
    write_range = str(start_chapter) if start_chapter == end_chapter else f"{start_chapter}-{end_chapter}"

    if not bool(snapshot.get("setting_ready")):
        commands.extend(["novel setting build", "novel validate setting"])
    else:
        commands.append("novel validate setting")
    if not bool(snapshot.get("global_outline_ready")):
        parts = [
            "novel plan idea",
            f"--idea {_shell_quote(inputs['idea'])}",
            f"--target-volumes {inputs['target_volumes']}",
        ]
        if inputs.get("genre"):
            parts.append(f"--genre {_shell_quote(inputs['genre'])}")
        if inputs.get("tone"):
            parts.append(f"--tone {_shell_quote(inputs['tone'])}")
        if not preserve_existing:
            parts.append("--overwrite")
        commands.append(" ".join(parts))
    if not bool(snapshot.get("volume_md_ready")):
        commands.append(f"novel plan volumes {volume_range}{overwrite_flag}".strip())
    if not bool(snapshot.get("story_ready")):
        commands.append(f"novel plan stories {volume_range}{overwrite_flag} --allow-fallback".strip())
    if not bool(snapshot.get("chapter_ready")):
        commands.append(f"novel plan chapters {volume_range}{overwrite_flag}".strip())
    if not bool(snapshot.get("backfill_ready")):
        commands.append(f"novel plan backfill {volume_range}{overwrite_flag}".strip())
    commands.extend(["novel validate outline", "novel setting sync", "novel rag rebuild all"])
    done_status = _pipeline_done_status(paths=paths, cfg=cfg, inputs=inputs, snapshot=snapshot)
    if not done_status["done_by_target"] and writable_end >= start_chapter:
        write_cmd = f"novel write {start_chapter}" if start_chapter == writable_end else f"novel write {start_chapter}-{writable_end}"
        if preserve_existing:
            write_cmd += " --skip-existing"
        commands.append(write_cmd)
    if inputs.get("with_review"):
        review_end = writable_end
        if review_end >= start_chapter:
            commands.append(f"novel review {start_chapter}" if start_chapter == review_end else f"novel review {start_chapter}-{review_end}")
    deduped: list[str] = []
    for command in commands:
        if command not in deduped:
            deduped.append(command)
    return deduped


def _generate_pipeline_command_batch(paths, cfg: dict[str, Any], inputs: dict[str, Any], state: dict[str, Any], project_memory: dict[str, Any] | None = None) -> dict[str, Any]:
    snapshot = project_memory.get("snapshot", {}) if isinstance(project_memory, dict) else _pipeline_project_snapshot(paths, inputs)
    done_status = _pipeline_done_status(paths, cfg, inputs, snapshot)
    fallback_commands = _pipeline_fallback_commands(paths, inputs, snapshot, cfg)
    fallback = {
        "summary": "Follow the next missing workflow commands based on current project state.",
        "done": bool(done_status["done_by_target"]),
        "commands": [] if done_status["done_by_target"] else fallback_commands,
    }
    if not has_llm_backend(cfg):
        return fallback
    planner_cfg = _pipeline_cfg(cfg)
    history = state.get("command_history", []) if isinstance(state.get("command_history"), list) else []
    try:
        raw = generate_text(
            planner_cfg,
            system_prompt=(
                "You are a novel pipeline CLI agent. "
                "Return JSON only with keys: summary, done, commands. "
                "commands must be an ordered list of concrete CLI commands starting with `novel `. "
                "Use only commands from the provided catalog. "
                "Never output `novel pipeline`. "
                "In continue-writing mode, preserve existing files and avoid `--overwrite` unless a file is clearly broken and needs repair."
            ),
            user_prompt=(
                f"Inputs:\n{json.dumps(inputs, ensure_ascii=False, indent=2)}\n\n"
                f"Project memory:\n{json.dumps(project_memory or {'snapshot': snapshot}, ensure_ascii=False, indent=2)}\n\n"
                f"Execution history:\n{json.dumps(history[-20:], ensure_ascii=False, indent=2)}\n\n"
                f"Done status:\n{json.dumps(done_status, ensure_ascii=False, indent=2)}\n\n"
                f"CLI catalog:\n{json.dumps(_pipeline_command_catalog(), ensure_ascii=False, indent=2)}\n\n"
                f"Fallback command plan:\n{json.dumps(fallback_commands, ensure_ascii=False, indent=2)}\n\n"
                "Rules:\n"
                "1) Prefer the minimum next commands needed.\n"
                "2) If a previous command failed, adjust the next command list instead of repeating the same bad command blindly.\n"
                "3) If the novel is not complete, keep planning more commands.\n"
                "4) Set done=true only when the novel can stop for now.\n"
                "5) Return JSON only."
            ),
            max_tokens=_pipeline_max_tokens(planner_cfg),
            timeout_seconds=max(180, int(planner_cfg.get("llm", {}).get("timeout_seconds", 180))),
        )
        data = _parse_llm_json_object(raw)
        commands = data.get("commands", []) if isinstance(data, dict) else []
        if not isinstance(commands, list):
            commands = []
        normalized = [str(item).strip() for item in commands if str(item).strip()]
        if not normalized and not bool(data.get("done", False)):
            return fallback
        return {
            "summary": str(data.get("summary") or fallback["summary"]).strip() or fallback["summary"],
            "done": bool(data.get("done", False)),
            "commands": normalized,
        }
    except Exception as exc:  # noqa: BLE001
        _write_log(paths.logs / "write", "pipeline-command-plan-error", f"{exc}\n")
        return fallback


def _parse_pipeline_command(command: str) -> argparse.Namespace:
    argv = shlex.split(str(command).strip(), posix=True)
    if not argv:
        raise RuntimeError("empty command")
    if argv[0].lower() == "novel":
        argv = argv[1:]
    if not argv:
        raise RuntimeError("missing subcommand")
    if argv[0] in {"pipeline", "resume", "dashboard", "init", "autopilot", "query"}:
        raise RuntimeError(f"unsupported pipeline command: {argv[0]}")
    parser = _build_parser()
    return parser.parse_args(argv)


def _validated_pipeline_cli_args(command: str, *, continue_writing: bool) -> argparse.Namespace:
    args = _parse_pipeline_command(command)
    if continue_writing and getattr(args, "command", "") == "plan":
        if bool(getattr(args, "overwrite", False)):
            raise RuntimeError("overwrite commands are not allowed during continue-writing execution")
    if continue_writing and getattr(args, "command", "") == "write":
        setattr(args, "skip_existing", True)
    return args


def _validate_pipeline_command_against_state(args: argparse.Namespace, snapshot: dict[str, Any]) -> str:
    if getattr(args, "command", "") != "write":
        return ""
    try:
        chapter_nos = _parse_range(str(getattr(args, "range", "") or ""))
    except Exception as exc:  # noqa: BLE001
        return f"invalid write range: {exc}"
    if not chapter_nos:
        return "write range is empty"
    planned_chapter_max = int(snapshot.get("planned_chapter_max", 0) or 0)
    if planned_chapter_max <= 0:
        return ""
    requested_max = max(chapter_nos)
    if requested_max > planned_chapter_max:
        return (
            f"write range {getattr(args, 'range', '')} exceeds planned chapters ({planned_chapter_max}); "
            "plan stories/chapters/backfill first"
        )
    return ""


def _execute_pipeline_cli_command(command: str, *, continue_writing: bool) -> int:
    args = _validated_pipeline_cli_args(command, continue_writing=continue_writing)
    func = getattr(args, "func", None)
    if func is None:
        raise RuntimeError(f"command has no handler: {command}")
    return int(func(args))


def _pipeline_handler_args(step_id: str, inputs: dict[str, Any], plan: dict[str, Any]) -> argparse.Namespace:
    volume_range = str(plan.get("volume_range") or _format_pipeline_range(inputs["target_volumes"]))
    write_range = str(plan.get("write_range") or _format_pipeline_range(inputs["target_chapters"]))
    preserve_existing = bool(inputs.get("continue_writing"))
    if step_id == "config_check":
        return argparse.Namespace()
    if step_id == "setting_build":
        return argparse.Namespace()
    if step_id == "validate_setting":
        return argparse.Namespace()
    if step_id == "plan_idea":
        return argparse.Namespace(
            idea=inputs["idea"],
            genre=inputs["genre"],
            tone=inputs["tone"] or inputs["style"],
            target_volumes=inputs["target_volumes"],
            overwrite=not preserve_existing,
        )
    if step_id == "plan_volumes":
        return argparse.Namespace(range=volume_range, overwrite=not preserve_existing)
    if step_id == "plan_stories":
        return argparse.Namespace(range=volume_range, overwrite=not preserve_existing, allow_fallback=True)
    if step_id == "plan_chapters":
        return argparse.Namespace(range=volume_range, overwrite=not preserve_existing)
    if step_id == "plan_backfill":
        return argparse.Namespace(range=volume_range, overwrite=not preserve_existing)
    if step_id == "validate_outline":
        return argparse.Namespace()
    if step_id == "setting_sync":
        return argparse.Namespace()
    if step_id == "rag_rebuild":
        return argparse.Namespace(range="all")
    if step_id == "write":
        return argparse.Namespace(range=write_range, fast=False, minimal=False, dry_run=False, no_rag=False, skip_existing=preserve_existing)
    if step_id == "review":
        return argparse.Namespace(range=write_range, focus=None)
    if step_id == "polish_txt":
        return argparse.Namespace(path=".")
    raise RuntimeError(f"Unsupported pipeline step: {step_id}")


def _execute_pipeline_step(step_id: str, args: argparse.Namespace) -> int:
    handlers = {
        "config_check": _handle_config_check,
        "setting_build": _handle_setting_build,
        "validate_setting": _handle_validate_setting,
        "plan_idea": _handle_plan_idea,
        "plan_volumes": _handle_plan_volumes,
        "plan_stories": _handle_plan_stories,
        "plan_chapters": _handle_plan_chapters,
        "plan_backfill": _handle_plan_backfill,
        "validate_outline": _handle_validate_outline,
        "setting_sync": _handle_setting_sync,
        "rag_rebuild": _handle_rag_rebuild,
        "write": _handle_write,
        "review": _handle_review,
        "polish_txt": _handle_polish_txt,
    }
    handler = handlers.get(step_id)
    if handler is None:
        raise RuntimeError(f"Unsupported pipeline step: {step_id}")
    return int(handler(args))


def _handle_pipeline(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    raw_cfg = _load_raw_config_file(paths.config_file)
    cfg = load_config(paths.config_file)
    state = _load_pipeline_state(paths)
    inputs = _resolve_pipeline_inputs(paths, cfg, raw_cfg, _pipeline_inputs(args), state)
    existing_inputs = state.get("inputs") if isinstance(state.get("inputs"), dict) else {}
    project_memory: dict[str, Any] | None = None

    new_run = bool(
        args.restart
        or not state
        or existing_inputs != inputs
    )
    if new_run:
        planner_memory = _collect_pipeline_memory(paths, cfg, inputs) if inputs.get("continue_writing") else {"snapshot": _pipeline_project_snapshot(paths, inputs)}
        plan = _generate_pipeline_agent_plan(paths, cfg, inputs, planner_memory)
        state = _default_pipeline_state(inputs, plan, [])
        state["project_memory"] = planner_memory
        _save_pipeline_state(paths, state)
        print("[pipeline] new run initialized")
    else:
        print("[pipeline] resume from saved state")

    if state.get("planner_summary"):
        print(f"[pipeline] planner: {state['planner_summary']}")

    max_rounds = max(1, int(cfg.get("project", {}).get("autopilot", {}).get("max_rounds", 200) or 200))
    round_no = int(state.get("agent_round", 0) or 0)

    while round_no < max_rounds:
        inputs["target_volumes"] = max(1, int(inputs.get("target_volumes", 1) or 1))
        inputs["target_chapters"] = max(1, int(inputs.get("target_chapters", 1) or 1))
        state["inputs"] = inputs

        project_memory = _collect_pipeline_memory(paths, cfg, inputs) if inputs.get("continue_writing") else {"snapshot": _pipeline_project_snapshot(paths, inputs)}
        state["project_memory"] = project_memory
        snapshot = project_memory.get("snapshot", {}) if isinstance(project_memory, dict) else {}
        done_status = _pipeline_done_status(paths, cfg, inputs, snapshot)
        if done_status["done_by_target"]:
            state["status"] = "completed"
            _save_pipeline_state(paths, state)
            _write_log(paths.logs / "write", "pipeline-completed", json.dumps(state, ensure_ascii=False, indent=2) + "\n")
            print(
                f"[pipeline] completed: rounds={round_no} chapters={done_status['chapter_count']} "
                f"words={done_status['word_count']} checkpoint={_pipeline_state_file(paths)}"
            )
            return 0

        batch: dict[str, Any] | None = None
        batch_entry: dict[str, Any] | None = None
        validation_error = ""
        for regen_attempt in range(2):
            batch = _generate_pipeline_command_batch(paths, cfg, inputs, state, project_memory)
            commands = batch.get("commands", []) if isinstance(batch, dict) else []
            summary = str(batch.get("summary") or "").strip() if isinstance(batch, dict) else ""
            batch_entry = {
                "round": round_no + 1,
                "status": "running",
                "summary": summary,
                "done": bool(batch.get("done", False)) if isinstance(batch, dict) else False,
                "commands": list(commands) if isinstance(commands, list) else [],
                "started_at": now_iso(),
                "finished_at": "",
                "error": "",
            }
            validation_error = ""
            for command in batch_entry["commands"]:
                try:
                    parsed_args = _validated_pipeline_cli_args(command, continue_writing=bool(inputs.get("continue_writing")))
                    command_state_error = _validate_pipeline_command_against_state(parsed_args, snapshot)
                    if command_state_error:
                        validation_error = f"invalid command `{command}`: {command_state_error}"
                        break
                except SystemExit as exc:
                    validation_error = f"invalid command `{command}`: parser exited with code {int(exc.code or 2)}"
                    break
                except Exception as exc:  # noqa: BLE001
                    validation_error = f"invalid command `{command}`: {exc}"
                    break
            if not validation_error:
                break
            batch_entry["status"] = "invalid"
            batch_entry["finished_at"] = now_iso()
            batch_entry["error"] = validation_error
            state.setdefault("command_batches", []).append(batch_entry)
            state["status"] = "running"
            _save_pipeline_state(paths, state)
            print(f"[pipeline] regenerated command batch after validation error: {validation_error}")
        if batch is None or batch_entry is None:
            raise RuntimeError("pipeline agent did not return a command batch")

        if validation_error:
            fallback_commands = _pipeline_fallback_commands(paths, inputs, snapshot, cfg)
            if fallback_commands:
                batch_entry = {
                    "round": round_no + 1,
                    "status": "running",
                    "summary": "Fallback to deterministic planning commands after invalid agent batches.",
                    "done": False,
                    "commands": fallback_commands,
                    "started_at": now_iso(),
                    "finished_at": "",
                    "error": "",
                    "fallback": True,
                }
                state.setdefault("command_batches", []).append(
                    {
                        "round": round_no + 1,
                        "status": "fallback",
                        "summary": batch_entry["summary"],
                        "done": False,
                        "commands": fallback_commands,
                        "started_at": now_iso(),
                        "finished_at": now_iso(),
                        "error": validation_error,
                        "fallback": True,
                    }
                )
                state["status"] = "running"
                _save_pipeline_state(paths, state)
                print(f"[pipeline] fallback to deterministic command batch after validation error: {validation_error}")
            else:
                state["status"] = "failed"
                state["last_failed_command"] = ""
                _save_pipeline_state(paths, state)
                _write_log(paths.logs / "write", "pipeline-failed", json.dumps(state, ensure_ascii=False, indent=2) + "\n")
                print(f"[pipeline] failed before execution: {validation_error}", file=sys.stderr)
                print("[pipeline] rerun `novel pipeline ...` to continue from this checkpoint", file=sys.stderr)
                return 1

        print(f"[pipeline] round {round_no + 1}: {batch_entry['summary'] or 'execute generated CLI commands'}")
        commands = batch_entry["commands"]
        if not commands:
            if batch_entry["done"]:
                state.setdefault("command_batches", []).append(batch_entry | {"status": "completed", "finished_at": now_iso()})
                state["agent_round"] = round_no + 1
                state["status"] = "completed"
                _save_pipeline_state(paths, state)
                _write_log(paths.logs / "write", "pipeline-completed", json.dumps(state, ensure_ascii=False, indent=2) + "\n")
                print(f"[pipeline] completed: rounds={round_no + 1} checkpoint={_pipeline_state_file(paths)}")
                return 0
            state.setdefault("command_batches", []).append(batch_entry | {"status": "failed", "finished_at": now_iso(), "error": "agent returned no executable commands"})
            state["status"] = "failed"
            _save_pipeline_state(paths, state)
            print("[pipeline] failed: agent returned no executable commands", file=sys.stderr)
            print("[pipeline] rerun `novel pipeline ...` to continue from this checkpoint", file=sys.stderr)
            return 1

        state.setdefault("command_batches", []).append(batch_entry)
        state["status"] = "running"
        _save_pipeline_state(paths, state)

        total = len(commands)
        for index, command in enumerate(commands, start=1):
            print(_format_pipeline_progress(index, total, command))
            print(f"[pipeline] command: {command}")

            history_entry = {
                "round": round_no + 1,
                "index": index,
                "command": command,
                "status": "running",
                "started_at": now_iso(),
                "finished_at": "",
                "error": "",
                "rc": 0,
            }
            state.setdefault("command_history", []).append(history_entry)
            _save_pipeline_state(paths, state)

            try:
                rc = _execute_pipeline_cli_command(command, continue_writing=bool(inputs.get("continue_writing")))
            except SystemExit as exc:
                rc = int(exc.code or 2)
                history_entry["error"] = f"parser exited with code {rc}"
            except Exception as exc:  # noqa: BLE001
                rc = 1
                history_entry["error"] = str(exc)

            history_entry["rc"] = int(rc)
            history_entry["finished_at"] = now_iso()
            if rc != 0:
                history_entry["status"] = "failed"
                history_entry["error"] = history_entry["error"] or f"command returned non-zero exit code: {rc}"
                batch_entry["status"] = "failed"
                batch_entry["finished_at"] = now_iso()
                batch_entry["error"] = history_entry["error"]
                state["status"] = "failed"
                state["last_failed_command"] = command
                _save_pipeline_state(paths, state)
                _write_log(paths.logs / "write", "pipeline-failed", json.dumps(state, ensure_ascii=False, indent=2) + "\n")
                print(f"[pipeline] failed at command `{command}`; rerun `novel pipeline ...` to continue from this checkpoint", file=sys.stderr)
                return rc

            history_entry["status"] = "completed"
            state["last_completed_command"] = command
            state["last_failed_command"] = ""
            if command.startswith("novel write "):
                state["last_completed_step"] = "write"
            _save_pipeline_state(paths, state)

        batch_entry["status"] = "completed"
        batch_entry["finished_at"] = now_iso()
        batch_entry["error"] = ""
        round_no += 1
        state["agent_round"] = round_no
        state["planner_summary"] = batch_entry["summary"]
        state["status"] = "running"
        _save_pipeline_state(paths, state)

    state["status"] = "failed"
    _save_pipeline_state(paths, state)
    print(f"[pipeline] failed: exceeded max rounds ({max_rounds})", file=sys.stderr)
    return 1


def _truncate(text: str, max_len: int) -> str:
    text = text.strip()
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def _safe_yaml_obj(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n", "", cleaned)
        cleaned = re.sub(r"\n```$", "", cleaned)
    return yaml.safe_load(cleaned)

def _parse_llm_json_object(raw: str) -> dict[str, Any]:
    cleaned = (raw or "").strip()
    if not cleaned:
        raise RuntimeError("LLM returned empty text")

    if "```" in cleaned:
        fenced = re.findall(r"```(?:json|JSON)?\s*(.*?)```", cleaned, flags=re.DOTALL)
        if fenced:
            cleaned = fenced[0].strip()

    cleaned = (
        cleaned.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )

    def _try_load_json(text: str) -> dict[str, Any] | None:
        try:
            data = json.loads(text)
        except Exception:
            return None
        if isinstance(data, dict):
            return data
        if isinstance(data, str):
            nested = data.strip()
            if nested and nested != text:
                try:
                    nested_data = json.loads(nested)
                except Exception:
                    return None
                if isinstance(nested_data, dict):
                    return nested_data
        return None

    data = _try_load_json(cleaned)
    if isinstance(data, dict):
        return data

    decoder = json.JSONDecoder()
    if cleaned.startswith("{"):
        try:
            data, end = decoder.raw_decode(cleaned)
        except Exception:
            data = None
        if isinstance(data, dict):
            return data
        raise RuntimeError("LLM did not return a valid JSON object")

    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            data, end = decoder.raw_decode(cleaned[idx:])
        except Exception:
            continue
        if isinstance(data, dict):
            return data
        if isinstance(data, str):
            nested = _try_load_json(str(data).strip())
            if isinstance(nested, dict):
                return nested

    raise RuntimeError("LLM did not return a valid JSON object")

def _contains_enough_terms(text: str, requirement: str, *, min_hits: int = 1) -> tuple[bool, list[str]]:
    requirement = str(requirement or "").strip()
    if min_hits <= 0 or not requirement:
        return True, []

    haystack = _normalize_text_value(text)
    if not haystack:
        return False, []

    parts = re.split(r"[\uFF0C\u3001\u3002\uFF1B\uFF1A,.:;\s/]+", requirement)
    terms: list[str] = []
    for raw in parts:
        term = _normalize_text_value(raw)
        if len(term) >= 2 and term not in terms:
            terms.append(term)

    if not terms:
        compact = _normalize_text_value(requirement)
        if compact:
            terms = [compact]

    hits: list[str] = []
    for term in terms:
        if term and term in haystack:
            hits.append(term)

    if hits:
        return len(hits) >= min(min_hits, len(terms)), hits

    compact_requirement = _normalize_text_value(requirement)
    if compact_requirement and compact_requirement in haystack:
        return True, [compact_requirement]

    # Fall back to a fuzzy overlap check for longer Chinese phrases so
    # semantically similar completions are not rejected just because the
    # prose did not repeat the exact planning sentence.
    if len(compact_requirement) >= 6:
        shingles: list[str] = []
        for size in (3, 2):
            local: list[str] = []
            for idx in range(0, max(0, len(compact_requirement) - size + 1)):
                token = compact_requirement[idx : idx + size]
                if len(token) == size and token not in local:
                    local.append(token)
            if local:
                shingles = local
                break
        if shingles:
            matched = [token for token in shingles if token in haystack]
            coverage = len(matched) / max(1, len(shingles))
            enough_overlap = coverage >= (0.45 if len(shingles) >= 5 else 0.6)
            if enough_overlap or len(matched) >= max(3, min_hits):
                return True, matched[:8]

        chars = []
        for ch in compact_requirement:
            if ch not in chars:
                chars.append(ch)
        matched_chars = [ch for ch in chars if ch in haystack]
        char_coverage = len(matched_chars) / max(1, len(chars))
        if char_coverage >= 0.5 and len(matched_chars) >= max(4, min_hits + 2):
            return True, matched_chars[:8]
    return False, []


def _has_unclosed_text_pairs(text: str) -> bool:
    s = text.rstrip()
    if not s:
        return False
    quote_pairs = {
        "“": "”",
        "‘": "’",
        "「": "」",
        "『": "』",
        "（": "）",
        "(": ")",
        "[": "]",
        "【": "】",
        "《": "》",
    }
    for opening, closing in quote_pairs.items():
        if s.count(opening) > s.count(closing):
            return True
    return False


def _looks_truncated_text(text: str) -> bool:
    s = text.rstrip()
    if not s:
        return True

    last = s[-1]
    terminal_chars = {"。", "！", "？", "!", "?", "\\n"}
    soft_end_chars = {"，", "、", "：", "；", ",", ":", ";", "（", "(", "[", "【", "『", "「", "‘", "“", "《", "<", "-"}
    closing_chars = {")", "]", ">", "）", "】", "』", "」", "’", "”", "》"}

    if last in terminal_chars:
        return False
    if last == "…":
        last_line = s.splitlines()[-1].strip()
        return len(last_line) <= 30
    if last.isalnum() or last in soft_end_chars:
        return True

    if last in closing_chars:
        tail = s[-6:]
        return not any(ch in tail for ch in terminal_chars)

    if _has_unclosed_text_pairs(s):
        return True

    last_line = s.splitlines()[-1].strip()
    if last_line and len(last_line) <= 18 and last_line[-1] not in terminal_chars:
        return True

    return False


def _looks_truncated_markdown(text: str) -> bool:
    s = text.rstrip()
    if not s:
        return True
    if _has_unclosed_text_pairs(s):
        return True
    last_line = next((line.rstrip() for line in reversed(s.splitlines()) if line.strip()), "")
    if not last_line:
        return True
    if re.fullmatch(r"[-*+>]\s*", last_line):
        return True
    if last_line.lstrip().startswith(">"):
        quoted = last_line.lstrip()[1:].strip()
        if not quoted:
            return True
        if len(quoted) >= 8 and quoted[-1] not in "。！？!?」』”\"":
            return True
    if last_line.endswith(("：", ":", "，", "、", "；", ",", ";", "（", "(", "[", "【", "『", "「", "‘", "“", "《", "<")):
        return True
    return False


def _looks_truncated_yaml(text: str) -> bool:
    s = text.rstrip()
    if not s:
        return True
    if _has_unclosed_text_pairs(s):
        return True
    if s.count("[") > s.count("]") or s.count("{") > s.count("}"):
        return True
    last_line = next((line.rstrip() for line in reversed(s.splitlines()) if line.strip()), "")
    if not last_line:
        return True
    if re.fullmatch(r"\s*-\s*", last_line):
        return True
    if last_line.endswith(":") and not re.search(r":\s+\S", last_line):
        return True
    return False


def _is_placeholder_markdown(content: str) -> bool:
    c = content.strip()
    if not c:
        return True
    lines = [ln.strip() for ln in c.splitlines() if ln.strip()]
    if len(lines) <= 1 and lines[0].startswith("#"):
        return True
    if len(lines) <= 2 and lines[0].startswith("#") and lines[1].startswith("##"):
        return True
    return False


def _missing_markdown_headings(content: str, headings: list[str]) -> list[str]:
    text = str(content or "")
    missing: list[str] = []
    for heading in headings:
        if heading not in text:
            missing.append(heading)
    return missing


def _repair_markdown_sections(
    cfg: dict[str, Any],
    *,
    system_prompt: str,
    base_user_prompt: str,
    current_text: str,
    missing_headings: list[str],
    max_tokens: int,
    timeout_seconds: int,
) -> str:
    if not missing_headings:
        return current_text.strip()
    repair = generate_text(
        cfg,
        system_prompt=system_prompt,
        user_prompt=(
            f"{base_user_prompt}\n\n"
            "The draft below is incomplete. Keep all existing content unchanged.\n"
            "Only write the missing sections in Chinese markdown.\n"
            "Do not repeat sections that already exist.\n"
            f"Missing headings:\n- " + "\n- ".join(missing_headings) + "\n\n"
            f"Current draft:\n{_truncate(current_text, 6000)}"
        ),
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )
    repair = _strip_fenced_block(repair).strip()
    if not repair:
        return current_text.strip()
    return (current_text.rstrip() + "\n\n" + repair.lstrip()).strip()


def _clean_markdown_document(content: str, *, top_heading: str) -> str:
    lines = str(content or "").splitlines()
    cleaned: list[str] = []
    seen_top = False
    for raw in lines:
        line = raw.strip()
        if line == top_heading:
            if seen_top:
                continue
            seen_top = True
            cleaned.append(top_heading)
            continue
        cleaned.append(raw)
    result = "\n".join(cleaned).strip()
    if not result.startswith(top_heading):
        result = f"{top_heading}\n\n{result}".strip()
    return result


def _count_markdown_heading_occurrences(content: str, headings: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    text = str(content or "")
    for heading in headings:
        counts[heading] = text.count(heading)
    return counts


def _digest_markdown_for_prompt(content: str, *, max_chars: int = 1200, lines_per_section: int = 3) -> str:
    text = str(content or "").strip()
    if not text:
        return ""
    kept: list[str] = []
    current_section_lines = 0
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            kept.append(stripped)
            current_section_lines = 0
            continue
        if current_section_lines >= lines_per_section:
            continue
        kept.append(stripped)
        current_section_lines += 1
    digest = "\n".join(kept).strip()
    return _truncate(digest, max_chars)


def _generate_markdown_section(
    cfg: dict[str, Any],
    *,
    system_prompt: str,
    base_user_prompt: str,
    top_heading: str,
    heading: str,
    current_text: str,
    max_tokens: int,
    timeout_seconds: int,
) -> str:
    raw = _generate_text_block(
        cfg,
        system_prompt=system_prompt,
        user_prompt=(
            f"{base_user_prompt}\n\n"
            f"Current assembled draft:\n{_digest_markdown_for_prompt(current_text, max_chars=1400, lines_per_section=2)}\n\n"
            f"Now write only the section `{heading}` in Chinese markdown.\n"
            f"Rules:\n"
            f"1) Start with `{heading}` exactly.\n"
            f"2) Do not include `{top_heading}`.\n"
            f"3) Do not include any other sibling headings.\n"
            f"4) Finish this section cleanly without trailing placeholders or incomplete sentences.\n"
            "5) Keep this section compact and outline-level. Do not expand into long scene prose or dialogue.\n"
        ),
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        output_format="markdown",
    )
    text = _strip_fenced_block(raw).strip()
    if not text:
        return ""
    if top_heading in text:
        lines = [line for line in text.splitlines() if line.strip() != top_heading]
        text = "\n".join(lines).strip()
    if heading not in text:
        text = f"{heading}\n{text}".strip()
    text = _repair_markdown_tail(
        cfg,
        system_prompt=system_prompt,
        base_user_prompt=(
            f"{base_user_prompt}\n\n"
            f"Current assembled draft:\n{_digest_markdown_for_prompt(current_text, max_chars=1400, lines_per_section=2)}\n\n"
            f"Now write only the section `{heading}` in Chinese markdown.\n"
            "Rules:\n"
            f"1) Start with `{heading}` exactly.\n"
            f"2) Do not include `{top_heading}`.\n"
            "3) Do not include any other sibling headings.\n"
            "4) Finish this section cleanly without trailing placeholders or incomplete sentences.\n"
        ),
        current_text=text,
        max_tokens=max(500, int(max_tokens * 0.5)),
        timeout_seconds=timeout_seconds,
    )
    return text


def _build_markdown_document_by_sections(
    cfg: dict[str, Any],
    *,
    system_prompt: str,
    base_user_prompt: str,
    top_heading: str,
    required_headings: list[str],
    max_tokens: int,
    timeout_seconds: int,
) -> str:
    sections: list[str] = []
    assembled = top_heading
    for heading in required_headings:
        section = _generate_markdown_section(
            cfg,
            system_prompt=system_prompt,
            base_user_prompt=base_user_prompt,
            top_heading=top_heading,
            heading=heading,
            current_text=assembled,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )
        if section:
            sections.append(section.strip())
            assembled = f"{top_heading}\n\n" + "\n\n".join(sections)
    result = assembled.strip()
    return _clean_markdown_document(result, top_heading=top_heading)


def _generate_markdown_stage(
    cfg: dict[str, Any],
    *,
    system_prompt: str,
    user_prompt: str,
    top_heading: str,
    required_headings: list[str],
    primary_max_tokens: int,
    tail_max_tokens: int,
    repair_max_tokens: int,
    section_max_tokens: int,
    timeout_seconds: int,
    generation_mode: str = "bulk_first",
) -> str:
    text = ""
    if generation_mode != "sectional":
        text = _generate_text_block(
            cfg,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=primary_max_tokens,
            timeout_seconds=timeout_seconds,
            output_format="markdown",
        )
        text = _clean_markdown_document(text, top_heading=top_heading)
        text = _repair_markdown_tail(
            cfg,
            system_prompt=system_prompt,
            base_user_prompt=user_prompt,
            current_text=text,
            max_tokens=tail_max_tokens,
            timeout_seconds=timeout_seconds,
        )
        missing_headings = _missing_markdown_headings(text, required_headings)
        if missing_headings:
            text = _repair_markdown_sections(
                cfg,
                system_prompt=system_prompt,
                base_user_prompt=user_prompt,
                current_text=text,
                missing_headings=missing_headings,
                max_tokens=repair_max_tokens,
                timeout_seconds=timeout_seconds,
            )
        text = _clean_markdown_document(text, top_heading=top_heading)
        missing_headings = _missing_markdown_headings(text, required_headings)
        duplicate_headings = any(count > 1 for count in _count_markdown_heading_occurrences(text, required_headings).values())
        if not missing_headings and not duplicate_headings and not _looks_truncated_markdown(text):
            return _clean_markdown_document(text, top_heading=top_heading)

    rebuilt = _build_markdown_document_by_sections(
        cfg,
        system_prompt=system_prompt,
        base_user_prompt=user_prompt,
        top_heading=top_heading,
        required_headings=required_headings,
        max_tokens=section_max_tokens,
        timeout_seconds=timeout_seconds,
    )
    if rebuilt.strip():
        text = rebuilt
    return _clean_markdown_document(text, top_heading=top_heading)


def _repair_markdown_tail(
    cfg: dict[str, Any],
    *,
    system_prompt: str,
    base_user_prompt: str,
    current_text: str,
    max_tokens: int,
    timeout_seconds: int,
) -> str:
    text = str(current_text or "").strip()
    if not text:
        return text
    last_line = next((line.rstrip() for line in reversed(text.splitlines()) if line.strip()), "")
    stripped = last_line.strip()
    terminal_chars = {"。", "！", "？", "!", "?", "…"}
    closing_chars = {")", "]", ">", "）", "】", "』", "」", "’", "”", "》", "|"}
    needs_tail_repair = False
    if _looks_truncated_markdown(text):
        needs_tail_repair = True
    elif stripped and stripped[-1] not in terminal_chars and stripped[-1] not in closing_chars:
        if re.match(r"^[-*+]\s+\S", stripped) and len(stripped) >= 8:
            needs_tail_repair = True
        elif not stripped.startswith(("#", "|")) and len(stripped) >= 12:
            needs_tail_repair = True
    if not needs_tail_repair:
        return text
    tail = generate_text(
        cfg,
        system_prompt=system_prompt,
        user_prompt=(
            f"{base_user_prompt}\n\n"
            "The draft below appears cut off near the end.\n"
            "Continue from where it stopped and finish the remaining content in Chinese markdown.\n"
            "Do not restart the document. Do not repeat completed sections.\n\n"
            f"Current draft:\n{_truncate(text, 7000)}"
        ),
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )
    tail = _strip_fenced_block(tail).strip()
    if not tail:
        return text
    return (text.rstrip() + "\n\n" + tail.lstrip()).strip()

def _chapter_filename(chapter_no: int) -> str:
    return f"第{chapter_no:03d}章.md"


def _normalize_chapter_digits(path: str) -> int | None:
    name = Path(path).name
    m = re.search(r"(\d+)\.md$", name)
    return int(m.group(1)) if m else None



def _canonical_chapter_heading(chapter_no: int, chapter_title: str) -> str:
    return f"# 第{chapter_no:03d}章 {chapter_title}".strip()



def _strip_continuation_artifacts(text: str, chapter_no: int, chapter_title: str) -> str:
    desired_heading = _canonical_chapter_heading(chapter_no, chapter_title)
    lines = text.splitlines()
    cleaned: list[str] = []
    seen_heading = False

    heading_pattern = re.compile(r"^#{1,6}\s*((?:\u7b2c)?\s*0*%d\s*\u7ae0|0*%d\s*\u7ae0).*$" % (chapter_no, chapter_no))
    artifact_pattern = re.compile(r"(\u7eed|\u4e0b|continued|continue)", re.IGNORECASE)
    prompt_pattern = re.compile(r"^(?:\u4e0b\u9762\u662f\u7b2c|\u5df2\u6709\u5185\u5bb9[:\uff1a]|\u7ee7\u7eed\u8865\u5b8c\u7b2c)")

    for raw in lines:
        line = raw.strip()
        if not line:
            cleaned.append("")
            continue
        if prompt_pattern.search(line):
            continue
        if line.startswith("#") and heading_pattern.search(line):
            if not seen_heading:
                cleaned.append(desired_heading)
                seen_heading = True
            continue
        if line.startswith("#") and artifact_pattern.search(line):
            continue
        cleaned.append(raw)

    result = "\n".join(cleaned).strip()
    if not result.startswith("#"):
        result = desired_heading + "\n\n" + result
    return result.strip()



def _merge_chapter_continuation(raw: str, tail: str, chapter_no: int, chapter_title: str) -> str:
    merged = raw.rstrip() + "\n\n" + tail.lstrip()
    return _strip_continuation_artifacts(merged, chapter_no, chapter_title)


def _iter_setting_files(paths) -> list[Path]:
    return [
        paths.setting / "world.md",
        paths.setting / "characters.yml",
        paths.setting / "cheats.yml",
        paths.setting / "plot_blueprint.md",
    ]


def _iter_outline_files(paths) -> list[Path]:
    return sorted(paths.outline.glob("*.md")) + sorted(paths.outline.glob("*.yml"))


def _sync_files_to_index(paths) -> None:
    for fp in _iter_setting_files(paths):
        if fp.exists():
            upsert_document(paths.index_file, path=str(fp.relative_to(paths.root)), kind="setting", content=_read_text(fp))
    for fp in _iter_outline_files(paths):
        if fp.exists():
            upsert_document(paths.index_file, path=str(fp.relative_to(paths.root)), kind="outline", content=_read_text(fp))
    for fp in sorted(paths.chapters.glob("*.md")):
        upsert_document(paths.index_file, path=str(fp.relative_to(paths.root)), kind="chapter", content=_read_text(fp))
    if paths.state_file.exists():
        upsert_document(paths.index_file, path=str(paths.state_file.relative_to(paths.root)), kind="runtime", content=_read_text(paths.state_file))


def _chapter_number_from_doc_path(path: str) -> int | None:
    m = re.search(r"(\\d+)\\.md$", Path(path).name)
    return int(m.group(1)) if m else None



def _filter_rag_hits_for_chapter(docs: list[dict[str, Any]], current_chapter_no: int | None) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for doc in docs:
        path = str(doc.get("path", ""))
        content = str(doc.get("content", "")).strip()
        if not content or "占位稿" in content:
            continue
        if current_chapter_no is not None and path.startswith("chapters"):
            chapter_no = _chapter_number_from_doc_path(path)
            if chapter_no is None:
                chapter_no = _normalize_chapter_digits(path)
            if chapter_no is not None and chapter_no >= current_chapter_no:
                continue
        key = (path, int(doc.get("chunk_index", -1)))
        if key in seen:
            continue
        seen.add(key)
        filtered.append(doc)
    return filtered



def _retrieve_rag_candidates(
    paths,
    cfg: dict[str, Any],
    query: str,
    top_k: int,
    *,
    current_chapter_no: int | None = None,
) -> list[dict[str, Any]]:
    rag_cfg = cfg.get("rag", {})
    candidate_k = max(top_k * 2, int(rag_cfg.get("candidate_k", max(top_k * 3, 18))))
    docs = search_documents(paths.index_file, query, top_k=candidate_k)
    docs = _filter_rag_hits_for_chapter(docs, current_chapter_no)
    if not docs:
        docs = _filter_rag_hits_for_chapter(recent_documents(paths.index_file, top_k=candidate_k), current_chapter_no)
    if not docs:
        return []

    for i, doc in enumerate(docs):
        doc.setdefault("_score", 1.0 / (1 + i))

    emb_candidates = docs[: min(len(docs), candidate_k)]
    if has_embedding_backend(cfg) and emb_candidates:
        try:
            vectors = embed_texts(cfg, [query] + [_truncate(d["content"], 900) for d in emb_candidates])
            qv = vectors[0]
            for i, doc in enumerate(emb_candidates, start=1):
                doc["_score"] += 0.8 * cosine_similarity(qv, vectors[i])
        except Exception as exc:  # noqa: BLE001
            _write_log(paths.logs / "rag", "rag-embedding-error", f"{exc}\n")

    rerank_candidates = docs[: min(len(docs), max(top_k * 2, 8))]
    if has_rerank_backend(cfg) and rerank_candidates:
        try:
            scores = rerank_scores(cfg, query=query, documents=[_truncate(d["content"], 700) for d in rerank_candidates])
            for i, doc in enumerate(rerank_candidates):
                doc["_score"] += 0.9 * (scores[i] if i < len(scores) else 0.0)
        except Exception as exc:  # noqa: BLE001
            _write_log(paths.logs / "rag", "rag-rerank-error", f"{exc}\n")

    docs.sort(key=lambda d: float(d.get("_score", 0.0)), reverse=True)
    return docs[:top_k]


def _find_volume_for_chapter(paths, chapter_no: int) -> tuple[int, dict[str, Any] | None]:
    for fp in sorted(paths.outline.glob("volume-*-chapters.yml")):
        data = _load_yaml(fp)
        for chapter in data.get("chapters", []):
            if int(chapter.get("chapter", -1)) == chapter_no:
                vol = int(re.search(r"volume-(\d+)-chapters\.yml", fp.name).group(1))
                return vol, chapter
    return 1, None


def _planned_chapter_numbers(paths) -> list[int]:
    numbers: list[int] = []
    for fp in sorted(paths.outline.glob("volume-*-chapters.yml")):
        data = _load_yaml(fp)
        chapters = data.get("chapters", [])
        if not isinstance(chapters, list):
            continue
        for item in chapters:
            if not isinstance(item, dict):
                continue
            try:
                chapter_no = int(item.get("chapter", -1))
            except Exception:
                continue
            if chapter_no > 0 and chapter_no not in numbers:
                numbers.append(chapter_no)
    return sorted(numbers)


def _missing_chapter_plan_message(paths, chapter_no: int) -> str:
    planned = _planned_chapter_numbers(paths)
    if not planned:
        return (
            f"chapter {chapter_no:04d} has not been planned yet. "
            "No chapter plans exist. Run `novel plan stories 1 --overwrite --allow-fallback` "
            "and then `novel plan chapters 1 --overwrite` first."
        )
    max_planned = max(planned)
    planned_volumes: list[int] = []
    for fp in sorted(paths.outline.glob("volume-*-chapters.yml")):
        data = _load_yaml(fp)
        chapters = data.get("chapters", [])
        if isinstance(chapters, list) and chapters:
            m = re.search(r"volume-(\d+)-chapters\.yml", fp.name)
            if m:
                planned_volumes.append(int(m.group(1)))
    next_volume = (max(planned_volumes) + 1) if planned_volumes else 1
    if chapter_no > max_planned:
        return (
            f"chapter {chapter_no:04d} has not been planned yet. "
            f"Current plans only go up to chapter {max_planned:04d}. "
            f"Continue planning first, for example: `novel plan stories {next_volume} --overwrite --allow-fallback` "
            f"and `novel plan chapters {next_volume} --overwrite`."
        )
    return (
        f"chapter {chapter_no:04d} is missing a usable chapter plan. "
        "Please regenerate the relevant outline first with "
        "`novel plan stories <volume> --overwrite --allow-fallback` and "
        "`novel plan chapters <volume> --overwrite`."
    )


def _chapter_plan_file(paths, volume_no: int) -> Path:
    return paths.outline / f"volume-{volume_no:02d}-chapters.yml"


def _persist_chapter_plan_updates(paths, volume_no: int, chapter_no: int, updates: dict[str, Any]) -> dict[str, Any] | None:
    chapters_file = _chapter_plan_file(paths, volume_no)
    data = _load_yaml(chapters_file)
    chapters = data.get("chapters", [])
    if not isinstance(chapters, list):
        return None
    updated_plan: dict[str, Any] | None = None
    changed = False
    for item in chapters:
        if not isinstance(item, dict):
            continue
        try:
            item_chapter = int(item.get("chapter", -1))
        except Exception:
            continue
        if item_chapter != chapter_no:
            continue
        for key, value in updates.items():
            if value is None:
                continue
            if isinstance(value, str):
                value = value.strip()
                if not value:
                    continue
            if item.get(key) != value:
                item[key] = value
                changed = True
        updated_plan = dict(item)
        break
    if changed:
        _dump_yaml(chapters_file, {"chapters": chapters})
    return updated_plan


def _generate_chapter_brief(paths, cfg: dict[str, Any], chapter_no: int, volume_no: int, chapter_plan: dict[str, Any]) -> dict[str, str]:
    title = str(chapter_plan.get("title", ""))
    goal = str(chapter_plan.get("goal", ""))
    story_id = str(chapter_plan.get("story_unit_id", ""))
    stories = _load_yaml(paths.outline / f"volume-{volume_no:02d}-stories.yml").get("stories", [])
    story_block = ""
    for item in stories:
        if str(item.get("id")) == story_id:
            story_block = yaml.safe_dump(item, allow_unicode=True, sort_keys=False)
            break
    previous_summary = ""
    _, previous_plan = _find_volume_for_chapter(paths, chapter_no - 1)
    if previous_plan:
        previous_summary = str(previous_plan.get("summary", ""))

    fallback_title = title or f"第{chapter_no:03d}章"
    fallback_goal = goal or "推进当前主线"
    fallback_summary = (
        f"本章围绕“{fallback_title}”展开，重点完成“{fallback_goal}”这一阶段目标，"
        "开场直接进入当前压力与冲突，并在章末留下下一步推进空间。"
    )
    fallback_done_when = goal or "开场直接进入当前压力与冲突，并在章末留下下一步推进空间。"
    fallback_opening = f"本章开始时，主角仍处在“{fallback_goal}”带来的压力之中。"
    fallback_ending = "本章结束时，阶段性结果已经落地，但新的风险或代价已经浮现。"
    fallback_hook = "章末留下新的压力、交易或对抗信号，为下一章推进做准备。"

    if not has_llm_backend(cfg):
        return {
            "summary": fallback_summary,
            "done_when": fallback_done_when,
            "opening_state": fallback_opening,
            "ending_state": fallback_ending,
            "hook": fallback_hook,
        }

    system = (
        "You create chapter contracts for a serialized Chinese web novel. Return JSON only. "
        "Keys: summary, done_when, opening_state, ending_state, hook. "
        "summary should cover this chapter only. done_when must be a concrete completion condition."
    )
    user = (
        f"Volume: {volume_no:02d}\n"
        f"Chapter: {chapter_no:03d}\n"
        f"Title: {title}\n"
        f"Goal: {goal}\n"
        f"Story Unit: {story_id}\n\n"
        f"Story Unit Detail:\n{_truncate(story_block, 1800) or 'N/A'}\n\n"
        f"Previous Chapter Brief:\n{_truncate(previous_summary, 600) or 'N/A'}\n\n"
        "Return JSON:\n"
        '{"summary": "...", "done_when": "...", "opening_state": "...", "ending_state": "...", "hook": "..."}\n\n'
        "Rules:\n"
        "1) The summary must cover this chapter only, not future chapters.\n"
        "2) done_when must describe a concrete event or state change that marks chapter completion.\n"
        "3) hook must be brief and point to the next pressure, not a full next chapter summary.\n"
        "4) Keep everything concrete and action-oriented.\n"
    )
    try:
        raw = generate_text(
            cfg,
            system_prompt=system,
            user_prompt=user,
            max_tokens=min(max(1000, int(cfg.get("llm", {}).get("max_tokens", 3200))), 1400),
            timeout_seconds=max(90, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
        )
        data = _parse_llm_json_object(raw)
        if not isinstance(data, dict):
            raise RuntimeError("chapter brief parse failed: not dict")
        return {
            "summary": str(data.get("summary", "")).strip() or fallback_summary,
            "done_when": str(data.get("done_when", "")).strip() or fallback_done_when,
            "opening_state": str(data.get("opening_state", "")).strip() or fallback_opening,
            "ending_state": str(data.get("ending_state", "")).strip() or fallback_ending,
            "hook": str(data.get("hook", "")).strip() or fallback_hook,
        }
    except Exception as exc:  # noqa: BLE001
        _write_log(paths.logs / "write", f"chapter-brief-error-{chapter_no:04d}", f"{exc}\n")
        return {
            "summary": fallback_summary,
            "done_when": fallback_done_when,
            "opening_state": fallback_opening,
            "ending_state": fallback_ending,
            "hook": fallback_hook,
        }

def _ensure_chapter_brief(paths, cfg: dict[str, Any], chapter_no: int, chapter_plan: dict[str, Any] | None) -> dict[str, Any] | None:
    if chapter_plan is None:
        return None
    volume_no, _ = _find_volume_for_chapter(paths, chapter_no)
    required_keys = ("summary", "done_when", "opening_state", "ending_state", "hook")
    if all(str(chapter_plan.get(key, "")).strip() for key in required_keys):
        return chapter_plan
    brief = _generate_chapter_brief(paths, cfg, chapter_no, volume_no, chapter_plan)
    updated_plan = _persist_chapter_plan_updates(paths, volume_no, chapter_no, brief)
    return updated_plan or {**chapter_plan, **brief}


def _default_scene_conflict(scene_index: int, *, title: str, summary: str, done_when: str, opening_state: str, ending_state: str, hook: str, must_happen: list[str]) -> str:
    primary = next((item for item in must_happen if str(item).strip()), "")
    if scene_index == 1:
        base = opening_state or summary or title or "主角被迫正面迎接本章开场压力。"
        return f"开场必须先稳住局面，否则“{base}”这条线会立刻失控。"
    if scene_index == 2:
        base = primary or summary or done_when or title or "主角必须顶住中段升级后的正面冲突。"
        return f"中段冲突要把“{base}”推到无法回避的程度，逼主角当场做选择。"
    base = done_when or ending_state or hook or primary or summary or title or "主角必须拿到本章结果。"
    return f"收束段必须围绕“{base}”打出结果，否则前面铺垫都会落空。"


def _normalize_scene_items(raw_scenes: Any, *, chapter_no: int, target_words: int, title: str, summary: str, done_when: str, opening_state: str, ending_state: str, hook: str) -> list[dict[str, Any]]:
    if isinstance(raw_scenes, list) and raw_scenes:
        scenes = raw_scenes
    else:
        scene_budget = max(250, int(target_words / 3))
        scenes = [
            {
                "id": f"c{chapter_no:03d}-s1",
                "purpose": "建立开场压力，明确本场目标与代价。",
                "must_happen": [opening_state or summary or title],
                "conflict": "",
                "target_words": scene_budget,
                "end_state": "主角被迫采取本章第一步行动。",
            },
            {
                "id": f"c{chapter_no:03d}-s2",
                "purpose": "把核心冲突推到正面碰撞，迫使局势升级。",
                "must_happen": [summary or done_when or title, done_when or summary or title],
                "conflict": "",
                "target_words": scene_budget,
                "end_state": ending_state or done_when or "局势升级到无法回避的下一阶段。",
            },
            {
                "id": f"c{chapter_no:03d}-s3",
                "purpose": "打出阶段结果并在结尾挂出下一轮压力。",
                "must_happen": [done_when or ending_state or summary, hook or ending_state or done_when],
                "conflict": "",
                "target_words": max(220, target_words - scene_budget * 2),
                "end_state": hook or ending_state or "新的压力已经显形，下一章必须接上。",
            },
        ]

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(scenes, start=1):
        if not isinstance(item, dict):
            continue
        must_happen = item.get("must_happen", [])
        if not isinstance(must_happen, list):
            must_happen = [str(must_happen)] if must_happen else []
        cleaned_must_happen = [str(x).strip() for x in must_happen if str(x).strip()]
        normalized.append(
            {
                "id": str(item.get("id") or f"c{chapter_no:03d}-s{idx}"),
                "purpose": str(item.get("purpose") or f"场景{idx}承担明确推进任务").strip(),
                "must_happen": cleaned_must_happen,
                "conflict": str(item.get("conflict") or _default_scene_conflict(idx, title=title, summary=summary, done_when=done_when, opening_state=opening_state, ending_state=ending_state, hook=hook, must_happen=cleaned_must_happen)).strip(),
                "target_words": int(item.get("target_words") or max(220, int(target_words / max(len(scenes), 3)))),
                "end_state": str(item.get("end_state") or "场景结束时必须形成新的局面变化。").strip(),
            }
        )
    if not normalized:
        return _normalize_scene_items([], chapter_no=chapter_no, target_words=target_words, title=title, summary=summary, done_when=done_when, opening_state=opening_state, ending_state=ending_state, hook=hook)
    if len(normalized) < 3:
        fallback_scenes = _normalize_scene_items([], chapter_no=chapter_no, target_words=target_words, title=title, summary=summary, done_when=done_when, opening_state=opening_state, ending_state=ending_state, hook=hook)
        normalized.extend(fallback_scenes[len(normalized):])
    return normalized


def _scene_conflicts_missing(raw_scenes: Any) -> bool:
    if not isinstance(raw_scenes, list) or not raw_scenes:
        return True
    for item in raw_scenes:
        if not isinstance(item, dict):
            return True
        if not str(item.get("conflict") or "").strip():
            return True
    return False


def _fill_scene_conflicts_with_llm(paths, cfg: dict[str, Any], chapter_no: int, chapter_plan: dict[str, Any], raw_scenes: list[dict[str, Any]], *, target_words: int) -> list[dict[str, Any]]:
    if not has_llm_backend(cfg) or not isinstance(raw_scenes, list) or not raw_scenes:
        return raw_scenes
    title = str(chapter_plan.get("title", ""))
    summary = str(chapter_plan.get("summary", ""))
    done_when = str(chapter_plan.get("done_when", ""))
    opening_state = str(chapter_plan.get("opening_state", ""))
    ending_state = str(chapter_plan.get("ending_state", ""))
    hook = str(chapter_plan.get("hook", ""))
    try:
        system = (
            "You repair scene plans for a Chinese web novel chapter. Return JSON only. "
            "Fill the missing or weak conflict field for every scene. Each conflict must be concrete, action-driving, "
            "and specific to this scene rather than generic advice."
        )
        scene_payload = []
        for item in raw_scenes:
            if not isinstance(item, dict):
                continue
            scene_payload.append({
                "id": str(item.get("id") or ""),
                "purpose": str(item.get("purpose") or "").strip(),
                "must_happen": item.get("must_happen") if isinstance(item.get("must_happen"), list) else [],
                "end_state": str(item.get("end_state") or "").strip(),
                "conflict": str(item.get("conflict") or "").strip(),
            })
        user = (
            f"Chapter: {chapter_no:03d}\n"
            f"Title: {title}\n"
            f"Target words: about {target_words} Chinese characters\n"
            f"Summary: {summary}\n"
            f"Done when: {done_when}\n"
            f"Opening state: {opening_state}\n"
            f"Ending state: {ending_state}\n"
            f"Hook: {hook}\n\n"
            "Return JSON with key scenes. Each item must include: id, conflict.\n"
            "Do not rewrite the plan. Only fill or sharpen conflict.\n"
            "Conflict should describe the concrete pressure, collision, or impossible choice in that exact scene.\n\n"
            f"Scenes to repair:\n{json.dumps(scene_payload, ensure_ascii=False, indent=2)}"
        )
        raw = generate_text(
            cfg,
            system_prompt=system,
            user_prompt=user,
            max_tokens=min(max(700, int(cfg.get("llm", {}).get("max_tokens", 3200))), 1200),
            timeout_seconds=max(90, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
        )
        data = _parse_llm_json_object(raw)
        fixed = data.get("scenes", []) if isinstance(data, dict) else []
        if not isinstance(fixed, list) or not fixed:
            return raw_scenes
        by_id: dict[str, str] = {}
        for item in fixed:
            if isinstance(item, dict):
                scene_id = str(item.get("id") or "").strip()
                if scene_id:
                    by_id[scene_id] = str(item.get("conflict") or "").strip()
        merged = []
        for item in raw_scenes:
            if not isinstance(item, dict):
                continue
            updated = dict(item)
            repaired = by_id.get(str(item.get("id") or "").strip(), "")
            if repaired:
                updated["conflict"] = repaired
            merged.append(updated)
        return merged or raw_scenes
    except Exception as exc:  # noqa: BLE001
        _write_log(paths.logs / "write", f"chapter-scenes-conflict-fill-error-{chapter_no:04d}", f"{exc}\n")
        return raw_scenes


def _generate_chapter_scenes(paths, cfg: dict[str, Any], chapter_no: int, volume_no: int, chapter_plan: dict[str, Any], *, target_words: int) -> list[dict[str, Any]]:
    title = str(chapter_plan.get("title", ""))
    summary = str(chapter_plan.get("summary", ""))
    done_when = str(chapter_plan.get("done_when", ""))
    opening_state = str(chapter_plan.get("opening_state", ""))
    ending_state = str(chapter_plan.get("ending_state", ""))
    hook = str(chapter_plan.get("hook", ""))

    if not has_llm_backend(cfg):
        return _normalize_scene_items([], chapter_no=chapter_no, target_words=target_words, title=title, summary=summary, done_when=done_when, opening_state=opening_state, ending_state=ending_state, hook=hook)

    system = (
        "You create chapter scene plans for a Chinese serialized web novel. Return JSON only with key scenes. "
        "Each scene item must include id, purpose, must_happen, conflict, target_words, end_state. "
        "Conflict is mandatory and must be specific, concrete, and action-driving for that exact scene. "
        "Do not use generic phrases like 'push the conflict forward' or 'the tension rises'."
    )
    user = (
        f"Chapter: {chapter_no:03d}\n"
        f"Title: {title}\n"
        f"Target words: about {target_words} Chinese characters\n"
        f"Summary: {summary}\n"
        f"Done when: {done_when}\n"
        f"Opening state: {opening_state}\n"
        f"Ending state: {ending_state}\n"
        f"Hook: {hook}\n\n"
        "Return JSON like:\n"
        '{"scenes": [{"id": "c007-s1", "purpose": "...", "must_happen": ["..."], "conflict": "...", "target_words": 700, "end_state": "..."}]}\n\n'
        "Rules:\n"
        "1) Create 3 to 5 scenes only.\n"
        "2) Every scene must include a conflict field.\n"
        "3) Conflict must name the concrete pressure, collision, or impossible choice in that scene.\n"
        "4) The final scene must land the chapter ending and hook.\n"
        "5) Do not move beyond this chapter.\n"
    )
    try:
        raw = generate_text(
            cfg,
            system_prompt=system,
            user_prompt=user,
            max_tokens=min(max(1000, int(cfg.get("llm", {}).get("max_tokens", 3200))), 1800),
            timeout_seconds=max(90, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
        )
        data = _parse_llm_json_object(raw)
        raw_scenes = data.get("scenes", []) if isinstance(data, dict) else []
    except Exception as exc:  # noqa: BLE001
        _write_log(paths.logs / "write", f"chapter-scenes-error-{chapter_no:04d}", f"{exc}\n")
        raw_scenes = []

    if _scene_conflicts_missing(raw_scenes):
        raw_scenes = _fill_scene_conflicts_with_llm(paths, cfg, chapter_no, chapter_plan, raw_scenes if isinstance(raw_scenes, list) else [], target_words=target_words)

    return _normalize_scene_items(raw_scenes, chapter_no=chapter_no, target_words=target_words, title=title, summary=summary, done_when=done_when, opening_state=opening_state, ending_state=ending_state, hook=hook)


def _ensure_chapter_scenes(paths, cfg: dict[str, Any], chapter_no: int, chapter_plan: dict[str, Any] | None, *, target_words: int) -> dict[str, Any] | None:
    if chapter_plan is None:
        return None
    existing = chapter_plan.get("scenes")
    if isinstance(existing, list) and existing:
        chapter_plan = dict(chapter_plan)
        chapter_plan["scenes"] = _normalize_scene_items(existing, chapter_no=chapter_no, target_words=target_words, title=str(chapter_plan.get("title", "")), summary=str(chapter_plan.get("summary", "")), done_when=str(chapter_plan.get("done_when", "")), opening_state=str(chapter_plan.get("opening_state", "")), ending_state=str(chapter_plan.get("ending_state", "")), hook=str(chapter_plan.get("hook", "")))
        return chapter_plan
    volume_no, _ = _find_volume_for_chapter(paths, chapter_no)
    scenes = _generate_chapter_scenes(paths, cfg, chapter_no, volume_no, chapter_plan, target_words=target_words)
    updated_plan = _persist_chapter_plan_updates(paths, volume_no, chapter_no, {"scenes": scenes})
    if updated_plan is not None:
        return updated_plan
    chapter_plan = dict(chapter_plan)
    chapter_plan["scenes"] = scenes
    return chapter_plan


def _build_small_context(paths, cfg: dict[str, Any], chapter_no: int, chapter_plan: dict[str, Any] | None, *, use_rag: bool) -> dict[str, Any]:
    volume_no, _ = _find_volume_for_chapter(paths, chapter_no)
    target_words = int(cfg.get("project", {}).get("chapter", {}).get("target_words", 2500))
    chapter_plan = _ensure_chapter_brief(paths, cfg, chapter_no, chapter_plan)
    chapter_plan = _ensure_chapter_scenes(paths, cfg, chapter_no, chapter_plan, target_words=target_words)
    world = _read_text(paths.setting / "world.md")
    blueprint = _read_text(paths.setting / "plot_blueprint.md")
    volume_md = _read_text(paths.outline / f"volume-{volume_no:02d}.md")
    stories = _load_yaml(paths.outline / f"volume-{volume_no:02d}-stories.yml").get("stories", [])

    state: dict[str, Any] = {}
    if paths.state_file.exists():
        try:
            state = json.loads(paths.state_file.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            state = {}

    goal = "待补充"
    next_step = "待补充"
    story_id = ""
    chapter_title = "未命名章节"
    chapter_summary = ""
    done_when = ""
    opening_state = ""
    ending_state = ""
    hook = ""
    style_notes = "番茄爽文向：语言直接，句子偏短，冲突快进，少抒情，多动作，多结果，章末必须挂钩子。"
    scenes: list[dict[str, Any]] = []
    if chapter_plan:
        goal = str(chapter_plan.get("goal", goal))
        story_id = str(chapter_plan.get("story_unit_id", ""))
        chapter_title = str(chapter_plan.get("title", chapter_title))
        chapter_summary = str(chapter_plan.get("summary", "")).strip()
        done_when = str(chapter_plan.get("done_when", "")).strip()
        opening_state = str(chapter_plan.get("opening_state", "")).strip()
        ending_state = str(chapter_plan.get("ending_state", "")).strip()
        hook = str(chapter_plan.get("hook", "")).strip()
        style_notes = str(chapter_plan.get("style_notes", style_notes)).strip()
        scenes = chapter_plan.get("scenes", []) if isinstance(chapter_plan.get("scenes"), list) else []
        next_step = f"推进故事单元 {story_id}" if story_id else next_step

    story_block = ""
    if story_id:
        for item in stories:
            if str(item.get("id")) == story_id:
                story_block = yaml.safe_dump(item, allow_unicode=True, sort_keys=False)
                break

    top_k = int(cfg.get("rag", {}).get("top_k", 8))
    retrieval_query = f"?{volume_no:02d}? {story_id} {goal} {chapter_summary} ?{chapter_no}?"
    rag_hits = _retrieve_rag_candidates(paths, cfg, retrieval_query, top_k, current_chapter_no=chapter_no) if use_rag else []

    chars = state.get("characters", []) if isinstance(state.get("characters"), list) else []
    scene_plan_text = yaml.safe_dump({"scenes": scenes}, allow_unicode=True, sort_keys=False) if scenes else "scenes: []\n"
    return {
        "background": _truncate(f"{world}\n\n{blueprint}", 1800),
        "current_unit": _truncate(f"{volume_md}\n\n{story_block}", 1600),
        "characters_state": _truncate(
            yaml.safe_dump({"characters": chars[:6], "cheats": state.get("cheats", [])}, allow_unicode=True, sort_keys=False),
            1000,
        ),
        "goal_next": _truncate(f"目标: {goal}\n下一步: {next_step}\n完成条件: {done_when or goal}", 700),
        "chapter_title": chapter_title,
        "chapter_summary": _truncate(chapter_summary or goal, 900),
        "done_when": _truncate(done_when or goal, 240),
        "opening_state": _truncate(opening_state, 220),
        "ending_state": _truncate(ending_state, 220),
        "hook": _truncate(hook, 220),
        "style_notes": _truncate(style_notes, 240),
        "scene_plan": _truncate(scene_plan_text, 1800),
        "scenes": scenes,
        "rag_hits": rag_hits,
        "volume_no": volume_no,
    }

def _ensure_chapter_heading(content: str, chapter_no: int, chapter_title: str) -> str:
    desired = f"# ?{chapter_no:03d}? {chapter_title}".strip()
    lines = content.splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            lines[i] = desired
            return "\n".join(lines).rstrip() + "\n"
        break
    return desired + "\n\n" + content.strip() + "\n"

def _strip_scene_artifacts(text: str) -> str:
    lines = text.splitlines()
    cleaned: list[str] = []
    for idx, raw in enumerate(lines):
        line = raw.strip()
        lowered = line.lower()
        if idx == 0 and line.startswith("#"):
            continue
        if lowered.startswith("scene ") or lowered.startswith("scene:") or line.startswith("第") or line.startswith("Scene") or line.startswith("###"):
            continue
        cleaned.append(raw)
    return "\n".join(cleaned).strip()

def _generate_scene_content(
    cfg: dict[str, Any],
    *,
    chapter_no: int,
    chapter_title: str,
    chapter_summary: str,
    done_when: str,
    target_words: int,
    min_words: int,
    max_words: int,
    context: dict[str, Any],
    scene: dict[str, Any],
    prior_text: str,
    rag_snippets: str,
    timeout_seconds: int,
    max_tokens: int,
) -> tuple[str, bool]:
    system = "You are writing one scene of a Chinese web novel chapter. Write in a direct, fast, high-density tomato-webnovel style. Output markdown paragraphs only, no headings."
    scene_words = int(scene.get("target_words") or max(220, int(target_words / 3)))
    must_happen = scene.get("must_happen", []) if isinstance(scene.get("must_happen"), list) else []
    user = (
        f"Chapter: {chapter_no:03d} {chapter_title}\n"
        f"Chapter target length: about {target_words} Chinese characters, acceptable range {min_words}-{max_words}.\n"
        f"Current scene target: about {scene_words} Chinese characters.\n"
        f"Chapter summary: {chapter_summary}\n"
        f"Chapter completion condition: {done_when}\n"
        f"Scene purpose: {scene.get('purpose', '')}\n"
        f"Scene end state: {scene.get('end_state', '')}\n"
        f"Must happen in this scene: {'; '.join(str(x) for x in must_happen) or 'N/A'}\n\n"
        f"Opening state: {context.get('opening_state', '')}\n"
        f"Expected ending state: {context.get('ending_state', '')}\n"
        f"Hook: {context.get('hook', '')}\n\n"
        "Already written chapter text summary:\n"
        f"{_truncate(prior_text, 1400) if prior_text else '尚未开始本章正文'}\n\n"
        f"[Background]\n{context['background']}\n\n"
        f"[Current Unit]\n{context['current_unit']}\n\n"
        f"[Characters & State]\n{context['characters_state']}\n\n"
        f"[Scene Plan]\n{context['scene_plan']}\n\n"
        f"[RAG References]\n{rag_snippets or 'N/A'}\n\n"
        "Rules:\n"
        "1) Write only this scene, not the whole chapter.\n"
        "2) Do not repeat chapter title or add section headings.\n"
        "3) End when this scene's end state lands, but leave room for later scenes unless this is the final scene.\n"
    )
    raw = generate_text(
        cfg,
        system_prompt=system,
        user_prompt=user,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )
    raw = _strip_scene_artifacts(raw)
    continued = False
    rounds = 0
    while raw.strip() and _looks_truncated_text(raw) and rounds < 2:
        tail = generate_text(
            cfg,
            system_prompt=system,
            user_prompt=(
                f"Continue the same scene for chapter {chapter_no:03d} {chapter_title}.\n"
                "Do not restart the scene. Do not add headings.\n"
                f"Finish only the missing part so this scene reaches: {scene.get('end_state', '')}.\n\n"
                f"Current partial scene:\n{_truncate(raw, 2200)}"
            ),
            max_tokens=max(500, int(max_tokens * 0.45)),
            timeout_seconds=timeout_seconds,
        )
        if not tail.strip():
            break
        raw = (raw.rstrip() + "\n\n" + _strip_scene_artifacts(tail)).strip()
        rounds += 1
        continued = True
    return raw.strip(), continued

def _validate_chapter_completion(content: str, context: dict[str, Any], *, target_words: int) -> dict[str, Any]:
    body = content.strip()
    text_len = len(body)
    done_when = str(context.get("done_when") or "").strip()
    hook = str(context.get("hook") or "").strip()
    ending_state = str(context.get("ending_state") or "").strip()
    scenes = context.get("scenes", []) if isinstance(context.get("scenes"), list) else []
    min_words = max(800, int(target_words * 0.75))
    max_words = max(min_words + 300, int(target_words * 1.35))
    length_tolerance = max(80, int(target_words * 0.04))
    soft_min_words = max(700, min_words - int(length_tolerance * 0.5))
    soft_max_words = max_words + length_tolerance
    length_ok = soft_min_words <= text_len <= soft_max_words
    truncated = _looks_truncated_text(body)

    done_when_ok, done_hits = _contains_enough_terms(body, done_when, min_hits=1 if done_when else 0)
    hook_window = body[-2200:] if len(body) > 2200 else body
    hook_ok, hook_hits = _contains_enough_terms(hook_window, hook, min_hits=1 if hook else 0)
    if hook and not hook_ok:
        fallback_hook_text = "\n".join(
            item
            for item in [
                hook_window,
                ending_state,
                str((scenes[-1] or {}).get("end_state", "")).strip() if scenes else "",
            ]
            if str(item).strip()
        )
        hook_ok, hook_hits = _contains_enough_terms(fallback_hook_text, hook, min_hits=1)

    scene_reports: list[dict[str, Any]] = []
    covered_scenes = 0
    for scene in scenes:
        must_happen = scene.get("must_happen", []) if isinstance(scene.get("must_happen"), list) else []
        matched_terms: list[str] = []
        matched_items = 0
        for item in must_happen:
            ok, hits = _contains_enough_terms(body, str(item), min_hits=1 if str(item).strip() else 0)
            if ok:
                matched_items += 1
            for hit in hits:
                if hit not in matched_terms:
                    matched_terms.append(hit)
        needed = max(1, len(must_happen)) if must_happen else 0
        purpose_ok, purpose_hits = _contains_enough_terms(body, str(scene.get("purpose", "")), min_hits=1 if str(scene.get("purpose", "")).strip() else 0)
        end_state_ok, end_state_hits = _contains_enough_terms(body, str(scene.get("end_state", "")), min_hits=1 if str(scene.get("end_state", "")).strip() else 0)
        for hit in purpose_hits + end_state_hits:
            if hit not in matched_terms:
                matched_terms.append(hit)
        scene_ok = (matched_items >= max(1, min(needed, 1))) if must_happen else False
        if not scene_ok:
            scene_ok = bool(purpose_ok or end_state_ok)
        if not must_happen and not str(scene.get("purpose", "")).strip() and not str(scene.get("end_state", "")).strip():
            scene_ok = True
        if scene_ok:
            covered_scenes += 1
        scene_reports.append(
            {
                "id": str(scene.get("id", "")),
                "purpose": str(scene.get("purpose", "")),
                "matched_items": matched_items,
                "required_items": len(must_happen),
                "ok": scene_ok,
                "purpose_ok": purpose_ok,
                "end_state_ok": end_state_ok,
                "matched_terms": matched_terms[:10],
            }
        )

    completion_passed = bool((not truncated) and done_when_ok and (covered_scenes >= max(1, len(scenes) - 1 if scenes else 1)))
    if hook:
        completion_passed = completion_passed and hook_ok

    return {
        "passed": completion_passed,
        "target_words": target_words,
        "actual_length": text_len,
        "length_ok": length_ok,
        "min_length": min_words,
        "max_length": max_words,
        "soft_min_length": soft_min_words,
        "soft_max_length": soft_max_words,
        "length_tolerance": length_tolerance,
        "truncated": truncated,
        "done_when": {
            "text": done_when,
            "ok": done_when_ok,
            "matched_terms": done_hits,
        },
        "hook": {
            "text": hook,
            "ok": hook_ok if hook else True,
            "matched_terms": hook_hits,
        },
        "scene_coverage": {
            "covered": covered_scenes,
            "total": len(scenes),
            "details": scene_reports,
        },
    }


def _split_chapter_heading_and_body(content: str) -> tuple[str, str]:
    lines = content.splitlines()
    if not lines:
        return "", ""
    first = lines[0].strip()
    if first.startswith("#"):
        return lines[0].rstrip(), "\n".join(lines[1:]).strip()
    return "", content.strip()


def _completion_score(report: dict[str, Any]) -> int:
    score = 0
    if not isinstance(report, dict):
        return score
    if report.get("passed"):
        score += 100
    if report.get("length_ok"):
        score += 25
    if not report.get("truncated"):
        score += 30
    done_when = report.get("done_when", {}) if isinstance(report.get("done_when"), dict) else {}
    hook = report.get("hook", {}) if isinstance(report.get("hook"), dict) else {}
    scene_coverage = report.get("scene_coverage", {}) if isinstance(report.get("scene_coverage"), dict) else {}
    if done_when.get("ok"):
        score += 20
    if hook.get("ok"):
        score += 10
    score += int(scene_coverage.get("covered", 0)) * 5
    if report.get("actual_length"):
        target = int(report.get("target_words", 0) or 0)
        actual = int(report.get("actual_length", 0) or 0)
        if target > 0:
            score -= int(abs(actual - target) / max(200, target * 0.1))
    return score


def _should_attempt_overlength_recovery(report: dict[str, Any]) -> bool:
    if not isinstance(report, dict) or report.get("passed"):
        return False
    if report.get("truncated"):
        return True
    if not report.get("length_ok"):
        return True
    done_when = report.get("done_when", {}) if isinstance(report.get("done_when"), dict) else {}
    return not done_when.get("ok", False)


def _completion_failure_reasons(report: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if not isinstance(report, dict):
        return ["completion report missing"]
    if report.get("truncated"):
        reasons.append("chapter text appears truncated")
    if not report.get("length_ok", True):
        actual = int(report.get("actual_length", 0) or 0)
        min_len = int(report.get("min_length", 0) or 0)
        max_len = int(report.get("max_length", 0) or 0)
        soft_min_len = int(report.get("soft_min_length", min_len) or min_len)
        soft_max_len = int(report.get("soft_max_length", max_len) or max_len)
        reasons.append(f"chapter length {actual} outside expected range {min_len}-{max_len} (soft limit {soft_min_len}-{soft_max_len})")
    done_when = report.get("done_when", {}) if isinstance(report.get("done_when"), dict) else {}
    if not done_when.get("ok", True):
        reasons.append("done_when condition not clearly reached")
    hook = report.get("hook", {}) if isinstance(report.get("hook"), dict) else {}
    if not hook.get("ok", True):
        reasons.append("chapter hook did not land clearly enough")
    scene_coverage = report.get("scene_coverage", {}) if isinstance(report.get("scene_coverage"), dict) else {}
    covered = int(scene_coverage.get("covered", 0) or 0)
    total = int(scene_coverage.get("total", 0) or 0)
    required = max(1, total - 1 if total else 1)
    if covered < required:
        reasons.append(f"scene coverage too low: covered {covered}/{total}, required {required}")
    return reasons


def _recover_chapter_overlength(
    cfg: dict[str, Any],
    *,
    chapter_no: int,
    chapter_title: str,
    content: str,
    context: dict[str, Any],
    report: dict[str, Any],
    target_words: int,
    timeout_seconds: int,
    max_tokens: int,
) -> tuple[str, dict[str, Any]] | None:
    if not has_llm_backend(cfg):
        return None

    heading, body = _split_chapter_heading_and_body(content)
    if not body.strip():
        return None

    actual_len = len(body)
    keep_chars = min(max(int(target_words * 0.6), 900), max(actual_len - 500, 900))
    if report.get("truncated"):
        keep_chars = min(keep_chars, max(700, int(actual_len * 0.55)))
    prefix = body[:keep_chars].rstrip()
    if len(prefix) < 400:
        return None
    prefix = re.sub(r"\n{3,}$", "\n\n", prefix)

    done_when = str(context.get("done_when") or "")
    hook = str(context.get("hook") or "")
    ending_state = str(context.get("ending_state") or "")
    chapter_summary = str(context.get("chapter_summary") or "")
    scene_plan = str(context.get("scene_plan") or "")

    system = "You repair only the ending portion of a Chinese web novel chapter. Keep the same direct tomato-webnovel style. Output markdown paragraphs only, no heading."
    user = (
        f"Chapter: {chapter_no:03d} {chapter_title}\n"
        f"Target length: about {target_words} Chinese characters.\n"
        f"Current chapter failed completion check because: truncated={report.get('truncated')}, length_ok={report.get('length_ok')}, done_when_ok={bool((report.get('done_when') or {}).get('ok', False))}, hook_ok={bool((report.get('hook') or {}).get('ok', False))}.\n\n"
        "Keep the following prefix exactly as already written, and rewrite only the ending that comes after it.\n"
        "Do not restart the chapter. Do not repeat the heading. Do not add notes.\n\n"
        f"Required completion condition: {done_when}\n"
        f"Expected ending state: {ending_state}\n"
        f"Hook to land: {hook}\n"
        f"Chapter summary: {chapter_summary}\n\n"
        f"[Scene Plan]\n{_truncate(scene_plan, 1200)}\n\n"
        f"[Locked Prefix]\n{_truncate(prefix, 2800)}\n\n"
        "Task:\n"
        "1) Continue from the locked prefix only.\n"
        "2) Land the chapter naturally within a shorter, tighter ending.\n"
        "3) Make sure the chapter clearly reaches the completion condition and ends with the required hook.\n"
    )
    try:
        tail = generate_text(
            cfg,
            system_prompt=system,
            user_prompt=user,
            max_tokens=max(800, min(max_tokens, 1800)),
            timeout_seconds=max(120, timeout_seconds),
        )
    except Exception:
        return None
    if not tail.strip():
        return None
    repaired_body = (prefix + "\n\n" + _strip_scene_artifacts(_strip_continuation_artifacts(tail, chapter_no, chapter_title))).strip()
    repaired = (heading + "\n\n" + repaired_body).strip() if heading else repaired_body
    repaired = _ensure_chapter_heading(repaired, chapter_no, chapter_title)
    repaired_report = _validate_chapter_completion(repaired, context, target_words=target_words)
    if _completion_score(repaired_report) <= _completion_score(report):
        return None
    return repaired, repaired_report


def _repair_failed_chapter_completion(
    paths,
    cfg: dict[str, Any],
    *,
    chapter_no: int,
    chapter_plan: dict[str, Any] | None,
    content: str,
    report: dict[str, Any],
    no_rag: bool,
) -> tuple[str, dict[str, Any]] | None:
    if not has_llm_backend(cfg):
        return None
    context = _build_small_context(paths, cfg, chapter_no, chapter_plan, use_rag=(not no_rag))
    chapter_title = str(context.get("chapter_title") or f"第{chapter_no:03d}章")
    target_words = int(cfg.get("project", {}).get("chapter", {}).get("target_words", 2500))
    heading, body = _split_chapter_heading_and_body(content)
    if not body.strip():
        return None

    # Keep a stable front section and let the model rewrite the ending so it can
    # explicitly land done_when / hook without restarting the chapter.
    keep_chars = min(max(int(target_words * 0.55), 900), max(len(body) - 400, 900))
    prefix = body[:keep_chars].rstrip()
    if len(prefix) < 400:
        prefix = body[: max(400, int(len(body) * 0.45))].rstrip()
    if len(prefix) < 300:
        return None
    prefix = re.sub(r"\n{3,}$", "\n\n", prefix)

    llm_cfg = cfg.get("llm", {})
    timeout_seconds = max(120, int(llm_cfg.get("timeout_seconds", 60) or 60))
    max_tokens = min(max(1200, int(llm_cfg.get("max_tokens", 3200) or 3200)), 2400)
    reasons = "; ".join(_completion_failure_reasons(report))

    system = (
        "You repair only the ending portion of a Chinese web novel chapter. "
        "Keep the same direct tomato-webnovel style. Output markdown paragraphs only, no heading."
    )
    user = (
        f"Chapter: {chapter_no:03d} {chapter_title}\n"
        f"Target length: about {target_words} Chinese characters.\n"
        f"Current completion failures: {reasons or 'unknown'}.\n\n"
        "Keep the following prefix exactly as already written, and rewrite only the ending after it.\n"
        "Do not restart the chapter. Do not repeat the heading. Do not add notes.\n\n"
        f"Required completion condition: {context.get('done_when', '')}\n"
        f"Expected ending state: {context.get('ending_state', '')}\n"
        f"Hook to land: {context.get('hook', '')}\n"
        f"Chapter summary: {context.get('chapter_summary', '')}\n\n"
        f"[Scene Plan]\n{_truncate(str(context.get('scene_plan', '')), 1400)}\n\n"
        f"[Locked Prefix]\n{_truncate(prefix, 3200)}\n\n"
        "Task:\n"
        "1) Continue from the locked prefix only.\n"
        "2) Make the remaining scenes/payoffs land clearly.\n"
        "3) Ensure the chapter reaches done_when and ends with the hook.\n"
        "4) Keep the total chapter length near the target instead of expanding too far.\n"
    )
    try:
        tail = generate_text(
            cfg,
            system_prompt=system,
            user_prompt=user,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )
    except Exception:
        return None
    if not tail.strip():
        return None
    repaired_body = (prefix + "\n\n" + _strip_scene_artifacts(_strip_continuation_artifacts(tail, chapter_no, chapter_title))).strip()
    repaired = (heading + "\n\n" + repaired_body).strip() if heading else repaired_body
    repaired = _ensure_chapter_heading(repaired, chapter_no, chapter_title)
    repaired_report = _validate_chapter_completion(repaired, context, target_words=target_words)
    if _completion_score(repaired_report) <= _completion_score(report):
        return None
    return repaired, repaired_report

def _fallback_chapter_text(target_words: int, chapter_no: int, chapter_title: str, context: dict[str, Any], mode: str) -> str:
    return (
        f"# \u7b2c{chapter_no:03d}\u7ae0 {chapter_title}\n\n"
        "## \u7ae0\u8282\u76ee\u6807\n"
        f"- {context['goal_next']}\n\n"
        "## \u6b63\u6587\n"
        f"\u5f53\u524d\u672a\u62ff\u5230 LLM \u6b63\u6587\u8f93\u51fa\uff0c\u76ee\u6807\u5b57\u6570\u7ea6 {target_words} \u5b57\u3002\n\n"
        "\u8fd9\u91cc\u4fdd\u7559\u7ae0\u8282\u7ed3\u6784\uff0c\u7b49\u5f85\u540e\u7eed\u91cd\u65b0\u751f\u6210\u6b63\u6587\u3002\n"
        "\u53ef\u7ed3\u5408 scene \u8ba1\u5212\u3001\u5b8c\u6210\u6761\u4ef6\u548c RAG \u4e0a\u4e0b\u6587\u91cd\u65b0\u751f\u6210\u3002\n"
        "\u82e5\u5f53\u524d\u7ae0\u751f\u6210\u5f02\u5e38\uff0c\u5efa\u8bae\u68c0\u67e5 completion \u65e5\u5fd7\u3002\n\n"
        "## \u5907\u6ce8\n"
        "- \u5f53\u524d\u4e3a\u964d\u7ea7\u5360\u4f4d\u5185\u5bb9\uff0c\u8bf7\u91cd\u65b0\u751f\u6210\u672c\u7ae0\u3002\n\n"
        f"> mode: {mode}\n"
    )

def _generate_chapter_content(paths, cfg: dict[str, Any], chapter_no: int, chapter_plan: dict[str, Any] | None, *, fast: bool, minimal: bool, no_rag: bool) -> tuple[str, dict[str, Any]]:
    mode = "minimal" if minimal else "fast" if fast else "standard"
    context = _build_small_context(paths, cfg, chapter_no, chapter_plan, use_rag=(not no_rag))
    target_words = int(cfg.get("project", {}).get("chapter", {}).get("target_words", 2500))
    min_words = max(800, int(target_words * 0.85))
    max_words = max(min_words + 200, int(target_words * 1.15))
    chapter_title = str(context.get("chapter_title") or "未命名章节")
    chapter_summary = str(context.get("chapter_summary") or "")
    done_when = str(context.get("done_when") or "")
    scenes = context.get("scenes", []) if isinstance(context.get("scenes"), list) else []
    meta: dict[str, Any] = {
        "llm_used": False,
        "llm_continued": False,
        "fallback_used": False,
        "rag_used": not no_rag,
        "rag_hits": [
            {"path": h.get("path"), "score": h.get("_score", 0.0), "chunk_index": h.get("chunk_index", -1)}
            for h in context.get("rag_hits", [])
        ],
        "chapter_brief": {
            "summary": chapter_summary,
            "done_when": done_when,
        },
        "scene_count": len(scenes),
    }

    if has_llm_backend(cfg):
        llm_cfg = cfg.get("llm", {})
        base_timeout = int(llm_cfg.get("timeout_seconds", 60))
        llm_cap = max(1200, int(llm_cfg.get("max_tokens", 3200)))
        scene_tokens = min(llm_cap, max(1000, min(int(target_words * 0.7), 2200)))
        hits = list(context.get("rag_hits", []))[:4]
        rag_snippets = "\n\n".join(
            f"[{i}] {h['path']}#{int(h.get('chunk_index', -1))} score={h.get('_score', 0):.3f}\n{_truncate(h['content'], 220)}"
            for i, h in enumerate(hits, start=1)
        )
        sections: list[str] = []
        any_continued = False
        last_error = ""

        fallback_scenes = _normalize_scene_items(
            [],
            chapter_no=chapter_no,
            target_words=target_words,
            title=chapter_title,
            summary=chapter_summary,
            done_when=done_when,
            opening_state=str(context.get('opening_state', '')),
            ending_state=str(context.get('ending_state', '')),
            hook=str(context.get('hook', '')),
        )
        active_scenes = scenes or fallback_scenes

        for idx, scene in enumerate(active_scenes, start=1):
            try:
                scene_text, continued = _generate_scene_content(
                    cfg,
                    chapter_no=chapter_no,
                    chapter_title=chapter_title,
                    chapter_summary=chapter_summary,
                    done_when=done_when,
                    target_words=target_words,
                    min_words=min_words,
                    max_words=max_words,
                    context=context,
                    scene=scene,
                    prior_text="\n\n".join(sections),
                    rag_snippets=rag_snippets,
                    timeout_seconds=max(base_timeout, 120),
                    max_tokens=scene_tokens,
                )
                meta["llm_attempts"] = idx
                if not scene_text.strip():
                    raise RuntimeError(f"scene {idx} returned empty text")
                sections.append(scene_text.strip())
                any_continued = any_continued or continued
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                meta["llm_attempts"] = idx
                break

        if sections and len(sections) == len(active_scenes):
            meta["llm_used"] = True
            meta["llm_continued"] = any_continued
            meta["fallback_used"] = False
            combined = _ensure_chapter_heading("\n\n".join(sections), chapter_no, chapter_title)
            completion = _validate_chapter_completion(combined, context, target_words=target_words)
            meta["completion"] = completion
            if _should_attempt_overlength_recovery(completion):
                recovery = _recover_chapter_overlength(
                    cfg,
                    chapter_no=chapter_no,
                    chapter_title=chapter_title,
                    content=combined,
                    context=context,
                    report=completion,
                    target_words=target_words,
                    timeout_seconds=max(base_timeout, 120),
                    max_tokens=scene_tokens,
                )
                if recovery:
                    combined, completion = recovery
                    meta["completion"] = completion
                    meta["recovery_used"] = True
            return combined, meta

        if last_error:
            _write_log(paths.logs / "rag", f"llm-generate-error-{chapter_no:04d}", last_error + "\n")

    fallback = _fallback_chapter_text(target_words, chapter_no, chapter_title, context, mode)
    meta["fallback_used"] = True
    meta["completion"] = _validate_chapter_completion(fallback, context, target_words=target_words)
    return fallback, meta

def _count_current_words(chapters_dir: Path) -> int:
    total = 0
    for fp in chapters_dir.glob("*.md"):
        total += len(fp.read_text(encoding="utf-8", errors="ignore"))
    return total


def _existing_chapter_numbers(chapters_dir: Path) -> list[int]:
    nums: list[int] = []
    for fp in chapters_dir.glob("第*章.md"):
        m = re.search(r"第(\d+)章\.md", fp.name)
        if m:
            nums.append(int(m.group(1)))
    return sorted(set(nums))


def _next_chapter_number(paths) -> int:
    nums = _existing_chapter_numbers(paths.chapters)
    planned: list[int] = []
    for fp in paths.outline.glob("volume-*-chapters.yml"):
        for item in _load_yaml(fp).get("chapters", []):
            try:
                planned.append(int(item.get("chapter")))
            except Exception:  # noqa: BLE001
                pass
    all_used = nums + planned
    return (max(all_used) + 1) if all_used else 1


def _chapter_plan_start_for_volume(paths, volume_no: int) -> int:
    current_file = paths.outline / f"volume-{volume_no:02d}-chapters.yml"
    current_data = _load_yaml(current_file)
    current_chapters = current_data.get("chapters", [])
    current_numbers: list[int] = []
    if isinstance(current_chapters, list):
        for item in current_chapters:
            if not isinstance(item, dict):
                continue
            try:
                no = int(item.get("chapter", -1))
            except Exception:
                continue
            if no > 0:
                current_numbers.append(no)
    if current_numbers:
        return min(current_numbers)

    previous_numbers: list[int] = []
    for fp in sorted(paths.outline.glob("volume-*-chapters.yml")):
        m = re.search(r"volume-(\d+)-chapters\.yml", fp.name)
        if not m or int(m.group(1)) >= volume_no:
            continue
        chapters = _load_yaml(fp).get("chapters", [])
        if not isinstance(chapters, list):
            continue
        for item in chapters:
            if not isinstance(item, dict):
                continue
            try:
                no = int(item.get("chapter", -1))
            except Exception:
                continue
            if no > 0:
                previous_numbers.append(no)
    return (max(previous_numbers) + 1) if previous_numbers else 1


def _chapter_plan_has_sufficient_coverage(
    chapters: list[dict[str, Any]],
    *,
    expected_story_ids: list[str],
    expected_min_count: int,
) -> bool:
    if len(chapters) < expected_min_count:
        return False
    chapter_story_ids = {
        str(item.get("story_unit_id") or "").strip()
        for item in chapters
        if isinstance(item, dict) and str(item.get("story_unit_id") or "").strip()
    }
    return all(story_id in chapter_story_ids for story_id in expected_story_ids if story_id)


def _handle_init(args: argparse.Namespace) -> int:
    parent = Path.cwd()
    try:
        paths = init_project(parent, args.name, force=args.force)
    except FileExistsError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Initialized project at: {paths.root}")
    print(f"Unified configuration file: {paths.config_file}")
    return 0


def _handle_config_check(args: argparse.Namespace) -> int:  # noqa: ARG001
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    ok, errors, warnings = validate_config(cfg)
    status = _config_status(ok, warnings)
    print("config check:")
    print(f"- file: {paths.config_file}")
    print(f"- status: {status}")
    print(f"- valid: {ok}")
    if errors:
        print("- errors:")
        for e in errors:
            print(f"  - {e}")
    if warnings:
        print("- warnings:")
        for w in warnings:
            print(f"  - {w}")
    if not str(cfg.get("embedding", {}).get("model", "")).strip():
        print("- recommendation: embedding disabled; first-run is okay, but retrieval quality will be lower")
    if not str(cfg.get("rerank", {}).get("model", "")).strip():
        print("- recommendation: rerank disabled; first-run is okay, but ranking quality will be lower")
    return 0 if ok else 1


def _handle_setting_build(args: argparse.Namespace) -> int:  # noqa: ARG001
    paths = detect_project_root()
    if _read_text(paths.setting / "world.md").strip() == "":
        (paths.setting / "world.md").write_text("# World\n\n- 时代背景:\n- 力量体系:\n- 主要势力:\n- 社会结构:\n- 关键规则:\n", encoding="utf-8")
    if _read_text(paths.setting / "plot_blueprint.md").strip() == "":
        (paths.setting / "plot_blueprint.md").write_text("# Plot Blueprint\n\n## 开局\n\n## 升级\n\n## 中盘\n\n## 终局\n", encoding="utf-8")
    chars = _load_yaml(paths.setting / "characters.yml")
    if not chars.get("characters"):
        chars["characters"] = [{"id": "hero", "name": "主角", "role": "protagonist", "goal": "待补充", "flaw": "待补充", "relations": []}]
        _dump_yaml(paths.setting / "characters.yml", chars)
    cheats = _load_yaml(paths.setting / "cheats.yml")
    if not cheats.get("cheats"):
        cheats["cheats"] = [{"id": "cheat-01", "owner": "hero", "name": "待补充", "source": "待补充", "rules": ["待补充"], "cost": "待补充"}]
        _dump_yaml(paths.setting / "cheats.yml", cheats)
    print("setting build completed")
    return 0


def _handle_setting_sync(args: argparse.Namespace) -> int:  # noqa: ARG001
    paths = detect_project_root()
    base_state = _load_state(paths.state_file)
    characters = _load_yaml(paths.setting / "characters.yml").get("characters", [])
    cheats = _load_yaml(paths.setting / "cheats.yml").get("cheats", [])
    state = _merge_state(
        base_state,
        {
            "characters": characters if isinstance(characters, list) else [],
            "cheats": cheats if isinstance(cheats, list) else [],
            "factions": base_state.get("factions", []),
            "timeline": base_state.get("timeline", []),
        },
    )
    _save_state(paths, state)

    cfg = load_config(paths.config_file)
    rag_meta = {"index_version": 1, "embedding_model": cfg.get("embedding", {}).get("model", ""), "embedding_dim": cfg.get("rag", {}).get("vector", {}).get("dim", 0), "rerank_model": cfg.get("rerank", {}).get("model", ""), "llm_model": cfg.get("llm", {}).get("model", ""), "last_rebuild_at": now_iso()}
    paths.rag_meta_file.write_text(json.dumps(rag_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    _sync_files_to_index(paths)
    print("setting sync completed")
    return 0


def _handle_plan_volumes(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    volumes = _parse_range(args.range)
    global_outline = _read_text(paths.outline / "global-outline.md").strip() or "TODO"
    blueprint = _read_text(paths.setting / "plot_blueprint.md").strip() or "TODO"
    world = _read_text(paths.setting / "world.md").strip() or "TODO"

    for volume_no in volumes:
        fp = paths.outline / f"volume-{volume_no:02d}.md"
        if fp.exists() and (not args.overwrite):
            old_text = _read_text(fp)
            if old_text.strip() != "" and (not _is_placeholder_markdown(old_text)):
                continue

        content = ""
        if has_llm_backend(cfg):
            try:
                system = "You are a webnovel volume planner. Return practical markdown outline."
                user = (
                    f"Generate volume outline for volume {volume_no:02d}. Required sections: "
                    "Start State, Main Conflict, Key Events, End State.\n\n"
                    f"World:\n{_truncate(world, 1000)}\n\n"
                    f"Plot Blueprint:\n{_truncate(blueprint, 1000)}\n\n"
                    f"Global Outline:\n{_truncate(global_outline, 800)}"
                )
                llm_cap = max(1000, int(cfg.get("llm", {}).get("max_tokens", 2200)))
                plan_max_tokens = min(llm_cap, 4200)
                content = generate_text(
                    cfg,
                    system_prompt=system,
                    user_prompt=user,
                    max_tokens=plan_max_tokens,
                ).strip()
                if _looks_truncated_text(content):
                    continue_user = (
                        "Your previous response seems truncated. Continue and complete missing parts "
                        "without repeating existing text. Keep the same markdown structure.\n\n"
                        f"Current content:\n{content}"
                    )
                    tail = generate_text(
                        cfg,
                        system_prompt=system,
                        user_prompt=continue_user,
                        max_tokens=plan_max_tokens,
                    ).strip()
                    if tail:
                        content = (content + "\n\n" + tail).strip()
            except Exception as exc:  # noqa: BLE001
                _write_log(paths.logs / "rag", "plan-volume-llm-error", f"vol={volume_no}: {exc}\n")

        if not content:
            content = (
                f"# Volume {volume_no:02d}\n\n"
                "## Start State\n- TODO\n\n"
                "## Main Conflict\n- TODO\n\n"
                "## Key Events\n- Event 1\n- Event 2\n\n"
                "## End State\n- TODO\n"
            )
        if not content.lstrip().startswith("#"):
            content = f"# Volume {volume_no:02d}\n\n" + content
        fp.write_text(content.rstrip() + "\n", encoding="utf-8")

    print(f"generated volume outlines: {len(volumes)}")
    return 0


def _parse_estimate_chapters(value: Any, default: int = 3) -> int:
    if isinstance(value, int):
        return max(1, value)
    if isinstance(value, float):
        return max(1, int(round(value)))

    text = str(value or "").strip()
    if not text:
        return default

    if text.isdigit():
        return max(1, int(text))

    match = re.match(r"^(\d+)\s*[-~?]\s*(\d+)$", text)
    if match:
        start = int(match.group(1))
        end = int(match.group(2))
        if end < start:
            start, end = end, start
        return max(1, int(round((start + end) / 2)))

    numbers = [int(x) for x in re.findall(r"\d+", text)]
    if numbers:
        return max(1, numbers[-1])
    return default

def _config_status(ok: bool, warnings: list[str]) -> str:
    if not ok:
        return "BLOCKING"
    if warnings:
        return "WARN"
    return "OK"


def _has_substantive_outline(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if _is_placeholder_markdown(stripped):
        return False
    non_heading_lines = [line.strip() for line in stripped.splitlines() if line.strip() and not line.strip().startswith("#")]
    return bool(non_heading_lines)


def _as_markdown_bullets(value: Any, *, fallback: str = "") -> str:
    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
        if items:
            return "\n".join(f"- {item}" for item in items)
    text = str(value or "").strip()
    if not text:
        text = fallback
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and all(line.startswith("-") for line in lines):
        return "\n".join(lines)
    return f"- {text}"


def _build_idea_setting_fallback(idea: str, genre: str, tone: str, target_volumes: int) -> dict[str, Any]:
    premise = idea.strip() or "\u4e00\u4e2a\u4eba\u88ab\u5377\u5165\u964c\u751f\u53c8\u5371\u9669\u7684\u5c40\u52bf\uff0c\u5fc5\u987b\u5728\u65b0\u89c4\u5219\u4e0b\u627e\u5230\u81ea\u5df1\u7684\u751f\u8def\u4e0e\u76ee\u6807\u3002"
    genre_text = genre or "\u672a\u6307\u5b9a\u9898\u6750"
    tone_text = tone or "\u517c\u987e\u51b2\u7a81\u3001\u6210\u957f\u4e0e\u60ac\u5ff5"
    protagonist_name = "\u4e3b\u89d2"
    world_md = (
        "# World\n\n"
        "## \u4e16\u754c\u6982\u51b5\n"
        f"- {premise}\n\n"
        "## \u9898\u6750\u4e0e\u57fa\u8c03\n"
        f"- \u7c7b\u578b\u57fa\u8c03: {genre_text}\n"
        f"- \u53d9\u4e8b\u98ce\u683c: {tone_text}\n"
        f"- \u9884\u4f30\u5377\u6570: {max(1, target_volumes)}\n\n"
        "## \u4e16\u754c\u89c4\u5219\n"
        "- \u8fd9\u4e2a\u6545\u4e8b\u7684\u4e16\u754c\u56f4\u7ed5\u6743\u529b\u3001\u8d44\u6e90\u3001\u89c4\u5219\u548c\u4ee3\u4ef7\u8fd0\u8f6c\uff0c\u4eba\u7269\u7684\u9009\u62e9\u4f1a\u88ab\u73af\u5883\u6301\u7eed\u6324\u538b\u3002\n"
        "- \u4e3b\u89d2\u60f3\u8981\u63a8\u8fdb\u76ee\u6807\uff0c\u5148\u8981\u770b\u6e05\u8fd9\u4e2a\u4e16\u754c\u91cc\u8c01\u638c\u63e1\u89e3\u91ca\u6743\uff0c\u8c01\u63a7\u5236\u5173\u952e\u8d44\u6e90\uff0c\u8c01\u53c8\u4f1a\u88ab\u5c40\u52bf\u6539\u53d8\u3002\n\n"
        "## \u65f6\u4ee3\u4e0e\u5730\u57df\n"
        "- \u6545\u4e8b\u4ece\u4e00\u4e2a\u80fd\u76f4\u63a5\u4f53\u73b0\u51b2\u7a81\u7684\u6838\u5fc3\u573a\u666f\u5f00\u59cb\uff0c\u518d\u9010\u6b65\u6269\u5c55\u5230\u66f4\u5927\u7684\u683c\u5c40\u4e0e\u80cc\u666f\u3002\n"
        "- \u524d\u671f\u7684\u5730\u57df\u4e0e\u4eba\u7fa4\u8981\u80fd\u660e\u786e\u5448\u73b0\u4e3b\u89d2\u6240\u5904\u7684\u538b\u529b\u3001\u673a\u4f1a\u4e0e\u884c\u52a8\u7a7a\u95f4\u3002\n\n"
        "## \u4e3b\u89d2\u5207\u5165\u70b9\n"
        f"- {protagonist_name}\u4e0e\u201c{premise}\u201d\u76f4\u63a5\u76f8\u5173\uff0c\u4e0d\u8bba\u662f\u88ab\u5377\u5165\uff0c\u4e3b\u52a8\u8ffd\u6c42\uff0c\u8fd8\u662f\u88ab\u73af\u5883\u903c\u5230\u53ea\u80fd\u524d\u8fdb\uff0c\u90fd\u5fc5\u987b\u5c3d\u5feb\u627e\u5230\u7b2c\u4e00\u4e2a\u7ad9\u7a33\u811a\u8ddf\u7684\u652f\u70b9\u3002\n"
        "- \u4ed6\u7684\u6838\u5fc3\u96be\u9898\u4e0d\u662f\u7b80\u5355\u5730\u5f97\u5230\u529b\u91cf\uff0c\u800c\u662f\u5982\u4f55\u7528\u6709\u9650\u6761\u4ef6\u64ac\u52a8\u5c40\u9762\u3002\n\n"
        "## \u53d9\u4e8b\u4e3b\u9898\n"
        "- \u6545\u4e8b\u7684\u6838\u5fc3\u5728\u4e8e\uff1a\u5f53\u4e2a\u4f53\u76ee\u6807\u3001\u73af\u5883\u9650\u5236\u4e0e\u5916\u90e8\u79e9\u5e8f\u53d1\u751f\u51b2\u7a81\u65f6\uff0c\u4e3b\u89d2\u5982\u4f55\u4f5c\u51fa\u9009\u62e9\u5e76\u627f\u62c5\u4ee3\u4ef7\u3002\n"
        "## \u6838\u5fc3\u77db\u76fe\n"
        "- \u4e3b\u89d2\u60f3\u8981\u7684\u4e1c\u897f\uff0c\u4e0e\u73b0\u6709\u89c4\u5219\u5141\u8bb8\u4ed6\u5f97\u5230\u7684\u4e1c\u897f\u4e4b\u95f4\u5b58\u5728\u76f4\u63a5\u51b2\u7a81\u3002\n"
        "- \u77ed\u671f\u6c42\u751f\u3001\u4e2d\u671f\u53d1\u5c55\u548c\u957f\u671f\u76ee\u6807\u4e0d\u4f1a\u81ea\u7136\u4e00\u81f4\uff0c\u8fd9\u4e9b\u5f20\u529b\u4f1a\u6301\u7eed\u63a8\u52a8\u5267\u60c5\u3002\n"
        "## \u5173\u952e\u8d44\u6e90\n"
        "- \u4fe1\u606f\u3001\u65f6\u95f4\u3001\u4eba\u8109\u3001\u7269\u8d44\u3001\u8eab\u4efd\u6216\u7279\u6b8a\u80fd\u529b\uff0c\u90fd\u53ef\u80fd\u6210\u4e3a\u6539\u53d8\u5c40\u52bf\u7684\u7b79\u7801\u3002\n"
    )
    plot_blueprint = (
        "# Plot Blueprint\n\n"
        "## \u603b\u547d\u9898\n"
        f"- \u56f4\u7ed5\u201c{premise}\u201d\u5c55\u5f00\u6545\u4e8b\uff0c\u91cd\u70b9\u4e0d\u53ea\u662f\u4e3b\u89d2\u60f3\u505a\u4ec0\u4e48\uff0c\u4e5f\u662f\u4ed6\u4e3a\u4ec0\u4e48\u505a\u4e0d\u5230\uff0c\u4ee5\u53ca\u4ed6\u8981\u4e3a\u7a81\u7834\u73b0\u72b6\u4ed8\u51fa\u4ec0\u4e48\u4ee3\u4ef7\u3002\n\n"
        "## \u56db\u5e55\u7ed3\u6784\n"
        "### \u7b2c\u4e00\u5e55\uff1a\u7acb\u4f4f\u5904\u5883\n"
        "- \u6838\u5fc3\u4efb\u52a1\uff1a\u4ea4\u4ee3\u4e3b\u89d2\u7684\u5f53\u524d\u5904\u5883\u3001\u76ee\u6807\u4e0e\u7b2c\u4e00\u91cd\u963b\u529b\u3002\n"
        "- \u9636\u6bb5\u6210\u679c\uff1a\u4e3b\u89d2\u5f00\u59cb\u770b\u6e05\u5c40\u52bf\uff0c\u5e76\u62ff\u5230\u7b2c\u4e00\u4e2a\u53ef\u4ee5\u884c\u52a8\u7684\u5207\u5165\u70b9\u3002\n\n"
        "### \u7b2c\u4e8c\u5e55\uff1a\u6269\u5927\u51b2\u7a81\n"
        "- \u6838\u5fc3\u4efb\u52a1\uff1a\u8ba9\u4e3b\u89d2\u7684\u884c\u52a8\u5f15\u53d1\u66f4\u5927\u7684\u53cd\u4f5c\u7528\uff0c\u8feb\u4f7f\u4ed6\u8c03\u6574\u65b9\u6cd5\u6216\u7acb\u573a\u3002\n"
        "- \u9636\u6bb5\u6210\u679c\uff1a\u4e3b\u89d2\u62ff\u5230\u65b0\u7b79\u7801\uff0c\u4f46\u4e5f\u66b4\u9732\u5728\u66f4\u5927\u98ce\u9669\u4e4b\u4e0b\u3002\n\n"
        "### \u7b2c\u4e09\u5e55\uff1a\u8fdb\u5165\u9009\u62e9\n"
        "- \u6838\u5fc3\u4efb\u52a1\uff1a\u8ba9\u5916\u90e8\u538b\u529b\u3001\u5185\u90e8\u77db\u76fe\u548c\u4eba\u7269\u5173\u7cfb\u540c\u65f6\u5347\u7ea7\u3002\n"
        "- \u9636\u6bb5\u6210\u679c\uff1a\u4e3b\u89d2\u5fc5\u987b\u4f5c\u51fa\u4e00\u4e2a\u4f1a\u6539\u53d8\u540e\u7eed\u8def\u7ebf\u7684\u5173\u952e\u9009\u62e9\u3002\n\n"
        "### \u7b2c\u56db\u5e55\uff1a\u9636\u6bb5\u6027\u6536\u675f\n"
        "- \u6838\u5fc3\u4efb\u52a1\uff1a\u5b8c\u6210\u7b2c\u4e00\u8f6e\u6838\u5fc3\u51b2\u7a81\u7684\u96c6\u4e2d\u7206\u53d1\u3002\n"
        "- \u9636\u6bb5\u6210\u679c\uff1a\u4e3b\u89d2\u5f97\u5230\u4e00\u6b21\u660e\u786e\u53d8\u5316\uff0c\u540c\u65f6\u6253\u5f00\u66f4\u5927\u7684\u540e\u7eed\u683c\u5c40\u3002\n\n"
        "## \u4e3b\u7ebf\u51b2\u7a81\n"
        "- \u4e3b\u89d2\u7684\u76ee\u6807\u3001\u73b0\u6709\u79e9\u5e8f\u548c\u5916\u90e8\u5bf9\u624b\u4e4b\u95f4\u5c06\u5f62\u6210\u957f\u671f\u62c9\u626f\uff0c\u6bcf\u4e00\u9636\u6bb5\u524d\u8fdb\u90fd\u4f1a\u5f15\u51fa\u65b0\u95ee\u9898\u3002\n\n"
        "## \u7ae0\u8282\u6267\u884c\u539f\u5219\n"
        "- \u6bcf\u7ae0\u5fc5\u987b\u6709\u5177\u4f53\u51b2\u7a81\u3001\u5177\u4f53\u52a8\u4f5c\u3001\u5177\u4f53\u7ed3\u679c\u3002\n"
        "- \u6bcf\u7ae0\u90fd\u8981\u8ba9\u89d2\u8272\u5173\u7cfb\u3001\u8d44\u6e90\u7b79\u7801\u6216\u5c40\u52bf\u8ba4\u77e5\u81f3\u5c11\u6709\u4e00\u9879\u53d1\u751f\u53d8\u5316\u3002\n"
        "- \u7ae0\u672b\u5fc5\u987b\u7559\u94a9\u5b50\uff0c\u63a8\u52a8\u7ee7\u7eed\u9605\u8bfb\u3002\n\n"
        "## Volume 01 Opening Conflict\n"
        "- \u4e3b\u89d2\u8ddd\u79bb\u81ea\u5df1\u7684\u6838\u5fc3\u76ee\u6807\u8fd8\u5f88\u9065\u8fdc\uff0c\u4f46\u4e00\u573a\u7acb\u523b\u5f71\u54cd\u751f\u5b58\u6216\u5229\u76ca\u7684\u4e8b\u4ef6\u8feb\u4f7f\u4ed6\u5fc5\u987b\u884c\u52a8\u3002\n\n"
        "## Volume 01 Midpoint Shift\n"
        "- \u4e3b\u89d2\u53d1\u73b0\u539f\u6765\u7684\u505a\u6cd5\u4e0d\u8db3\u4ee5\u5e94\u5bf9\u5c40\u52bf\uff0c\u5fc5\u987b\u66f4\u65b0\u7b56\u7565\u3001\u7ec4\u5408\u8d44\u6e90\u6216\u91cd\u65b0\u5b9a\u4e49\u76ee\u6807\u3002\n\n"
        "## Volume 01 Final Hook\n"
        "- \u5377\u4e00\u7ed3\u675f\u65f6\uff0c\u4e3b\u89d2\u867d\u7136\u5b8c\u6210\u4e86\u7b2c\u4e00\u9636\u6bb5\u7684\u76ee\u6807\uff0c\u4f46\u4e5f\u56e0\u6b64\u88ab\u66f4\u9ad8\u7ea7\u522b\u7684\u77db\u76fe\u6216\u5bf9\u624b\u76ef\u4e0a\u3002\n"
    )
    characters = {
        "characters": [
            {
                "id": "hero",
                "name": protagonist_name,
                "role": "protagonist",
                "faction": "\u5c1a\u672a\u7ad9\u7a33\u9635\u8425",
                "goal": "\u5148\u89e3\u51b3\u773c\u524d\u5371\u673a\uff0c\u518d\u628a\u4e3b\u7ebf\u76ee\u6807\u63a8\u8fdb\u5230\u53ef\u6267\u884c\u7684\u7b2c\u4e00\u9636\u6bb5\u3002",
                "flaw": "\u80fd\u529b\u3001\u8d44\u6e90\u6216\u7ecf\u9a8c\u5b58\u5728\u77ed\u677f\uff0c\u4e00\u65e6\u5224\u65ad\u5931\u8bef\u5c31\u4f1a\u4ed8\u51fa\u9ad8\u4ef7\u3002",
                "worldview": "\u4e0d\u613f\u88ab\u73b0\u6210\u89c4\u5219\u6446\u5e03\uff0c\u66f4\u503e\u5411\u4e3b\u52a8\u627e\u5230\u81ea\u5df1\u7684\u89e3\u6cd5\u3002",
                "background": f"\u4ed6\u7684\u8fc7\u5f80\u7ecf\u5386\u4e0e\u201c{premise}\u201d\u76f4\u63a5\u76f8\u8fde\uff0c\u4f7f\u4ed6\u6ce8\u5b9a\u65e0\u6cd5\u7f6e\u8eab\u4e8b\u5916\u3002",
                "current_status": "\u624b\u91cc\u53ea\u6709\u5f88\u6709\u9650\u7684\u7b79\u7801\uff0c\u4f46\u4e5f\u56e0\u6b64\u8fd8\u6709\u9009\u62e9\u548c\u53d8\u5316\u7684\u7a7a\u95f4\u3002",
                "skills": ["\u89c2\u5bdf\u5c40\u52bf", "\u4e34\u573a\u5e94\u5bf9", "\u6544\u53d6\u4fe1\u606f"],
                "resources": ["\u6709\u9650\u4eba\u8109", "\u521d\u59cb\u7ebf\u7d22", "\u8fd8\u6ca1\u88ab\u8bc6\u7834\u7684\u4e3b\u52a8\u6027"],
                "relations": [
                    {"target": "ally-01", "type": "\u6f5c\u5728\u76df\u53cb", "note": "\u5148\u5728\u5171\u540c\u5229\u5bb3\u91cc\u8bd5\u63a2\u5408\u4f5c"},
                    {"target": "rival-01", "type": "\u5bf9\u7acb", "note": "\u5bf9\u65b9\u4f1a\u963b\u788d\u4ed6\u83b7\u5f97\u4e3b\u52a8\u6743"},
                ],
            },
            {
                "id": "ally-01",
                "name": "\u540c\u8def\u4eba\u7532",
                "role": "supporting",
                "faction": "\u4e0e\u4e3b\u89d2\u5229\u76ca\u76f8\u8fde\u7684\u4e00\u65b9",
                "goal": "\u89e3\u51b3\u81ea\u5df1\u773c\u524d\u7684\u5371\u673a\uff0c\u540c\u65f6\u4ece\u4e3b\u89d2\u7684\u884c\u52a8\u4e2d\u770b\u5230\u5408\u4f5c\u53ef\u80fd\u3002",
                "flaw": "\u5bf9\u5192\u9669\u548c\u53d8\u5316\u5929\u7136\u8b66\u60d5\uff0c\u5bb9\u6613\u56e0\u4e3a\u4e0d\u5b89\u800c\u9000\u7f29\u3002",
                "worldview": "\u5148\u89e3\u51b3\u73b0\u5b9e\u95ee\u9898\uff0c\u518d\u8003\u8651\u66f4\u5927\u7684\u7acb\u573a\u3002",
                "background": "\u957f\u671f\u6d3b\u5728\u51b2\u7a81\u73af\u5883\u91cc\uff0c\u5bf9\u8fd9\u4e2a\u4e16\u754c\u7684\u6f5c\u89c4\u5219\u6709\u76f4\u89c2\u4f53\u9a8c\u3002",
                "current_status": "\u613f\u610f\u89c2\u671b\u4e3b\u89d2\uff0c\u4f46\u8fd8\u6ca1\u6709\u5f7b\u5e95\u538b\u4e0a\u81ea\u5df1\u7684\u7b79\u7801\u3002",
                "skills": ["\u89c2\u5bdf", "\u6c9f\u901a", "\u843d\u5730\u6267\u884c"],
                "resources": ["\u73b0\u573a\u7ecf\u9a8c", "\u5c40\u90e8\u4eba\u8109", "\u76f4\u63a5\u53cd\u9988"],
                "relations": [{"target": "hero", "type": "\u89c2\u671b", "note": "\u60f3\u770b\u6e05\u4ed6\u662f\u5426\u771f\u7684\u503c\u5f97\u5408\u4f5c"}],
            },
            {
                "id": "rival-01",
                "name": "\u5bf9\u7acb\u8005\u7532",
                "role": "antagonist",
                "faction": "\u73b0\u6709\u79e9\u5e8f\u7684\u7ef4\u62a4\u8005",
                "goal": "\u963b\u6b62\u4e3b\u89d2\u6253\u7834\u5df2\u7ecf\u5bf9\u81ea\u5df1\u6709\u5229\u7684\u683c\u5c40\u3002",
                "flaw": "\u4e60\u60ef\u4f4e\u4f30\u53d8\u91cf\uff0c\u5bb9\u6613\u5bf9\u4e3b\u89d2\u7684\u97e7\u6027\u6216\u53d8\u5316\u901f\u5ea6\u5224\u65ad\u5931\u8bef\u3002",
                "worldview": "\u89c9\u5f97\u73b0\u6709\u79e9\u5e8f\u4e4b\u6240\u4ee5\u5b58\u5728\uff0c\u5c31\u662f\u56e0\u4e3a\u5b83\u5e94\u8be5\u88ab\u7ef4\u6301\u3002",
                "background": "\u5df2\u7ecf\u5728\u73b0\u6709\u4f53\u7cfb\u91cc\u83b7\u5f97\u5730\u4f4d\u3001\u5229\u76ca\u6216\u89e3\u91ca\u6743\u3002",
                "current_status": "\u6709\u8d44\u6e90\u3001\u6709\u89c4\u5219\u3001\u4e5f\u6709\u66f4\u591a\u624b\u6bb5\u53ef\u4ee5\u538b\u5236\u53d8\u5316\u3002",
                "skills": ["\u65bd\u538b", "\u64cd\u76d8", "\u501f\u89c4\u5219\u53d1\u8d77\u653b\u52bf"],
                "resources": ["\u5236\u5ea6\u652f\u6301", "\u73b0\u6709\u7f51\u7edc", "\u66f4\u591a\u884c\u52a8\u7a7a\u95f4"],
                "relations": [{"target": "hero", "type": "\u6253\u538b", "note": "\u4f1a\u628a\u4e3b\u89d2\u89c6\u4e3a\u6f5c\u5728\u5a01\u80c1"}],
            },
            {
                "id": "swing-01",
                "name": "\u53d8\u91cf\u8005\u7532",
                "role": "supporting",
                "faction": "\u4e2d\u95f4\u7acb\u573a\u6216\u7b2c\u4e09\u65b9",
                "goal": "\u5728\u51b2\u7a81\u5347\u7ea7\u65f6\u4e3a\u81ea\u5df1\u4fdd\u7559\u9000\u8def\uff0c\u540c\u65f6\u4ece\u5c40\u52bf\u91cc\u83b7\u5229\u3002",
                "flaw": "\u7f3a\u5c11\u7a33\u5b9a\u7acb\u573a\uff0c\u5173\u952e\u65f6\u523b\u5bb9\u6613\u5012\u5411\u66f4\u5b89\u5168\u7684\u4e00\u8fb9\u3002",
                "worldview": "\u7acb\u573a\u53ef\u4ee5\u53d8\uff0c\u4f46\u98ce\u9669\u4e0d\u80fd\u7ba1\u5931\u63a7\u3002",
                "background": "\u4e60\u60ef\u5728\u591a\u65b9\u529b\u91cf\u4e4b\u95f4\u5468\u65cb\uff0c\u77e5\u9053\u8c01\u5728\u5f71\u54cd\u5c40\u52bf\u3002",
                "current_status": "\u624b\u91cc\u63e1\u6709\u4e00\u4e9b\u5173\u952e\u4fe1\u606f\u6216\u6e20\u9053\uff0c\u662f\u53ef\u4ee5\u88ab\u4e89\u53d6\u7684\u53d8\u91cf\u3002",
                "skills": ["\u8bd5\u63a2\u98ce\u5411", "\u4f20\u9012\u6d88\u606f", "\u8c03\u6574\u7acb\u573a"],
                "resources": ["\u6d88\u606f\u6e20\u9053", "\u4e2d\u95f4\u5173\u7cfb", "\u53ef\u5468\u65cb\u7a7a\u95f4"],
                "relations": [
                    {"target": "hero", "type": "\u53ef\u4e89\u53d6", "note": "\u662f\u5426\u8f6c\u5411\u4e3b\u89d2\uff0c\u53d6\u51b3\u4e8e\u5229\u5bb3\u4e0e\u4fe1\u5fc3"},
                    {"target": "rival-01", "type": "\u6709\u5f80\u6765", "note": "\u8f7b\u6613\u4e0d\u4f1a\u5f7b\u5e95\u6495\u7834\u8138"},
                ],
            },
        ]
    }
    cheats = {
        "cheats": [
            {
                "id": "method-01",
                "name": "\u6838\u5fc3\u4f18\u52bf",
                "source": "\u4e3b\u89d2\u8fc7\u5f80\u7ecf\u5386\u3001\u7279\u6b8a\u8ba4\u77e5\u6216\u5076\u7136\u83b7\u5f97\u7684\u7ebf\u7d22",
                "type": "edge",
                "rules": [
                    "\u8fd9\u4e2a\u4f18\u52bf\u4e0d\u80fd\u4e00\u6b21\u6027\u89e3\u51b3\u6240\u6709\u95ee\u9898",
                    "\u6bcf\u6b21\u4f7f\u7528\u90fd\u8981\u4ed8\u51fa\u4ee3\u4ef7\u6216\u66b4\u9732\u65b0\u98ce\u9669",
                    "\u5b83\u6700\u6709\u4ef7\u503c\u7684\u5730\u65b9\u5728\u4e8e\u5e2e\u52a9\u4e3b\u89d2\u6253\u5f00\u7b2c\u4e00\u9053\u7f3a\u53e3",
                ],
                "cost": "\u7528\u5f97\u8d8a\u591a\uff0c\u5c31\u8d8a\u5bb9\u6613\u8ba9\u4e3b\u89d2\u7684\u5f31\u70b9\u3001\u610f\u56fe\u6216\u8eab\u4efd\u88ab\u770b\u7a7f",
                "current_use": "\u524d\u671f\u7528\u4e8e\u5e2e\u4e3b\u89d2\u7406\u89e3\u89c4\u5219\uff0c\u7b5b\u9009\u673a\u4f1a\uff0c\u5e76\u83b7\u5f97\u7b2c\u4e00\u4e2a\u53ef\u9a8c\u8bc1\u7684\u7a81\u7834\u53e3",
            }
        ]
    }
    return {
        "world_md": world_md,
        "plot_blueprint_md": plot_blueprint,
        "characters": characters,
        "cheats": cheats,
    }


def _build_idea_outline_fallback(idea: str, genre: str, tone: str, target_volumes: int) -> dict[str, Any]:
    genre_text = genre or "\u7f51\u6587\u6210\u957f"
    tone_text = tone or "\u5f3a\u5267\u60c5\u3001\u5f3a\u94a9\u5b50"
    premise = idea.strip() or "\u4e00\u4e2a\u666e\u901a\u4eba\u610f\u5916\u5377\u5165\u8d85\u5e38\u4e16\u754c\uff0c\u5e76\u88ab\u8feb\u9760\u667a\u6167\u4e0e\u4ee3\u4ef7\u6210\u957f\u3002"
    global_outline = (
        "# Global Outline\n\n"
        "## \u6838\u5fc3\u60f3\u6cd5\n"
        f"- {premise}\n\n"
        "## \u4e3b\u89d2\u6210\u957f\u5f27\u7ebf\n"
        "- \u4ece\u88ab\u52a8\u5e94\u4ed8\u95ee\u9898\uff0c\u9010\u6b65\u6210\u957f\u4e3a\u80fd\u4e3b\u52a8\u6293\u4f4f\u673a\u4f1a\u3001\u627f\u62c5\u4ee3\u4ef7\u5e76\u6539\u53d8\u5c40\u9762\u7684\u884c\u52a8\u8005\u3002\n\n"
        "## \u4e16\u754c\u94a9\u5b50\n"
        f"- \u7c7b\u578b\u57fa\u8c03: {genre_text}\n"
        f"- \u53d9\u4e8b\u98ce\u683c: {tone_text}\n"
        f"- \u9884\u4f30\u5377\u6570: {max(1, target_volumes)}\n"
    )
    volume_outline = (
        "# Volume 01\n\n"
        "## \u672c\u5377\u5b9a\u4f4d\n"
        f"- \u56f4\u7ed5\u60f3\u6cd5\u201c{premise}\u201d\u5c55\u5f00\u7b2c\u4e00\u9636\u6bb5\u8d77\u76d8\uff0c\u5efa\u7acb\u4e3b\u89d2\u6240\u5904\u5904\u5883\u3001\u4e16\u754c\u89c4\u5219\u548c\u7b2c\u4e00\u8f6e\u5fc5\u987b\u6b63\u9762\u89e3\u51b3\u7684\u9ebb\u70e6\u3002\n\n"
        "## \u672c\u5377\u4e3b\u7ebf\u76ee\u6807\n"
        "- \u4e3b\u89d2\u7ad9\u7a33\u811a\u8ddf\uff0c\u62ff\u5230\u7b2c\u4e00\u4efd\u771f\u6b63\u80fd\u6539\u53d8\u5c40\u9762\u7684\u7b79\u7801\uff0c\u5e76\u8bc1\u660e\u81ea\u5df1\u6709\u8d44\u683c\u7ee7\u7eed\u63a8\u8fdb\u4e3b\u7ebf\u3002\n\n"
        "## \u6838\u5fc3\u51b2\u7a81\n"
        f"- \u5916\u90e8\u51b2\u7a81: \u56f4\u7ed5\u201c{premise}\u201d\u5f62\u6210\u7684\u76f4\u63a5\u538b\u529b\u3001\u7ade\u4e89\u6216\u8ffd\u6740\uff0c\u4e0d\u4f1a\u7ed9\u4e3b\u89d2\u4ece\u5bb9\u8bd5\u9519\u7684\u7a7a\u95f4\u3002\n"
        "- \u5185\u90e8\u51b2\u7a81: \u4e3b\u89d2\u624b\u91cc\u7684\u80fd\u529b\u3001\u4fe1\u606f\u6216\u8d44\u6e90\u660e\u663e\u4e0d\u591f\uff0c\u5374\u53c8\u5fc5\u987b\u5c3d\u5feb\u884c\u52a8\u5e76\u627f\u62c5\u4ee3\u4ef7\u3002\n\n"
        "## \u5173\u952e\u9636\u6bb5\n"
        "- \u5f00\u5c40\u5148\u628a\u4e3b\u89d2\u63a8\u5165\u65e0\u6cd5\u56de\u907f\u7684\u4e8b\u4ef6\u91cc\n"
        "- \u4e2d\u6bb5\u8ba9\u7b2c\u4e00\u6b21\u5c1d\u8bd5\u5e26\u6765\u5c40\u52bf\u5347\u7ea7\u548c\u5173\u7cfb\u53d8\u5316\n"
        "- \u5377\u672b\u62ff\u5230\u9636\u6bb5\u6027\u7ed3\u679c\uff0c\u540c\u65f6\u5f15\u51fa\u66f4\u5927\u7684\u540e\u7eed\u95ee\u9898\n\n"
        "## \u5377\u672b\u72b6\u6001\n"
        "- \u4e3b\u89d2\u867d\u7136\u89e3\u51b3\u4e86\u773c\u524d\u4e00\u5173\uff0c\u4f46\u4e5f\u56e0\u6b64\u66b4\u9732\u5728\u66f4\u5f3a\u7684\u538b\u529b\u3001\u7ade\u4e89\u6216\u654c\u610f\u9762\u524d\u3002\n"
    )
    payload: dict[str, Any] = {"global_outline": global_outline, "volume_01": volume_outline}
    payload.update(_build_idea_setting_fallback(idea, genre, tone, target_volumes))
    return payload


def _extract_markdown_bullets(text: str, heading: str) -> list[str]:
    if not text.strip():
        return []
    lines = text.splitlines()
    collecting = False
    bullets: list[str] = []
    for raw in lines:
        line = raw.strip()
        if line.startswith("## "):
            collecting = line == heading.strip()
            continue
        if not collecting:
            continue
        if line.startswith("#"):
            break
        if line.startswith("- "):
            bullets.append(line[2:].strip())
    return [item for item in bullets if item]


def _first_nonempty(*values: str) -> str:
    for value in values:
        if str(value).strip():
            return str(value).strip()
    return ""


def _as_sentence_text(value: Any, *, fallback: str = "") -> str:
    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
        text = "\uFF1B".join(items)
    else:
        text = str(value or "").strip()
    return text or fallback


def _as_text_list(value: Any, *, fallback: list[str] | None = None) -> list[str]:
    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
        return items or list(fallback or [])
    text = str(value or "").strip()
    if not text:
        return list(fallback or [])
    parts = [segment.strip(" -\t") for segment in re.split(r"[\n;?]", text) if segment.strip()]
    return parts or list(fallback or [])


def _normalize_character_card(raw: Any, index: int) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    card_id = str(data.get("id") or f"support-{index+1:02d}").strip() or f"support-{index+1:02d}"
    fallback_names = ["角色甲", "角色乙", "角色丙", "角色丁", "角色戊"]
    fallback_name = fallback_names[index] if index < len(fallback_names) else f"支线角色{index+1:02d}"
    name = _as_sentence_text(data.get("name"), fallback=fallback_name)
    role = _as_sentence_text(data.get("role"), fallback="supporting")
    faction = _as_sentence_text(data.get("faction"), fallback="当前冲突核心环境")
    goal = _as_sentence_text(data.get("goal"), fallback="先保住眼前的生路，再寻找能改变处境的机会。")
    flaw = _as_sentence_text(data.get("flaw"), fallback="经验不足，遇到高压局面时容易先求稳。")
    worldview = _as_sentence_text(data.get("worldview"), fallback="先看清楚谁在压人、谁能结盟，再决定下一步。")
    background = _as_sentence_text(data.get("background"), fallback="长期在高压环境里求生，对当前世界的潜规则有直接体感。")
    current_status = _as_sentence_text(data.get("current_status"), fallback="暂时没有硬后台，但已经被卷进局势中心。")
    skills = _as_text_list(data.get("skills"), fallback=["观察局势", "临场应对"])
    resources = _as_text_list(data.get("resources"), fallback=["零散消息", "一点人情"])
    relations = data.get("relations") if isinstance(data.get("relations"), list) else []
    return {
        "id": card_id,
        "name": name,
        "role": role,
        "faction": faction,
        "goal": goal,
        "flaw": flaw,
        "worldview": worldview,
        "background": background,
        "current_status": current_status,
        "strength": skills[0] if skills else "能看清局势的变化",
        "skills": skills,
        "resources": resources,
        "relations": relations,
    }


def _fill_missing_supporting_characters(extra_cards: list[dict[str, Any]], fallback_cards: list[dict[str, Any]], *, minimum: int = 3) -> list[dict[str, Any]]:
    if len(extra_cards) >= minimum:
        return extra_cards

    existing_ids = {str(card.get("id") or "").strip() for card in extra_cards}
    filled = list(extra_cards)
    for fallback_card in fallback_cards:
        fallback_id = str(fallback_card.get("id") or "").strip()
        if fallback_id and fallback_id in existing_ids:
            continue
        filled.append(fallback_card)
        if fallback_id:
            existing_ids.add(fallback_id)
        if len(filled) >= minimum:
            break
    return filled


def _log_character_generation_error(paths, prefix: str, *, error: Exception | str, raw_response: str = "", stage: str = "") -> None:
    log_lines: list[str] = []
    if stage:
        log_lines.append(f"stage: {stage}")
    log_lines.append(f"error: {error}")
    if raw_response:
        log_lines.extend(["", "raw_response:", raw_response])
    _write_log(paths.logs / "write", prefix, "\n".join(log_lines) + "\n")


def _generate_characters_split(
    paths,
    cfg: dict[str, Any],
    *,
    idea: str,
    genre: str,
    tone: str,
    global_outline_text: str,
    world_text: str,
    volume_text: str,
    fallback_characters: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    llm_cfg = cfg.get("llm", {})
    llm_cap = max(1200, int(llm_cfg.get("max_tokens", 3200)))
    timeout_seconds = max(120, int(llm_cfg.get("timeout_seconds", 180)))
    fallback_cards = list(fallback_characters.get("characters", [])) if isinstance(fallback_characters, dict) else []
    fallback_hero = dict(fallback_cards[0]) if fallback_cards else {}
    fallback_support = [dict(item) for item in fallback_cards[1:]]
    llm_count = 0
    seed_support_items: list[dict[str, Any]] = []

    hero_card = dict(fallback_hero)
    hero_raw = ""
    try:
        hero_raw = _generate_text_block(
            cfg,
            system_prompt=(
                "You design protagonists for Chinese web novels. "
                "Return YAML only, no code fences. "
                "All names and fields must be written in Chinese. "
                "The protagonist must be specific to this exact idea and cannot use generic placeholders."
            ),
            user_prompt=(
                f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\n\n"
                f"Reference global outline:\n{_truncate(global_outline_text, 1200)}\n\n"
                f"Reference world:\n{_truncate(world_text, 1800)}\n\n"
                f"Reference volume 01:\n{_truncate(volume_text, 1600)}\n\n"
                "Write the file characters.yml as YAML only.\n"
                "Write one protagonist card as YAML only.\n"
                "Required top-level key: character\n"
                "Rules:\n"
                "1) The protagonist must use id: hero and role: protagonist.\n"
                "2) The name must be a real Chinese name, never generic placeholders like 主角.\n"
                "3) Include all fields: id, name, role, faction, goal, flaw, worldview, background, current_status, skills, resources, relations.\n"
                "4) The background, goal, and flaw must directly connect to this exact idea and world.\n"
                "5) skills, resources, and relations must be YAML lists.\n"
            ),
            max_tokens=min(llm_cap, 1100),
            timeout_seconds=timeout_seconds,
            output_format="yaml",
        )
        hero_data = _safe_yaml_obj(hero_raw)
        hero_item = hero_data.get("character") if isinstance(hero_data, dict) else None
        if not isinstance(hero_item, dict) and isinstance(hero_data, dict) and isinstance(hero_data.get("characters"), list):
            hero_candidates = [item for item in hero_data.get("characters", []) if isinstance(item, dict)]
            hero_item = next(
                (item for item in hero_candidates if str(item.get("id")) == "hero" or str(item.get("role")) == "protagonist"),
                hero_candidates[0] if hero_candidates else None,
            )
            seed_support_items = [item for item in hero_candidates if item is not hero_item]
        if not isinstance(hero_item, dict):
            raise RuntimeError("split character generation did not return a protagonist mapping")
        hero_card = {
            "id": "hero",
            "name": _as_sentence_text(hero_item.get("name"), fallback=str(fallback_hero.get("name") or "主角")),
            "role": "protagonist",
            "faction": _as_sentence_text(hero_item.get("faction"), fallback=str(fallback_hero.get("faction") or "未定势力")),
            "goal": _as_sentence_text(hero_item.get("goal"), fallback=str(fallback_hero.get("goal") or "")),
            "flaw": _as_sentence_text(hero_item.get("flaw"), fallback=str(fallback_hero.get("flaw") or "")),
            "worldview": _as_sentence_text(hero_item.get("worldview"), fallback=str(fallback_hero.get("worldview") or "")),
            "background": _as_sentence_text(hero_item.get("background"), fallback=str(fallback_hero.get("background") or "")),
            "current_status": _as_sentence_text(hero_item.get("current_status"), fallback=str(fallback_hero.get("current_status") or "")),
            "strength": _as_sentence_text(hero_item.get("strength"), fallback=str(fallback_hero.get("strength") or _as_sentence_text(hero_item.get("skills"), fallback=""))),
            "skills": _as_text_list(hero_item.get("skills"), fallback=_as_text_list(fallback_hero.get("skills"), fallback=[])),
            "resources": _as_text_list(hero_item.get("resources"), fallback=_as_text_list(fallback_hero.get("resources"), fallback=[])),
            "stance": _as_sentence_text(hero_item.get("stance"), fallback=str(fallback_hero.get("stance") or fallback_hero.get("worldview") or "")),
            "relations": hero_item.get("relations") if isinstance(hero_item.get("relations"), list) else list(fallback_hero.get("relations", [])),
        }
        if str(hero_card.get("name") or "").strip() and str(hero_card.get("name") or "").strip() != str(fallback_hero.get("name") or "").strip():
            llm_count += 1
    except Exception as exc:  # noqa: BLE001
        _log_character_generation_error(
            paths,
            "plan-idea-characters-hero-error",
            error=exc,
            raw_response=hero_raw,
            stage="hero",
        )

    support_cards = [dict(item) for item in fallback_support]
    support_raw = ""
    try:
        support_list: list[Any]
        if seed_support_items:
            support_list = seed_support_items
        else:
            support_raw = _generate_text_block(
                cfg,
                system_prompt=(
                    "You design supporting characters for Chinese web novels. "
                    "Return YAML only, no code fences. "
                    "All names and fields must be written in Chinese. "
                    "Characters must be distinct, named, and plot-relevant."
                ),
                user_prompt=(
                    f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\n\n"
                    f"Reference protagonist:\n{yaml.safe_dump({'character': hero_card}, allow_unicode=True, sort_keys=False)}\n"
                    f"Reference global outline:\n{_truncate(global_outline_text, 1000)}\n\n"
                    f"Reference world:\n{_truncate(world_text, 1600)}\n\n"
                    f"Reference volume 01:\n{_truncate(volume_text, 1500)}\n\n"
                    "Write the file characters.yml as YAML only.\n"
                    "Write supporting characters as YAML only.\n"
                    "Required top-level key: characters\n"
                    "Rules:\n"
                    "1) Include at least 3 characters.\n"
                    "2) Include one likely ally, one likely antagonist, and one unstable variable.\n"
                    "3) Every character must have a real Chinese name, never generic placeholders like 同路人甲 or 对立者甲.\n"
                    "4) Every character must include: id, name, role, faction, goal, flaw, worldview, background, current_status, skills, resources, relations.\n"
                    "5) Make them clearly different from each other and specific to this exact idea and world.\n"
                    "6) skills, resources, and relations must be YAML lists.\n"
                ),
                max_tokens=min(llm_cap, 1600),
                timeout_seconds=timeout_seconds,
                output_format="yaml",
            )
            support_data = _safe_yaml_obj(support_raw)
            support_list = support_data.get("characters", []) if isinstance(support_data, dict) else []
            if not isinstance(support_list, list) or not support_list:
                raise RuntimeError("split character generation did not return supporting characters")
        normalized_support = [_normalize_character_card(item, idx) for idx, item in enumerate(support_list[:5])]
        invalid_names = {
            "主角",
            "同路人甲",
            "同路人乙",
            "对立者甲",
            "变量者甲",
            str(hero_card.get("name") or "").strip(),
        }
        normalized_support = [
            item for item in normalized_support
            if str(item.get("name") or "").strip() and str(item.get("name") or "").strip() not in invalid_names
        ]
        support_cards = _fill_missing_supporting_characters(normalized_support, fallback_support, minimum=3)
        if normalized_support:
            llm_count += 1
    except Exception as exc:  # noqa: BLE001
        _log_character_generation_error(
            paths,
            "plan-idea-characters-support-error",
            error=exc,
            raw_response=support_raw,
            stage="support",
        )

    return {"characters": [hero_card, *support_cards]}, llm_count


def _has_substantive_cheats(paths) -> bool:
    cheats = _load_yaml(paths.setting / "cheats.yml").get("cheats", [])
    if not isinstance(cheats, list):
        return False
    for item in cheats:
        if not isinstance(item, dict):
            continue
        if any(
            not _contains_placeholder_fragments(item.get(key))
            for key in ("name", "source", "cost")
        ):
            return True
    return False


def _normalize_cheat_item(raw: Any, fallback_item: dict[str, Any], *, owner: str = "hero", index: int = 1) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    rules = _as_text_list(data.get("rules"), fallback=_as_text_list(fallback_item.get("rules"), fallback=[
        "这个金手指不能一次性解决所有问题。",
        "每次使用都要付出代价，或者暴露新的风险。",
        "它最有价值的地方在于帮主角打开局面，而不是直接替主角通关。",
    ]))
    return {
        "id": str(data.get("id") or fallback_item.get("id") or f"cheat-{index:02d}"),
        "owner": str(data.get("owner") or fallback_item.get("owner") or owner),
        "name": _as_sentence_text(data.get("name"), fallback=str(fallback_item.get("name") or "关键金手指")),
        "source": _as_sentence_text(data.get("source"), fallback=str(fallback_item.get("source") or "与主角核心处境直接相关的特殊来源")),
        "type": _as_sentence_text(data.get("type"), fallback=str(fallback_item.get("type") or "edge")),
        "rules": rules,
        "cost": _as_sentence_text(data.get("cost"), fallback=str(fallback_item.get("cost") or "使用次数越多，暴露与反噬越明显。")),
        "current_use": _as_sentence_text(data.get("current_use"), fallback=str(fallback_item.get("current_use") or "前期先作为打开局面的关键筹码使用。")),
    }


def _merge_cheat_items(primary: list[dict[str, Any]], fallback_items: list[dict[str, Any]], *, owner: str = "hero") -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(primary or [], start=1):
        normalized = _normalize_cheat_item(item, fallback_items[min(idx - 1, len(fallback_items) - 1)] if fallback_items else {}, owner=owner, index=idx)
        cheat_id = str(normalized.get("id") or "").strip()
        if cheat_id and cheat_id not in seen:
            seen.add(cheat_id)
            merged.append(normalized)
    for idx, item in enumerate(fallback_items or [], start=1):
        normalized = _normalize_cheat_item(item, item, owner=owner, index=idx)
        cheat_id = str(normalized.get("id") or "").strip()
        if cheat_id and cheat_id not in seen:
            seen.add(cheat_id)
            merged.append(normalized)
    return merged[:3]


def _strip_fenced_block(text: str) -> str:
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", cleaned)
        cleaned = re.sub(r"\n```$", "", cleaned).strip()
    return cleaned


def _generate_text_block(
    cfg: dict[str, Any],
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    timeout_seconds: int,
    output_format: str = "plain",
) -> str:
    truncation_checks = {
        "plain": _looks_truncated_text,
        "markdown": _looks_truncated_markdown,
        "yaml": _looks_truncated_yaml,
    }
    should_continue = truncation_checks.get(output_format, _looks_truncated_text)
    raw = generate_text(
        cfg,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )
    raw = _strip_fenced_block(raw)
    rounds = 0
    while raw.strip() and should_continue(raw) and rounds < 2:
        tail = generate_text(
            cfg,
            system_prompt=system_prompt,
            user_prompt=(
                "Continue the same text from where you stopped.\n"
                "Do not restart from the beginning.\n"
                "Do not explain.\n"
                "Output only the missing continuation.\n\n"
                f"Current partial text:\n{_truncate(raw, 5000)}"
            ),
            max_tokens=max(500, int(max_tokens * 0.45)),
            timeout_seconds=timeout_seconds,
        )
        if not tail.strip():
            break
        raw = (raw.rstrip() + "\n" + _strip_fenced_block(tail).lstrip()).strip()
        rounds += 1
    return raw.strip()


def _try_generate_partial_json(
    cfg: dict[str, Any],
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    timeout_seconds: int,
) -> dict[str, Any] | None:
    def _json_maybe_incomplete(text: str) -> bool:
        stripped = str(text or "").strip()
        if not stripped:
            return False
        return stripped.count("{") > stripped.count("}") or stripped.count("[") > stripped.count("]")

    raw = generate_text(
        cfg,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )
    rounds = 0
    last_exc: Exception | None = None
    while rounds <= 2:
        try:
            data = _parse_llm_json_object(raw)
            return data if isinstance(data, dict) else None
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if rounds >= 2 or (not (_looks_truncated_text(raw) or _json_maybe_incomplete(raw))):
                break
            tail = generate_text(
                cfg,
                system_prompt=system_prompt,
                user_prompt=(
                    "Continue the same JSON object from where you stopped.\n"
                    "Do not restart from the beginning.\n"
                    "Do not explain.\n"
                    "Output only the missing continuation so the full result becomes one valid JSON object.\n\n"
                    f"Current partial JSON:\n{_truncate(raw, 5000)}"
                ),
                max_tokens=max(600, int(max_tokens * 0.45)),
                timeout_seconds=timeout_seconds,
            )
            if not tail.strip():
                break
            raw = (raw.rstrip() + tail.lstrip()).strip()
            rounds += 1
    if last_exc:
        raise last_exc
    return None


def _generate_idea_outline(paths, cfg: dict[str, Any], *, idea: str, genre: str, tone: str, target_volumes: int) -> tuple[dict[str, Any], bool, str]:
    fallback = _build_idea_outline_fallback(idea, genre, tone, target_volumes)
    existing_cheats = _load_yaml(paths.setting / "cheats.yml").get("cheats", [])
    if _has_substantive_cheats(paths):
        fallback["cheats"] = {"cheats": _merge_cheat_items(existing_cheats if isinstance(existing_cheats, list) else [], fallback["cheats"].get("cheats", []))}
    if not has_llm_backend(cfg):
        return fallback, False, "LLM backend unavailable, used fallback outline template"

    llm_cap = max(2400, int(cfg.get("llm", {}).get("max_tokens", 3200)))
    timeout_cap = max(120, int(cfg.get("llm", {}).get("timeout_seconds", 180)))
    existing_cheats_yaml = yaml.safe_dump({"cheats": existing_cheats if isinstance(existing_cheats, list) else []}, allow_unicode=True, sort_keys=False)
    payload = {
        "global_outline": fallback["global_outline"],
        "volume_01": fallback["volume_01"],
        "world_md": fallback["world_md"],
        "plot_blueprint_md": fallback["plot_blueprint_md"],
        "characters": fallback["characters"],
        "cheats": fallback["cheats"],
    }
    success_sections: list[str] = []

    try:
        global_user_prompt = (
            f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\nTarget volumes: {max(1, target_volumes)}\n\n"
            "Write the file global-outline.md in Chinese markdown only.\n"
            "Required headings:\n"
            "# Global Outline\n"
            "## 核心想法\n"
            "## 主角成长弧线\n"
            "## 世界钩子\n"
            "Rules:\n"
            "1) Each section must be concrete and directly useful for later planning.\n"
            "2) The 核心想法 section must not just restate the idea; it must sharpen the actual hook.\n"
            "3) The 世界钩子 section should explain what makes this world or setup addictive to read.\n"
            "4) Keep each section compact: 2-4 bullets or 1 short paragraph plus 2-3 bullets.\n"
            "5) Do not write volume-by-volume long summaries here.\n"
        )
        global_system_prompt = (
            "You are a Chinese web novel planning editor. "
            "Write Chinese markdown only, no code fences. "
            "Be concrete, specific, and useful for outlining. Avoid empty slogans."
        )
        global_outline_text = _generate_markdown_stage(
            cfg,
            system_prompt=global_system_prompt,
            user_prompt=global_user_prompt,
            top_heading="# Global Outline",
            required_headings=["## \u6838\u5fc3\u60f3\u6cd5", "## \u4e3b\u89d2\u6210\u957f\u5f27\u7ebf", "## \u4e16\u754c\u94a9\u5b50"],
            primary_max_tokens=min(llm_cap, 2200),
            tail_max_tokens=min(llm_cap, 1200),
            repair_max_tokens=min(llm_cap, 1400),
            section_max_tokens=min(llm_cap, 1200),
            timeout_seconds=timeout_cap,
            generation_mode="sectional",
        )
        if global_outline_text and global_outline_text.lstrip().startswith("#"):
            payload["global_outline"] = global_outline_text.rstrip() + "\n"
            success_sections.append("global")
    except Exception:
        pass

    try:
        world_user_prompt = (
            f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\n\n"
            f"Reference global outline:\n{_digest_markdown_for_prompt(payload['global_outline'], max_chars=900, lines_per_section=2)}\n\n"
            f"Existing cheats YAML:\n{existing_cheats_yaml}\n\n"
            "Write the file world.md in Chinese markdown only.\n"
            "Required headings:\n"
            "# World\n"
            "## 世界概况\n"
            "## 时代与地域\n"
            "## 社会结构\n"
            "## 资源与生产\n"
            "## 力量体系\n"
            "## 主要势力\n"
            "## 核心矛盾\n"
            "## 核心约束\n"
            "Rules:\n"
            "1) Use concrete nouns and systems, not generic placeholders.\n"
            "2) Make the world feel like this exact idea, not a reusable template.\n"
            "3) If a cheat or special advantage exists, explain how it fits into this world's rules and why it is dangerous or valuable.\n"
            "4) Keep every section compact and outline-level: 2-4 bullets, no long essays.\n"
        )
        world_system_prompt = (
            "You are a Chinese web novel worldbuilding editor. "
            "Write Chinese markdown only, no code fences. "
            "The world must directly support conflict, progression, and Volume 01 action."
        )
        world_text = _generate_markdown_stage(
            cfg,
            system_prompt=world_system_prompt,
            user_prompt=world_user_prompt,
            top_heading="# World",
            required_headings=["## 世界概况", "## 时代与地域", "## 社会结构", "## 资源与生产", "## 力量体系", "## 主要势力", "## 核心矛盾", "## 核心约束"],
            primary_max_tokens=min(llm_cap, 4200),
            tail_max_tokens=min(llm_cap, 1800),
            repair_max_tokens=min(llm_cap, 2000),
            section_max_tokens=min(llm_cap, 1400),
            timeout_seconds=timeout_cap,
            generation_mode="sectional",
        )
        if world_text and world_text.lstrip().startswith("#"):
            payload["world_md"] = world_text.rstrip() + "\n"
            success_sections.append("world")
    except Exception:
        pass

    try:
        plot_user_prompt = (
            f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\n\n"
            f"Reference global outline:\n{_digest_markdown_for_prompt(payload['global_outline'], max_chars=800, lines_per_section=2)}\n\n"
            f"Reference world:\n{_digest_markdown_for_prompt(payload['world_md'], max_chars=1100, lines_per_section=2)}\n\n"
            "Write the file plot_blueprint.md in Chinese markdown only.\n"
            "Required headings:\n"
            "# Plot Blueprint\n"
            "## Opening\n"
            "## Midpoint\n"
            "## Finale\n"
            "## Volume 01 Opening Conflict\n"
            "## Volume 01 Midpoint Shift\n"
            "## Volume 01 Final Hook\n"
            "Rules:\n"
            "1) Every section must describe a real event, pressure, turn, or payoff.\n"
            "2) Do not write abstract moral lessons.\n"
            "3) Volume 01 must feel like a web novel opening arc with momentum.\n"
            "4) Keep each section short: 2-4 bullets or a very short paragraph. No dialogue, no scene-level prose.\n"
        )
        plot_system_prompt = (
            "You are a Chinese web novel structural editor. "
            "Write Chinese markdown only, no code fences. "
            "Focus on executable plot planning rather than theme essays."
        )
        plot_text = _generate_markdown_stage(
            cfg,
            system_prompt=plot_system_prompt,
            user_prompt=plot_user_prompt,
            top_heading="# Plot Blueprint",
            required_headings=["## Opening", "## Midpoint", "## Finale", "## Volume 01 Opening Conflict", "## Volume 01 Midpoint Shift", "## Volume 01 Final Hook"],
            primary_max_tokens=min(llm_cap, 2800),
            tail_max_tokens=min(llm_cap, 1400),
            repair_max_tokens=min(llm_cap, 1600),
            section_max_tokens=min(llm_cap, 1200),
            timeout_seconds=timeout_cap,
            generation_mode="sectional",
        )
        if plot_text and plot_text.lstrip().startswith("#"):
            payload["plot_blueprint_md"] = plot_text.rstrip() + "\n"
            success_sections.append("plot")
    except Exception:
        pass

    try:
        volume_user_prompt = (
            f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\n\n"
            f"Reference global outline:\n{_digest_markdown_for_prompt(payload['global_outline'], max_chars=700, lines_per_section=2)}\n\n"
            f"Reference world:\n{_digest_markdown_for_prompt(payload['world_md'], max_chars=900, lines_per_section=2)}\n\n"
            f"Reference plot blueprint:\n{_digest_markdown_for_prompt(payload['plot_blueprint_md'], max_chars=900, lines_per_section=2)}\n\n"
            "Write the file volume-01.md in Chinese markdown only.\n"
            "Required headings:\n"
            "# Volume 01\n"
            "## 本卷定位\n"
            "## 本卷主线目标\n"
            "## 核心冲突\n"
            "## 关键阶段\n"
            "## 卷一起点事件\n"
            "## 卷一中段变化\n"
            "## 卷一卷末钩子\n"
            "## 卷末状态\n"
            "Rules:\n"
            "1) Make the opening arc specific to this idea.\n"
            "2) Avoid generic formulas like 'the protagonist faces pressure and grows'.\n"
            "3) 核心冲突 and 关键阶段 must be concrete enough to plan stories from.\n"
            "4) Stay at outline level only. No dialogue, no full scene narration, no long quotations.\n"
            "5) Each section should stay compact, usually 2-4 bullets.\n"
        )
        volume_system_prompt = (
            "You are a Chinese web novel volume planner. "
            "Write Chinese markdown only, no code fences. "
            "Volume 01 must be concrete enough to turn into story units immediately."
        )
        volume_text = _generate_markdown_stage(
            cfg,
            system_prompt=volume_system_prompt,
            user_prompt=volume_user_prompt,
            top_heading="# Volume 01",
            required_headings=[
                "## 本卷定位",
                "## 本卷主线目标",
                "## 核心冲突",
                "## 关键阶段",
                "## 卷一起点事件",
                "## 卷一中段变化",
                "## 卷一卷末钩子",
                "## 卷末状态",
            ],
            primary_max_tokens=min(llm_cap, 3200),
            tail_max_tokens=min(llm_cap, 1600),
            repair_max_tokens=min(llm_cap, 1800),
            section_max_tokens=min(llm_cap, 1400),
            timeout_seconds=timeout_cap,
            generation_mode="sectional",
        )
        if volume_text and volume_text.lstrip().startswith("#"):
            payload["volume_01"] = volume_text.rstrip() + "\n"
            success_sections.append("volume")
    except Exception:
        pass

    try:
        chars_payload, chars_llm_count = _generate_characters_split(
            paths,
            cfg,
            idea=idea,
            genre=genre,
            tone=tone,
            global_outline_text=payload["global_outline"],
            world_text=payload["world_md"],
            volume_text=payload["volume_01"],
            fallback_characters=fallback["characters"],
        )
        payload["characters"] = chars_payload
        if chars_llm_count:
            success_sections.append("characters")
    except Exception as exc:  # noqa: BLE001
        _log_character_generation_error(paths, "plan-idea-characters-error", error=exc, stage="wrapper")

    if False:
        """
        try:
            chars_text = _generate_text_block(
            cfg,
            system_prompt=(
                "You design characters for Chinese web novels. "
                "Return YAML only, no code fences. "
                "All names and fields must be written in Chinese. "
                "Characters must be distinct, named, and plot-relevant."
            ),
            user_prompt=(
                f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\n\n"
                f"Reference global outline:\n{_truncate(payload['global_outline'], 1200)}\n\n"
                f"Reference world:\n{_truncate(payload['world_md'], 1800)}\n\n"
                f"Reference volume 01:\n{_truncate(payload['volume_01'], 1600)}\n\n"
                "Write the file characters.yml as YAML only.\n"
                "Required top-level key: characters\n"
                "Rules:\n"
                "1) Include at least 4 characters.\n"
                "2) The protagonist must use id: hero and role: protagonist.\n"
                "3) Every character must have a real Chinese name, never generic placeholders like 主角、角色甲、同路人甲.\n"
                "4) Every character must include: id, name, role, faction, goal, flaw, worldview, background, current_status, skills, resources, relations.\n"
                "5) Include one likely ally, one likely antagonist, and one unstable variable.\n"
                "6) Make them specific to this exact idea and world.\n"
            ),
            max_tokens=min(llm_cap, 1800),
            timeout_seconds=timeout_cap,
            output_format="yaml",
        )
        chars_data = _safe_yaml_obj(chars_text)
        chars_list = chars_data.get("characters", []) if isinstance(chars_data, dict) else []
        if isinstance(chars_list, list) and chars_list:
            cards = [item for item in chars_list if isinstance(item, dict)]
            hero_raw = next((item for item in cards if str(item.get("id")) == "hero" or str(item.get("role")) == "protagonist"), cards[0] if cards else {})
            hero_card = {
                "id": "hero",
                "name": _as_sentence_text(hero_raw.get("name"), fallback="主角"),
                "role": "protagonist",
                "faction": _as_sentence_text(hero_raw.get("faction"), fallback="无"),
                "goal": _as_sentence_text(hero_raw.get("goal"), fallback="先解决当前困境，再逐步推进真正的长期目标。"),
                "flaw": _as_sentence_text(hero_raw.get("flaw"), fallback="能力、资源或性格上的短板，会让他在关键时刻付出额外代价。"),
                "worldview": _as_sentence_text(hero_raw.get("worldview"), fallback="相信环境会限制人，但同时也认为人可以通过选择和行动改变自己的处境。"),
                "background": _as_sentence_text(hero_raw.get("background"), fallback="与当前故事的核心矛盾直接相连，这段过往让他注定无法置身事外。"),
                "current_status": _as_sentence_text(hero_raw.get("current_status"), fallback="还处在起步阶段，手里能用的东西不多，但每次行动都可能把他推得更近主线。"),
                "strength": _as_sentence_text(hero_raw.get("strength"), fallback=_as_sentence_text(hero_raw.get("skills"), fallback="能快速观察局面，并在压力下做出行动决断。")),
                "skills": _as_text_list(hero_raw.get("skills"), fallback=["观察局势", "临场应对"]),
                "resources": _as_text_list(hero_raw.get("resources"), fallback=["少量信息", "初始筹码"]),
                "stance": _as_sentence_text(hero_raw.get("stance"), fallback="不愿被现成规则完全摆布，倾向用自己的方式找出路。"),
                "relations": hero_raw.get("relations") if isinstance(hero_raw.get("relations"), list) else [],
            }
            support_raw = [item for item in cards if item is not hero_raw][:5]
            support_cards = [_normalize_character_card(item, idx) for idx, item in enumerate(support_raw)]
            invalid_names = {"主角", "角色甲", "角色乙", "角色丙", "同路人甲", "对立者甲", "变量者甲"}
            support_cards = [item for item in support_cards if str(item.get("name") or "").strip() not in invalid_names]
            support_cards = _fill_missing_supporting_characters(support_cards, list(fallback["characters"]["characters"][1:]), minimum=3)
            payload["characters"] = {"characters": [hero_card, *support_cards]}
            success_sections.append("characters")
        except Exception:
            pass

        """

    try:
        cheats_text = _generate_text_block(
            cfg,
            system_prompt=(
                "You design cheats or special advantages for Chinese web novels. "
                "Return YAML only, no code fences. "
                "All values must be written in Chinese. "
                "A cheat must be specific, limited, costly, and useful in Volume 01."
            ),
            user_prompt=(
                f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\n\n"
                f"Reference world:\n{_truncate(payload['world_md'], 1800)}\n\n"
                f"Reference volume 01:\n{_truncate(payload['volume_01'], 1400)}\n\n"
                f"Existing cheats YAML:\n{existing_cheats_yaml}\n\n"
                "Write the file cheats.yml as YAML only.\n"
                "Required top-level key: cheats\n"
                "Rules:\n"
                "1) If existing cheats already contain a meaningful concept, preserve its identity and improve it.\n"
                "2) Each cheat item must include: id, owner, name, source, type, rules, cost, current_use.\n"
                "3) Avoid generic labels like 核心优势 unless the idea truly gives no better option.\n"
                "4) Make the cheat strongly tied to this story's world and opening arc.\n"
            ),
            max_tokens=min(llm_cap, 1200),
            timeout_seconds=timeout_cap,
            output_format="yaml",
        )
        cheats_data = _safe_yaml_obj(cheats_text)
        cheats_list = cheats_data.get("cheats", []) if isinstance(cheats_data, dict) else []
        if isinstance(cheats_list, list) and cheats_list:
            payload["cheats"] = {"cheats": _merge_cheat_items(cheats_list, fallback["cheats"].get("cheats", []))}
            success_sections.append("cheats")
    except Exception:
        pass

    if success_sections:
        return payload, True, f"LLM outline generated via split text calls: {', '.join(success_sections)}"

    system = (
        "You are a senior story architect for serialized Chinese web novels. "
        "Return JSON only with the exact keys requested below. "
        "All field values must be written in Chinese, even though this prompt is in English. "
        "Your job is to create an outline that is immediately usable for planning and drafting, not a vague pitch. "
        "Avoid generic fantasy boilerplate, placeholders, safe summaries, and empty slogans. "
        "Every major field must contain concrete dramatic information: pressure, interest, cost, opposition, leverage, or change. "
        "World rules must directly create plot pressure. Characters must want incompatible things. "
        "Volume 01 must feel publishable as the opening arc of a web novel, with a clear hook, escalation path, and end-state shift. "
        "Supporting characters must not be interchangeable. Give them distinct roles, motives, and current situations. "
        "Cheats or special advantages must be plot-driving, limited, costly, and tightly connected to the world rules rather than generic overpowered gifts."
    )
    user = (
        f"Idea: {idea}\n"
        f"Genre hint: {genre or 'auto'}\n"
        f"Tone hint: {tone or 'auto'}\n"
        f"Target volumes: {max(1, target_volumes)}\n\n"
        f"Existing cheats YAML (reuse and sharpen if it already contains a meaningful special advantage):\n{yaml.safe_dump({'cheats': existing_cheats if isinstance(existing_cheats, list) else []}, allow_unicode=True, sort_keys=False)}\n\n"
        "Return JSON only with these keys:\n"
        "book_premise, protagonist_arc, world_hook, world_overview, world_era, world_regions, world_social_structure, "
        "world_resource_system, world_power_rules, world_main_factions, world_contradictions, world_core_constraints, "
        "plot_opening, plot_midpoint, plot_finale, volume_01_opening_conflict, volume_01_midpoint_shift, volume_01_final_hook, "
        "protagonist_name, protagonist_background, protagonist_goal, protagonist_flaw, protagonist_strength, protagonist_resources, protagonist_stance, protagonist_faction, protagonist_worldview, protagonist_current_status, protagonist_skills, protagonist_resource_list, "
        "supporting_characters, cheats, volume_01_positioning, volume_01_goal, volume_01_conflicts, volume_01_key_phases, volume_01_end_state.\n\n"
        "Quality bar:\n"
        "1) Write for a Chinese long-form web novel, not a short synopsis.\n"
        "2) Make Volume 01 executable: opening problem, escalation, midpoint shift, stage win or loss, and strong end hook.\n"
        "3) Tie the world to the plot: resources, power rules, rank, geography, institutions, and taboos must all affect what the protagonist can or cannot do.\n"
        "4) Do not default to generic themes like 'the weak rise', 'justice versus evil', or 'the protagonist changes fate' unless they are made concrete.\n"
        "5) The protagonist must have a real early limitation that cannot be solved instantly by talent or destiny.\n"
        "6) Generate at least 3 supporting characters with distinct names, roles, goals, worldviews, current_status, skills, and resources. Include one likely ally, one likely rival or antagonist, and one unstable variable.\n"
        "7) cheats must be a JSON array of 1 to 3 objects. Each cheat must include: id, owner, name, source, type, rules, cost, current_use.\n"
        "8) If the existing cheats YAML already has a meaningful special advantage, preserve its core identity and improve it instead of replacing it with a generic template.\n"
        "9) A cheat must not be omnipotent. It should create both leverage and pressure, and it must affect Volume 01 directly.\n"
        "10) volume_01_conflicts must be concrete conflicts, not abstract themes.\n"
        "11) volume_01_key_phases must describe real story phases, not labels only.\n"
        "12) Avoid placeholder names, avoid question marks, avoid repeating the idea in slightly different words.\n"
        "13) Prefer specificity over breadth. It is better to define one vivid opening region and one sharp power structure than many vague concepts.\n\n"
        "Output formatting rules:\n"
        "- JSON only.\n"
        "- supporting_characters must be a JSON array of objects.\n"
        "- cheats must be a JSON array of objects.\n"
        "- protagonist_skills, protagonist_resource_list, world_regions, world_power_rules, world_main_factions, world_contradictions, volume_01_conflicts, and volume_01_key_phases should all be arrays.\n"
        "- Each array item should be concrete and readable in Chinese.\n"
    )
    raw = ""
    try:
        raw = generate_text(
            cfg,
            system_prompt=system,
            user_prompt=user,
            max_tokens=min(max(2200, int(cfg.get("llm", {}).get("max_tokens", 3200))), 3200),
            timeout_seconds=max(150, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
        )
        data = _parse_llm_json_object(raw)
        if not isinstance(data, dict):
            raise RuntimeError("idea outline parse failed: not dict")

        book_premise = _as_sentence_text(data.get("book_premise"), fallback=idea)
        protagonist_arc = _as_sentence_text(data.get("protagonist_arc"), fallback="\u4e3b\u89d2\u4ece\u88ab\u52a8\u5e94\u5bf9\u5c40\u9762\uff0c\u9010\u6b65\u8d70\u5411\u4e3b\u52a8\u505a\u51fa\u9009\u62e9\u5e76\u5f71\u54cd\u5468\u56f4\u4eba\u4e0e\u4e8b\u3002")
        world_hook = _as_sentence_text(data.get("world_hook"), fallback="\u8fd9\u4e2a\u4e16\u754c\u6709\u4e00\u5957\u4e0d\u5bb9\u5ffd\u89c6\u7684\u89c4\u5219\uff0c\u4efb\u4f55\u4eba\u60f3\u8981\u6539\u53d8\u547d\u8fd0\u90fd\u5fc5\u987b\u5148\u7406\u89e3\u5b83\u3001\u5229\u7528\u5b83\u6216\u4ed8\u51fa\u4ee3\u4ef7\u7a81\u7834\u5b83\u3002")

        world_overview = _as_sentence_text(data.get("world_overview"), fallback=book_premise)
        world_era = _as_sentence_text(data.get("world_era"), fallback="\u4e00\u4e2a\u65e7\u79e9\u5e8f\u4ecd\u5728\u8fd0\u8f6c\uff0c\u4f46\u7a33\u5b9a\u8868\u9762\u4e0b\u5df2\u7ecf\u5f00\u59cb\u51fa\u73b0\u88c2\u7f1d\u7684\u9636\u6bb5\u3002")
        world_regions = _as_text_list(data.get("world_regions"), fallback=["\u6545\u4e8b\u5f00\u5c40\u7684\u6838\u5fc3\u573a\u666f", "\u4f1a\u628a\u51b2\u7a81\u63a8\u5411\u66f4\u5927\u5c3a\u5ea6\u7684\u5916\u90e8\u533a\u57df", "\u51b3\u5b9a\u540e\u7eed\u683c\u5c40\u7684\u5173\u952e\u5730\u5e26"])
        world_social_structure = _as_sentence_text(data.get("world_social_structure"), fallback="\u638c\u63e1\u89c4\u5219\u4e0e\u8d44\u6e90\u7684\u4eba\uff0c\u4f9d\u9644\u89c4\u5219\u83b7\u5229\u7684\u4eba\uff0c\u4ee5\u53ca\u88ab\u89c4\u5219\u9650\u5236\u7684\u4eba\uff0c\u5171\u540c\u6784\u6210\u4e86\u8fd9\u4e2a\u4e16\u754c\u7684\u57fa\u672c\u5c42\u6b21\u3002")
        world_resource_system = _as_sentence_text(data.get("world_resource_system"), fallback="\u80fd\u591f\u5f71\u54cd\u529b\u91cf\u3001\u5730\u4f4d\u3001\u751f\u5b58\u6216\u4fe1\u606f\u6d41\u52a8\u7684\u8d44\u6e90\uff0c\u51b3\u5b9a\u4e86\u4eba\u7269\u7684\u884c\u52a8\u7a7a\u95f4\u3002")
        power_genre = genre or "\u8fd9\u4e2a\u4e16\u754c\u7684\u6838\u5fc3\u89c4\u5219"
        world_power_rules = _as_text_list(
            data.get("world_power_rules"),
            fallback=[
                f"{power_genre}\u76f8\u5173\u7684\u529b\u91cf\u6216\u89c4\u5219\uff0c\u4e0d\u4f1a\u6beb\u65e0\u4ee3\u4ef7\u5730\u88ab\u4efb\u610f\u4f7f\u7528",
                "\u8c01\u638c\u63e1\u6838\u5fc3\u8d44\u6e90\u4e0e\u89e3\u91ca\u6743\uff0c\u8c01\u5c31\u66f4\u5bb9\u6613\u4e3b\u5bfc\u79e9\u5e8f",
                "\u4e3b\u89d2\u82e5\u60f3\u6253\u5f00\u5c40\u9762\uff0c\u5fc5\u987b\u627e\u5230\u5c5e\u4e8e\u81ea\u5df1\u7684\u53ef\u6301\u7eed\u5207\u5165\u70b9",
            ],
        )
        world_main_factions = _as_text_list(data.get("world_main_factions"), fallback=["\u73b0\u6709\u79e9\u5e8f\u7684\u7ef4\u62a4\u8005", "\u4e0e\u4e3b\u89d2\u76ee\u6807\u76f4\u63a5\u76f8\u5173\u7684\u884c\u52a8\u8005", "\u53ef\u80fd\u6539\u53d8\u5e73\u8861\u7684\u7b2c\u4e09\u65b9"])
        world_contradictions = _as_text_list(data.get("world_contradictions"), fallback=["\u4e3b\u89d2\u76ee\u6807\u4e0e\u73b0\u6709\u89c4\u5219\u4e4b\u95f4\u7684\u51b2\u7a81", "\u77ed\u671f\u751f\u5b58\u9009\u62e9\u4e0e\u957f\u671f\u4ee3\u4ef7\u4e4b\u95f4\u7684\u62c9\u626f"])
        world_core_constraints = _as_sentence_text(data.get("world_core_constraints"), fallback="\u4e3b\u89d2\u4e0d\u53ef\u80fd\u5728\u524d\u671f\u4e00\u6b21\u6027\u89e3\u51b3\u6838\u5fc3\u95ee\u9898\uff0c\u53ea\u80fd\u5728\u8d44\u6e90\u6709\u9650\u3001\u4fe1\u606f\u4e0d\u5168\u548c\u5916\u90e8\u538b\u529b\u4e0b\u9010\u6b65\u63a8\u8fdb\u3002")

        plot_opening = _as_sentence_text(data.get("plot_opening"), fallback="\u5148\u5efa\u7acb\u4e3b\u89d2\u7684\u5f53\u524d\u5904\u5883\u3001\u6838\u5fc3\u76ee\u6807\u548c\u6700\u5148\u6321\u5728\u9762\u524d\u7684\u963b\u529b\u3002")
        plot_midpoint = _as_sentence_text(data.get("plot_midpoint"), fallback="\u4e3b\u89d2\u83b7\u5f97\u4e00\u6b21\u9636\u6bb5\u6027\u7a81\u7834\uff0c\u4f46\u4e5f\u56e0\u6b64\u9762\u5bf9\u66f4\u9ad8\u6210\u672c\u548c\u66f4\u5927\u53cd\u4f5c\u7528\u3002")
        plot_finale = _as_sentence_text(data.get("plot_finale"), fallback="\u7b2c\u4e00\u9636\u6bb5\u7684\u4e3b\u8981\u51b2\u7a81\u6682\u65f6\u6536\u675f\uff0c\u4f46\u66f4\u5927\u7684\u95ee\u9898\u88ab\u6b63\u5f0f\u6253\u5f00\u3002")
        volume_01_opening_conflict = _as_sentence_text(data.get("volume_01_opening_conflict"), fallback="\u4e00\u573a\u76f4\u63a5\u89e6\u53ca\u4e3b\u89d2\u751f\u5b58\u3001\u5229\u76ca\u6216\u5e95\u7ebf\u7684\u4e8b\u4ef6\uff0c\u8feb\u4f7f\u4ed6\u4e0d\u5f97\u4e0d\u884c\u52a8\u3002")
        volume_01_midpoint_shift = _as_sentence_text(data.get("volume_01_midpoint_shift"), fallback="\u4e3b\u89d2\u53d1\u73b0\u539f\u6709\u505a\u6cd5\u4e0d\u8db3\u4ee5\u7ee7\u7eed\u63a8\u8fdb\uff0c\u5fc5\u987b\u8c03\u6574\u7b56\u7565\u6216\u91cd\u65b0\u7ec4\u5408\u624b\u4e2d\u7684\u8d44\u6e90\u3002")
        volume_01_final_hook = _as_sentence_text(data.get("volume_01_final_hook"), fallback="\u4e3b\u89d2\u867d\u7136\u8fc8\u8fc7\u4e86\u5377\u4e00\u7684\u5173\u952e\u95e8\u69db\uff0c\u5374\u4e5f\u56e0\u6b64\u8fdb\u5165\u66f4\u5927\u7684\u5bf9\u6297\u6216\u683c\u5c40\u3002")

        protagonist_name = _as_sentence_text(data.get("protagonist_name"), fallback="\u4e3b\u89d2")
        protagonist_background = _as_sentence_text(data.get("protagonist_background"), fallback="\u4e0e\u5f53\u524d\u6545\u4e8b\u7684\u6838\u5fc3\u77db\u76fe\u76f4\u63a5\u76f8\u8fde\uff0c\u8fd9\u6bb5\u8fc7\u5f80\u8ba9\u4ed6\u6ce8\u5b9a\u65e0\u6cd5\u7f6e\u8eab\u4e8b\u5916\u3002")
        protagonist_goal = _as_sentence_text(data.get("protagonist_goal"), fallback="\u5148\u89e3\u51b3\u5f53\u524d\u56f0\u5883\uff0c\u518d\u9010\u6b65\u63a8\u8fdb\u771f\u6b63\u7684\u957f\u671f\u76ee\u6807\u3002")
        protagonist_flaw = _as_sentence_text(data.get("protagonist_flaw"), fallback="\u80fd\u529b\u3001\u8d44\u6e90\u6216\u6027\u683c\u4e0a\u7684\u77ed\u677f\uff0c\u4f1a\u8ba9\u4ed6\u5728\u5173\u952e\u65f6\u523b\u4ed8\u51fa\u989d\u5916\u4ee3\u4ef7\u3002")
        protagonist_strength = _as_sentence_text(data.get("protagonist_strength"), fallback="\u80fd\u5feb\u901f\u89c2\u5bdf\u5c40\u9762\uff0c\u5e76\u5728\u538b\u529b\u4e0b\u505a\u51fa\u884c\u52a8\u51b3\u65ad\u3002")
        protagonist_resources = _as_sentence_text(data.get("protagonist_resources"), fallback="\u624b\u91cc\u7b79\u7801\u6709\u9650\uff0c\u4f46\u4ecd\u63e1\u6709\u5c11\u91cf\u4fe1\u606f\u3001\u5173\u7cfb\u6216\u72ec\u7279\u4f18\u52bf\u3002")
        protagonist_stance = _as_sentence_text(data.get("protagonist_stance"), fallback="\u4e0d\u613f\u88ab\u73b0\u6210\u89c4\u5219\u5b8c\u5168\u6446\u5e03\uff0c\u503e\u5411\u7528\u81ea\u5df1\u7684\u65b9\u5f0f\u627e\u51fa\u8def\u3002")
        supporting_characters = data.get("supporting_characters") if isinstance(data.get("supporting_characters"), list) else []
        extra_cards = [_normalize_character_card(item, idx) for idx, item in enumerate(supporting_characters[:5])]
        if not protagonist_name:
            raise RuntimeError("idea outline invalid: protagonist_name missing")
        extra_cards = _fill_missing_supporting_characters(
            extra_cards,
            list(fallback["characters"]["characters"][1:]),
            minimum=3,
        )
        invalid_cards = [
            card for card in extra_cards
            if _contains_placeholder_fragments(card.get("name"))
            or _contains_placeholder_fragments(card.get("goal"))
            or _contains_placeholder_fragments(card.get("worldview"))
            or _contains_placeholder_fragments(card.get("current_status"))
        ]
        if invalid_cards:
            raise RuntimeError("idea outline invalid: supporting_characters contain placeholders")

        global_outline = (
            "# Global Outline\n\n"
            "## \u6838\u5fc3\u60f3\u6cd5\n"
            f"- {book_premise}\n\n"
            "## \u4e3b\u89d2\u6210\u957f\u5f27\u7ebf\n"
            f"- {protagonist_arc}\n\n"
            "## \u4e16\u754c\u94a9\u5b50\n"
            f"- {world_hook}\n"
        )
        conflicts_md = _as_markdown_bullets(data.get("volume_01_conflicts"), fallback="\u5916\u90e8\u963b\u529b\u4e0e\u5185\u90e8\u9009\u62e9\u538b\u529b\u4f1a\u540c\u65f6\u5b58\u5728")
        phases_md = _as_markdown_bullets(data.get("volume_01_key_phases"), fallback="\u5efa\u7acb\u5904\u5883\uff1b\u7b2c\u4e00\u6b21\u884c\u52a8\uff1b\u5c40\u52bf\u5347\u7ea7\uff1b\u9636\u6bb5\u6027\u6536\u675f")
        volume_positioning_fallback = "\u4f5c\u4e3a\u5168\u4e66\u8d77\u5377\uff0c\u8d1f\u8d23\u7acb\u4f4f\u4e16\u754c\u89c4\u5219\u3001\u4e3b\u89d2\u5904\u5883\u4e0e\u7b2c\u4e00\u5c42\u4e3b\u7ebf\u51b2\u7a81\u3002"
        volume_goal_fallback = "\u8ba9\u4e3b\u89d2\u62ff\u5230\u7b2c\u4e00\u6279\u53ef\u9a8c\u8bc1\u7684\u7ebf\u7d22\u3001\u8d44\u6e90\u6216\u4eba\u9645\u7b79\u7801\u3002"
        volume_end_fallback = "\u4e3b\u89d2\u5b8c\u6210\u7b2c\u4e00\u9636\u6bb5\u7684\u7a81\u7834\uff0c\u4f46\u540e\u7eed\u7684\u683c\u5c40\u548c\u4ee3\u4ef7\u4e5f\u968f\u4e4b\u53d8\u5f97\u66f4\u5927\u3002"
        volume_outline = (
            "# Volume 01\n\n"
            "## \u672c\u5377\u5b9a\u4f4d\n"
            f"- {_as_sentence_text(data.get('volume_01_positioning'), fallback=volume_positioning_fallback)}\n\n"
            "## \u672c\u5377\u4e3b\u7ebf\u76ee\u6807\n"
            f"- {_as_sentence_text(data.get('volume_01_goal'), fallback=volume_goal_fallback)}\n\n"
            "## \u6838\u5fc3\u51b2\u7a81\n"
            f"{conflicts_md}\n\n"
            "## \u5173\u952e\u9636\u6bb5\n"
            f"{phases_md}\n\n"
            "## \u5377\u4e00\u8d77\u70b9\u4e8b\u4ef6\n"
            f"- {volume_01_opening_conflict}\n\n"
            "## \u5377\u4e00\u4e2d\u6bb5\u53d8\u5316\n"
            f"- {volume_01_midpoint_shift}\n\n"
            "## \u5377\u4e00\u5377\u672b\u94a9\u5b50\n"
            f"- {volume_01_final_hook}\n\n"
            "## \u5377\u672b\u72b6\u6001\n"
            f"- {_as_sentence_text(data.get('volume_01_end_state'), fallback=volume_end_fallback)}\n"
        )
        payload = {
            "global_outline": global_outline,
            "volume_01": volume_outline,
            "world_md": (
                "# World\n\n"
                "## \u4e16\u754c\u6982\u51b5\n"
                f"- {world_overview}\n\n"
                "## \u65f6\u4ee3\u4e0e\u5730\u57df\n"
                f"- {world_era}\n"
                f"{_as_markdown_bullets(world_regions)}\n\n"
                "## \u793e\u4f1a\u7ed3\u6784\n"
                f"- {world_social_structure}\n\n"
                "## \u8d44\u6e90\u4e0e\u751f\u4ea7\n"
                f"- {world_resource_system}\n\n"
                "## \u529b\u91cf\u4f53\u7cfb\n"
                f"{_as_markdown_bullets(world_power_rules)}\n\n"
                "## \u4e3b\u8981\u52bf\u529b\n"
                f"{_as_markdown_bullets(world_main_factions)}\n\n"
                "## \u6838\u5fc3\u77db\u76fe\n"
                f"{_as_markdown_bullets(world_contradictions)}\n\n"
                "## \u6838\u5fc3\u7ea6\u675f\n"
                f"- {world_core_constraints}\n"
            ),
            "plot_blueprint_md": (
                "# Plot Blueprint\n\n"
                "## Opening\n"
                f"- {plot_opening}\n\n"
                "## Midpoint\n"
                f"- {plot_midpoint}\n\n"
                "## Finale\n"
                f"- {plot_finale}\n\n"
                "## Volume 01 Opening Conflict\n"
                f"- {volume_01_opening_conflict}\n\n"
                "## Volume 01 Midpoint Shift\n"
                f"- {volume_01_midpoint_shift}\n\n"
                "## Volume 01 Final Hook\n"
                f"- {volume_01_final_hook}\n"
            ),
            "characters": {
                "characters": [
                    {
                        "id": "hero",
                        "name": protagonist_name,
                        "role": "protagonist",
                        "faction": _as_sentence_text(data.get("protagonist_faction"), fallback="\u65e0"),
                        "goal": protagonist_goal,
                        "flaw": protagonist_flaw,
                        "worldview": _as_sentence_text(data.get("protagonist_worldview"), fallback="\u76f8\u4fe1\u73af\u5883\u4f1a\u9650\u5236\u4eba\uff0c\u4f46\u540c\u65f6\u4e5f\u8ba4\u4e3a\u4eba\u53ef\u4ee5\u901a\u8fc7\u9009\u62e9\u548c\u884c\u52a8\u6539\u53d8\u81ea\u5df1\u7684\u5904\u5883\u3002"),
                        "background": protagonist_background,
                        "current_status": _as_sentence_text(data.get("protagonist_current_status"), fallback="\u8fd8\u5904\u5728\u8d77\u6b65\u9636\u6bb5\uff0c\u624b\u91cc\u80fd\u7528\u7684\u4e1c\u897f\u4e0d\u591a\uff0c\u4f46\u6bcf\u6b21\u884c\u52a8\u90fd\u53ef\u80fd\u628a\u4ed6\u63a8\u5f97\u66f4\u8fd1\u4e3b\u7ebf\u3002"),
                        "strength": protagonist_strength,
                        "skills": _as_text_list(data.get("protagonist_skills"), fallback=[protagonist_strength]),
                        "resources": _as_text_list(data.get("protagonist_resource_list"), fallback=[protagonist_resources]),
                        "stance": protagonist_stance,
                        "relations": [{"target": card["id"], "type": "connected_to"} for card in extra_cards[:3]],
                    },
                    *extra_cards,
                ]
            },
            "cheats": {
                "cheats": _merge_cheat_items(
                    data.get("cheats") if isinstance(data.get("cheats"), list) else (existing_cheats if isinstance(existing_cheats, list) else []),
                    fallback["cheats"].get("cheats", []),
                )
            },
        }
        return payload, True, "LLM outline and richer initial setting generated"
    except Exception as exc:  # noqa: BLE001
        debug_parts = [f"error: {exc}\n"]
        if raw.strip():
            debug_parts.append("raw_response:\n")
            debug_parts.append(_truncate(raw, 12000))
            debug_parts.append("\n")
        partial_used = False
        partial_data: dict[str, Any] = {}

        try:
            core = _try_generate_partial_json(
                cfg,
                system_prompt=(
                    "You are a Chinese web novel architect. Return JSON only. "
                    "All values must be written in Chinese. "
                    "Focus only on premise, world pressure, plot blueprint, and volume 01 executable outline."
                ),
                user_prompt=(
                    f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\nTarget volumes: {max(1, target_volumes)}\n\n"
                    "Return JSON only with keys: "
                    "book_premise, protagonist_arc, world_hook, world_overview, world_era, world_regions, "
                    "world_social_structure, world_resource_system, world_power_rules, world_main_factions, "
                    "world_contradictions, world_core_constraints, plot_opening, plot_midpoint, plot_finale, "
                    "volume_01_opening_conflict, volume_01_midpoint_shift, volume_01_final_hook, "
                    "volume_01_positioning, volume_01_goal, volume_01_conflicts, volume_01_key_phases, volume_01_end_state."
                ),
                max_tokens=2200,
                timeout_seconds=max(120, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
            )
            if core:
                partial_data.update(core)
                partial_used = True
        except Exception as section_exc:  # noqa: BLE001
            debug_parts.append(f"core_partial_error: {section_exc}\n")

        try:
            chars = _try_generate_partial_json(
                cfg,
                system_prompt=(
                    "You design characters for a Chinese web novel. Return JSON only. "
                    "All values must be written in Chinese. Characters must be distinct, useful, and concrete."
                ),
                user_prompt=(
                    f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\n\n"
                    "Return JSON only with keys: "
                    "protagonist_name, protagonist_background, protagonist_goal, protagonist_flaw, protagonist_strength, "
                    "protagonist_resources, protagonist_stance, protagonist_faction, protagonist_worldview, "
                    "protagonist_current_status, protagonist_skills, protagonist_resource_list, supporting_characters.\n"
                    "supporting_characters must include at least 3 concrete characters."
                ),
                max_tokens=1800,
                timeout_seconds=max(120, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
            )
            if chars:
                partial_data.update(chars)
                partial_used = True
        except Exception as section_exc:  # noqa: BLE001
            debug_parts.append(f"characters_partial_error: {section_exc}\n")

        try:
            cheats = _try_generate_partial_json(
                cfg,
                system_prompt=(
                    "You design limited, plot-driving cheats for a Chinese web novel. Return JSON only. "
                    "All values must be written in Chinese. Cheats must create leverage and cost."
                ),
                user_prompt=(
                    f"Idea: {idea}\nGenre hint: {genre or 'auto'}\nTone hint: {tone or 'auto'}\n\n"
                    f"Existing cheats YAML:\n{yaml.safe_dump({'cheats': existing_cheats if isinstance(existing_cheats, list) else []}, allow_unicode=True, sort_keys=False)}\n\n"
                    "Return JSON only with key cheats. "
                    "cheats must be a JSON array of 1 to 3 objects, each with id, owner, name, source, type, rules, cost, current_use."
                ),
                max_tokens=1200,
                timeout_seconds=max(120, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
            )
            if cheats:
                partial_data.update(cheats)
                partial_used = True
        except Exception as section_exc:  # noqa: BLE001
            debug_parts.append(f"cheats_partial_error: {section_exc}\n")

        if partial_used:
            data = partial_data
            book_premise = _as_sentence_text(data.get("book_premise"), fallback=idea)
            protagonist_arc = _as_sentence_text(data.get("protagonist_arc"), fallback="主角从被动应对局面，逐步走向主动做出选择并影响周围人与事。")
            world_hook = _as_sentence_text(data.get("world_hook"), fallback="这个世界有一套不容忽视的规则，任何人想要改变命运都必须先理解它、利用它或付出代价突破它。")
            world_overview = _as_sentence_text(data.get("world_overview"), fallback=book_premise)
            world_era = _as_sentence_text(data.get("world_era"), fallback="一个旧秩序仍在运转，但稳定表面下已经开始出现裂缝的阶段。")
            world_regions = _as_text_list(data.get("world_regions"), fallback=["故事开局的核心场景", "会把冲突推向更大尺度的外部区域", "决定后续格局的关键地带"])
            world_social_structure = _as_sentence_text(data.get("world_social_structure"), fallback="掌握规则与资源的人，依附规则获利的人，以及被规则限制的人，共同构成了这个世界的基本层次。")
            world_resource_system = _as_sentence_text(data.get("world_resource_system"), fallback="能够影响力量、地位、生存或信息流动的资源，决定了人物的行动空间。")
            power_genre = genre or "这个世界的核心规则"
            world_power_rules = _as_text_list(data.get("world_power_rules"), fallback=[
                f"{power_genre}相关的力量或规则，不会毫无代价地被任意使用",
                "谁掌握核心资源与解释权，谁就更容易主导秩序",
                "主角若想打开局面，必须找到属于自己的可持续切入点",
            ])
            world_main_factions = _as_text_list(data.get("world_main_factions"), fallback=["现有秩序的维护者", "与主角目标直接相关的行动者", "可能改变平衡的第三方"])
            world_contradictions = _as_text_list(data.get("world_contradictions"), fallback=["主角目标与现有规则之间的冲突", "短期生存选择与长期代价之间的拉扯"])
            world_core_constraints = _as_sentence_text(data.get("world_core_constraints"), fallback="主角不可能在前期一次性解决核心问题，只能在资源有限、信息不全和外部压力下逐步推进。")
            plot_opening = _as_sentence_text(data.get("plot_opening"), fallback="先建立主角的当前处境、核心目标和最先挡在面前的阻力。")
            plot_midpoint = _as_sentence_text(data.get("plot_midpoint"), fallback="主角获得一次阶段性突破，但也因此面对更高成本和更大反作用。")
            plot_finale = _as_sentence_text(data.get("plot_finale"), fallback="第一阶段的主要冲突暂时收束，但更大的问题被正式打开。")
            volume_01_opening_conflict = _as_sentence_text(data.get("volume_01_opening_conflict"), fallback="一场直接触及主角生存、利益或底线的事件，迫使他不得不行动。")
            volume_01_midpoint_shift = _as_sentence_text(data.get("volume_01_midpoint_shift"), fallback="主角发现原有做法不足以继续推进，必须调整策略或重新组合手中的资源。")
            volume_01_final_hook = _as_sentence_text(data.get("volume_01_final_hook"), fallback="主角虽然迈过了卷一的关键门槛，却也因此进入更大的对抗或格局。")
            protagonist_name = _as_sentence_text(data.get("protagonist_name"), fallback="主角")
            protagonist_background = _as_sentence_text(data.get("protagonist_background"), fallback="与当前故事的核心矛盾直接相连，这段过往让他注定无法置身事外。")
            protagonist_goal = _as_sentence_text(data.get("protagonist_goal"), fallback="先解决当前困境，再逐步推进真正的长期目标。")
            protagonist_flaw = _as_sentence_text(data.get("protagonist_flaw"), fallback="能力、资源或性格上的短板，会让他在关键时刻付出额外代价。")
            protagonist_strength = _as_sentence_text(data.get("protagonist_strength"), fallback="能快速观察局面，并在压力下做出行动决断。")
            protagonist_resources = _as_sentence_text(data.get("protagonist_resources"), fallback="手里筹码有限，但仍握有少量信息、关系或独特优势。")
            protagonist_stance = _as_sentence_text(data.get("protagonist_stance"), fallback="不愿被现成规则完全摆布，倾向用自己的方式找出路。")
            supporting_characters = data.get("supporting_characters") if isinstance(data.get("supporting_characters"), list) else []
            extra_cards = [_normalize_character_card(item, idx) for idx, item in enumerate(supporting_characters[:5])]
            extra_cards = _fill_missing_supporting_characters(extra_cards, list(fallback["characters"]["characters"][1:]), minimum=3)
            conflicts_md = _as_markdown_bullets(data.get("volume_01_conflicts"), fallback="外部阻力与内部选择压力会同时存在")
            phases_md = _as_markdown_bullets(data.get("volume_01_key_phases"), fallback="建立处境；第一次行动；局势升级；阶段性收束")
            volume_positioning_fallback = "作为全书起卷，负责立住世界规则、主角处境与第一层主线冲突。"
            volume_goal_fallback = "让主角拿到第一批可验证的线索、资源或人际筹码。"
            volume_end_fallback = "主角完成第一阶段的突破，但后续的格局和代价也随之变得更大。"
            payload = {
                "global_outline": "# Global Outline\n\n## 核心想法\n"
                f"- {book_premise}\n\n## 主角成长弧线\n- {protagonist_arc}\n\n## 世界钩子\n- {world_hook}\n",
                "volume_01": "# Volume 01\n\n## 本卷定位\n"
                f"- {_as_sentence_text(data.get('volume_01_positioning'), fallback=volume_positioning_fallback)}\n\n"
                "## 本卷主线目标\n"
                f"- {_as_sentence_text(data.get('volume_01_goal'), fallback=volume_goal_fallback)}\n\n"
                "## 核心冲突\n"
                f"{conflicts_md}\n\n## 关键阶段\n{phases_md}\n\n## 卷一起点事件\n- {volume_01_opening_conflict}\n\n"
                f"## 卷一中段变化\n- {volume_01_midpoint_shift}\n\n## 卷一卷末钩子\n- {volume_01_final_hook}\n\n## 卷末状态\n- {_as_sentence_text(data.get('volume_01_end_state'), fallback=volume_end_fallback)}\n",
                "world_md": "# World\n\n## 世界概况\n"
                f"- {world_overview}\n\n## 时代与地域\n- {world_era}\n{_as_markdown_bullets(world_regions)}\n\n"
                f"## 社会结构\n- {world_social_structure}\n\n## 资源与生产\n- {world_resource_system}\n\n"
                f"## 力量体系\n{_as_markdown_bullets(world_power_rules)}\n\n## 主要势力\n{_as_markdown_bullets(world_main_factions)}\n\n"
                f"## 核心矛盾\n{_as_markdown_bullets(world_contradictions)}\n\n## 核心约束\n- {world_core_constraints}\n",
                "plot_blueprint_md": "# Plot Blueprint\n\n## Opening\n"
                f"- {plot_opening}\n\n## Midpoint\n- {plot_midpoint}\n\n## Finale\n- {plot_finale}\n\n"
                f"## Volume 01 Opening Conflict\n- {volume_01_opening_conflict}\n\n## Volume 01 Midpoint Shift\n- {volume_01_midpoint_shift}\n\n## Volume 01 Final Hook\n- {volume_01_final_hook}\n",
                "characters": {
                    "characters": [
                        {
                            "id": "hero",
                            "name": protagonist_name,
                            "role": "protagonist",
                            "faction": _as_sentence_text(data.get("protagonist_faction"), fallback="无"),
                            "goal": protagonist_goal,
                            "flaw": protagonist_flaw,
                            "worldview": _as_sentence_text(data.get("protagonist_worldview"), fallback="相信环境会限制人，但同时也认为人可以通过选择和行动改变自己的处境。"),
                            "background": protagonist_background,
                            "current_status": _as_sentence_text(data.get("protagonist_current_status"), fallback="还处在起步阶段，手里能用的东西不多，但每次行动都可能把他推得更近主线。"),
                            "strength": protagonist_strength,
                            "skills": _as_text_list(data.get("protagonist_skills"), fallback=[protagonist_strength]),
                            "resources": _as_text_list(data.get("protagonist_resource_list"), fallback=[protagonist_resources]),
                            "stance": protagonist_stance,
                            "relations": [{"target": card["id"], "type": "connected_to"} for card in extra_cards[:3]],
                        },
                        *extra_cards,
                    ]
                },
                "cheats": {
                    "cheats": _merge_cheat_items(
                        data.get("cheats") if isinstance(data.get("cheats"), list) else (existing_cheats if isinstance(existing_cheats, list) else []),
                        fallback["cheats"].get("cheats", []),
                    )
                },
            }
            _write_log(paths.logs / "write", "plan-idea-error", "".join(debug_parts))
            return payload, True, f"LLM outline primary call failed, recovered via split calls: {exc}"

        _write_log(paths.logs / "write", "plan-idea-error", "".join(debug_parts))
        return fallback, False, f"LLM outline failed, used fallback: {exc}"


def _handle_plan_idea(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    global_file = paths.outline / "global-outline.md"
    volume_file = paths.outline / "volume-01.md"
    world_file = paths.setting / "world.md"
    blueprint_file = paths.setting / "plot_blueprint.md"
    characters_file = paths.setting / "characters.yml"
    cheats_file = paths.setting / "cheats.yml"
    existing_files = []
    for fp in (global_file, volume_file, world_file, blueprint_file, characters_file, cheats_file):
        if fp.exists() and _read_text(fp).strip() and (not args.overwrite):
            existing_files.append(fp.name)
    if existing_files:
        print(f"plan idea: skipped, existing files present: {', '.join(existing_files)}")
        return 1

    payload, llm_used, note = _generate_idea_outline(
        paths,
        cfg,
        idea=args.idea,
        genre=args.genre,
        tone=args.tone,
        target_volumes=args.target_volumes,
    )
    global_file.write_text(payload["global_outline"].rstrip() + "\n", encoding="utf-8")
    volume_file.write_text(payload["volume_01"].rstrip() + "\n", encoding="utf-8")
    world_file.write_text(payload["world_md"].rstrip() + "\n", encoding="utf-8")
    blueprint_file.write_text(payload["plot_blueprint_md"].rstrip() + "\n", encoding="utf-8")
    _dump_yaml(characters_file, payload["characters"])
    _dump_yaml(cheats_file, payload["cheats"])
    _handle_setting_sync(argparse.Namespace())
    print("plan idea completed")
    print(f"- llm_used: {llm_used}")
    print(
        "- wrote: "
        f"{global_file.name}, {volume_file.name}, {world_file.name}, "
        f"{blueprint_file.name}, {characters_file.name}, {cheats_file.name}"
    )
    print(f"- note: {note}")
    return 0

def _story_character_names(paths) -> dict[str, str]:
    characters = _load_yaml(paths.setting / "characters.yml").get("characters", [])
    cards = [item for item in characters if isinstance(item, dict)]
    hero = next((item for item in cards if str(item.get("id")) == "hero"), cards[0] if cards else {})
    ally = next((item for item in cards if str(item.get("id")) != "hero" and str(item.get("role", "")) != "antagonist"), cards[1] if len(cards) > 1 else {})
    rival = next((item for item in cards if str(item.get("role", "")) == "antagonist"), cards[2] if len(cards) > 2 else {})
    swing = next((item for item in cards if str(item.get("id")) not in {str(hero.get("id")), str(ally.get("id")), str(rival.get("id"))}), cards[3] if len(cards) > 3 else {})
    return {
        "hero": str(hero.get("name") or "\u4e3b\u89d2"),
        "ally": str(ally.get("name") or "\u540c\u4f34"),
        "rival": str(rival.get("name") or "\u5bf9\u624b"),
        "swing": str(swing.get("name") or "\u53d8\u6570\u89d2\u8272"),
    }


def _project_fallback_story_context(paths, volume_no: int) -> dict[str, str]:
    global_outline = _read_text(paths.outline / "global-outline.md")
    volume_outline = _read_text(paths.outline / f"volume-{volume_no:02d}.md")
    world_text = _read_text(paths.setting / "world.md")
    premise = _first_nonempty(
        *(_extract_markdown_bullets(global_outline, "## \u6838\u5fc3\u60f3\u6cd5")[:1]),
        *(_extract_markdown_bullets(world_text, "## \u4e16\u754c\u6982\u51b5")[:1]),
        f"\u5377{volume_no:02d}\u9700\u8981\u56f4\u7ed5\u5f53\u524d\u4e3b\u7ebf\u5efa\u7acb\u65b0\u7684\u51b2\u7a81\u4e0e\u53d8\u5316\u3002",
    )
    positioning = _first_nonempty(
        *(_extract_markdown_bullets(volume_outline, "## \u672c\u5377\u5b9a\u4f4d")[:1]),
        f"\u5377{volume_no:02d}\u8d1f\u8d23\u628a\u201c{premise}\u201d\u771f\u6b63\u843d\u5230\u5177\u4f53\u5267\u60c5\u91cc\u3002",
    )
    goal = _first_nonempty(
        *(_extract_markdown_bullets(volume_outline, "## \u672c\u5377\u4e3b\u7ebf\u76ee\u6807")[:1]),
        "\u4e3b\u89d2\u5fc5\u987b\u62ff\u5230\u4e00\u4e2a\u53ef\u9a8c\u8bc1\u7684\u9636\u6bb5\u6027\u6210\u679c\uff0c\u5426\u5219\u540e\u7eed\u4e3b\u7ebf\u65e0\u6cd5\u6210\u7acb\u3002",
    )
    conflicts = _extract_markdown_bullets(volume_outline, "## \u6838\u5fc3\u51b2\u7a81")
    if not conflicts:
        conflicts = [
            "\u5916\u90e8\u538b\u529b\u4f1a\u903c\u4e3b\u89d2\u5c3d\u5feb\u9009\u8fb9\u3001\u884c\u52a8\u6216\u627f\u62c5\u4ee3\u4ef7\u3002",
            "\u4e3b\u89d2\u73b0\u6709\u80fd\u529b\u4e0e\u771f\u6b63\u60f3\u8fbe\u6210\u7684\u76ee\u6807\u4e4b\u95f4\u5b58\u5728\u660e\u663e\u843d\u5dee\u3002",
        ]
    end_state = _first_nonempty(
        *(_extract_markdown_bullets(volume_outline, "## \u5377\u672b\u72b6\u6001")[:1]),
        f"\u5377{volume_no:02d}\u7ed3\u675f\u65f6\uff0c\u4e3b\u89d2\u4f1a\u8fdb\u5165\u4e00\u4e2a\u66f4\u96be\u4f46\u4e5f\u66f4\u4e3b\u52a8\u7684\u65b0\u9636\u6bb5\u3002",
    )
    return {
        "premise": premise,
        "positioning": positioning,
        "goal": goal,
        "conflict_1": conflicts[0],
        "conflict_2": conflicts[1] if len(conflicts) > 1 else conflicts[0],
        "end_state": end_state,
    }


def _default_story_units(paths, volume_no: int) -> list[dict[str, Any]]:
    names = _story_character_names(paths)
    hero = names["hero"]
    ally = names["ally"]
    rival = names["rival"]
    swing = names["swing"]
    ctx = _project_fallback_story_context(paths, volume_no)
    return [
        {
            "id": f"v{volume_no:02d}-s01",
            "title": "\u88ab\u8feb\u5165\u5c40",
            "type": "setup",
            "purpose": f"\u8ba9{hero}\u771f\u6b63\u8fdb\u5165\u201c{ctx['premise']}\u201d\u8fd9\u6761\u4e3b\u7ebf\uff0c\u5148\u7acb\u4f4f\u672c\u5377\u8d77\u70b9\u4e0e\u7b2c\u4e00\u91cd\u538b\u529b\u3002",
            "goal": f"\u903c{hero}\u5728\u5377\u521d\u5c31\u9762\u5bf9\u201c{ctx['goal']}\u201d\u76f8\u5173\u7684\u73b0\u5b9e\u96be\u9898\uff0c\u62ff\u5230\u7b2c\u4e00\u4e2a\u53ef\u4ee5\u7ee7\u7eed\u884c\u52a8\u7684\u5207\u5165\u53e3\u3002",
            "conflicts": [ctx["conflict_1"], f"{hero}\u51c6\u5907\u4e0d\u8db3\uff0c{rival}\u5374\u5df2\u7ecf\u5148\u4e00\u6b65\u5361\u4f4f\u5c40\u9762\u3002"],
            "entry_state": f"{hero}\u8fd8\u6ca1\u6709\u7a33\u56fa\u7acb\u8db3\u70b9\uff0c\u53ea\u80fd\u5148\u60f3\u529e\u6cd5\u5728\u201c{ctx['positioning']}\u201d\u91cc\u6d3b\u4e0b\u6765\u3002",
            "exit_state": f"{hero}\u62ff\u5230\u7b2c\u4e00\u6761\u5173\u952e\u7ebf\u7d22\uff0c\u4e5f\u548c{ally}\u5efa\u7acb\u4e86\u6700\u521d\u7684\u5408\u4f5c\u53ef\u80fd\u3002",
            "key_turn": f"{hero}\u53d1\u73b0\u773c\u524d\u9ebb\u70e6\u53ea\u662f\u8868\u5c42\uff0c\u771f\u6b63\u7684\u96be\u70b9\u548c\u201c{ctx['premise']}\u201d\u80cc\u540e\u7684\u66f4\u5927\u5c40\u52bf\u6709\u5173\u3002",
            "focus_characters": [hero, ally, rival],
            "focus_factions": ["\u5f53\u524d\u4e3b\u821e\u53f0", "\u65e2\u6709\u79e9\u5e8f\u4e00\u65b9"],
            "stakes": f"\u5982\u679c{hero}\u8fde\u5377\u521d\u5207\u5165\u53e3\u90fd\u6293\u4e0d\u4f4f\uff0c\u540e\u7eed\u5173\u4e8e\u201c{ctx['premise']}\u201d\u7684\u4e3b\u7ebf\u5c31\u6ca1\u6709\u843d\u5730\u6293\u624b\u3002",
            "delivery": "\u4ea4\u4ed8\u5377\u521d\u4e8b\u4ef6\u3001\u521d\u59cb\u538b\u529b\u7ed3\u6784\u3001\u4ee5\u53ca\u7b2c\u4e00\u7ec4\u53ef\u6301\u7eed\u63a8\u8fdb\u7684\u4eba\u7269\u5173\u7cfb\u3002",
            "estimate_chapters": "2-3",
            "strands": {"quest": 0.55, "fire": 0.25, "constellation": 0.20},
        },
        {
            "id": f"v{volume_no:02d}-s02",
            "title": "\u7b2c\u4e00\u6b21\u8bd5\u63a2",
            "type": "probe",
            "purpose": f"\u8ba9{hero}\u628a\u7b2c\u4e00\u6b65\u884c\u52a8\u771f\u6b63\u843d\u5730\uff0c\u9a8c\u8bc1\u81ea\u5df1\u662f\u5426\u6709\u80fd\u529b\u63a8\u52a8\u201c{ctx['goal']}\u201d\u3002",
            "goal": f"\u56f4\u7ed5\u201c{ctx['conflict_1']}\u201d\u505a\u4e00\u6b21\u4e3b\u52a8\u8bd5\u63a2\uff0c\u903c\u51fa\u5bf9\u624b\u3001\u89c4\u5219\u6216\u5c40\u52bf\u7684\u771f\u5b9e\u53cd\u5e94\u3002",
            "conflicts": [f"{rival}\u5f00\u59cb\u8ba4\u771f\u76ef\u4e0a{hero}\u7684\u52a8\u4f5c", f"{ally}\u62c5\u5fc3\u8fd9\u6b21\u8bd5\u63a2\u4f1a\u628a\u5927\u5bb6\u4e00\u8d77\u62d6\u5165\u66f4\u5927\u7684\u4ee3\u4ef7"],
            "entry_state": f"{hero}\u867d\u7136\u62ff\u5230\u4e00\u70b9\u5207\u5165\u53e3\uff0c\u4f46\u8fd8\u6ca1\u6709\u771f\u6b63\u8bc1\u660e\u81ea\u5df1\u80fd\u63a8\u8fdb\u5c40\u9762\u3002",
            "exit_state": f"{hero}\u83b7\u5f97\u4e00\u573a\u5c0f\u80dc\u6216\u4e00\u9879\u5b9e\u8d28\u8fdb\u5c55\uff0c\u4e5f\u7b2c\u4e00\u6b21\u611f\u5230\u53cd\u6251\u6b63\u5728\u9760\u8fd1\u3002",
            "key_turn": f"{hero}\u610f\u8bc6\u5230\u65e7\u529e\u6cd5\u6491\u4e0d\u4e86\u591a\u4e45\uff0c\u5fc5\u987b\u9488\u5bf9\u201c{ctx['conflict_2']}\u201d\u8c03\u6574\u7b56\u7565\u3002",
            "focus_characters": [hero, ally, swing],
            "focus_factions": ["\u4e3b\u89d2\u4e00\u65b9", "\u89c2\u671b\u52bf\u529b"],
            "stakes": f"\u8fd9\u4e00\u6b65\u5982\u679c\u5931\u8d25\uff0c{hero}\u521a\u79ef\u7d2f\u8d77\u6765\u7684\u4fe1\u8a89\u3001\u8d44\u6e90\u6216\u4e3b\u52a8\u6743\u4f1a\u7acb\u523b\u56de\u5410\u3002",
            "delivery": "\u4ea4\u4ed8\u7b2c\u4e00\u6b21\u5b9e\u6218\u8bd5\u63a2\u3001\u7b2c\u4e00\u6b21\u9636\u6bb5\u6536\u83b7\uff0c\u4ee5\u53ca\u66f4\u6e05\u6670\u7684\u5bf9\u6297\u8f6e\u5ed3\u3002",
            "estimate_chapters": "2-3",
            "strands": {"quest": 0.45, "fire": 0.20, "constellation": 0.35},
        },
        {
            "id": f"v{volume_no:02d}-s03",
            "title": "\u5c40\u52bf\u5347\u7ea7",
            "type": "escalation",
            "purpose": f"\u8ba9{hero}\u5728\u66f4\u9ad8\u538b\u7684\u73af\u5883\u91cc\u7ee7\u7eed\u63a8\u8fdb\u4e3b\u7ebf\uff0c\u540c\u65f6\u66b4\u9732\u771f\u6b63\u7684\u80fd\u529b\u77ed\u677f\u548c\u4ee3\u4ef7\u3002",
            "goal": f"\u56f4\u7ed5\u201c{ctx['conflict_2']}\u201d\u5b8c\u6210\u4e00\u6b21\u66f4\u5192\u9669\u7684\u63a8\u8fdb\uff0c\u8ba9\u5c40\u52bf\u4ece\u8bd5\u63a2\u5347\u7ea7\u4e3a\u516c\u5f00\u78b0\u649e\u3002",
            "conflicts": [f"{rival}\u4e0d\u518d\u65c1\u89c2\uff0c\u5f00\u59cb\u6709\u9488\u5bf9\u6027\u5730\u53cd\u5236{hero}", f"{swing}\u7684\u7acb\u573a\u6447\u6446\u4f1a\u8ba9\u4e3b\u89d2\u4e00\u65b9\u7684\u8ba1\u5212\u968f\u65f6\u5931\u63a7"],
            "entry_state": f"{hero}\u5df2\u7ecf\u8bc1\u660e\u81ea\u5df1\u4e0d\u662f\u5076\u7136\u649e\u8fd0\u6c14\uff0c\u4f46\u4e5f\u56e0\u6b64\u7ad9\u5230\u4e86\u66f4\u5371\u9669\u7684\u4f4d\u7f6e\u3002",
            "exit_state": f"{hero}\u62ff\u5230\u66f4\u5173\u952e\u7684\u7b79\u7801\uff0c\u540c\u65f6\u4e0d\u5f97\u4e0d\u627f\u53d7\u66f4\u76f4\u63a5\u7684\u53cd\u566c\u3002",
            "key_turn": f"{hero}\u53d1\u73b0\u82e5\u60f3\u771f\u6b63\u5b8c\u6210\u201c{ctx['goal']}\u201d\uff0c\u5c31\u5fc5\u987b\u4ed8\u51fa\u6bd4\u9884\u671f\u66f4\u9ad8\u7684\u4ee3\u4ef7\u3002",
            "focus_characters": [hero, ally, swing, rival],
            "focus_factions": ["\u4e3b\u89d2\u4e00\u65b9", "\u5bf9\u624b\u4e00\u65b9", "\u6447\u6446\u7b2c\u4e09\u65b9"],
            "stakes": f"\u5982\u679c\u8fd9\u4e00\u8f6e\u5347\u7ea7\u5931\u8d25\uff0c\u524d\u4e24\u9636\u6bb5\u79ef\u7d2f\u7684\u4f18\u52bf\u4f1a\u88ab\u9010\u6b65\u62c6\u7a7a\uff0c{hero}\u8fd8\u4f1a\u63d0\u524d\u66b4\u9732\u5f31\u70b9\u3002",
            "delivery": "\u4ea4\u4ed8\u4e3b\u7ebf\u5347\u7ea7\u3001\u53cd\u5236\u538b\u529b\u3001\u89d2\u8272\u5173\u7cfb\u88c2\u53d8\uff0c\u4ee5\u53ca\u65b0\u7684\u9636\u6bb5\u76ee\u6807\u3002",
            "estimate_chapters": "2-3",
            "strands": {"quest": 0.50, "fire": 0.30, "constellation": 0.20},
        },
        {
            "id": f"v{volume_no:02d}-s04",
            "title": "\u9636\u6bb5\u6027\u53cd\u51fb",
            "type": "payoff",
            "purpose": f"\u8ba9{hero}\u5728\u5377\u672b\u62ff\u5230\u4e00\u6b21\u9636\u6bb5\u80dc\u5229\uff0c\u5e76\u628a\u4e0b\u4e00\u5377\u6216\u4e0b\u4e00\u9636\u6bb5\u7684\u66f4\u5927\u95ee\u9898\u629b\u51fa\u6765\u3002",
            "goal": f"\u56f4\u7ed5\u201c{ctx['goal']}\u201d\u5b8c\u6210\u4e00\u6b21\u516c\u5f00\u644a\u724c\u3001\u4e89\u593a\u6216\u51b3\u65ad\uff0c\u8bc1\u660e\u4e3b\u89d2\u5df2\u7ecf\u6539\u53d8\u4e86\u5c40\u9762\u3002",
            "conflicts": [f"{rival}\u7ec8\u4e8e\u628a{hero}\u89c6\u4e3a\u771f\u6b63\u5a01\u80c1", f"{hero}\u5fc5\u987b\u5728\u7ed3\u679c\u3001\u4ee3\u4ef7\u548c\u540e\u7eed\u66b4\u9732\u4e4b\u95f4\u505a\u9009\u62e9"],
            "entry_state": f"{hero}\u5df2\u7ecf\u6ca1\u6709\u8f7b\u677e\u9000\u573a\u7684\u53ef\u80fd\uff0c\u53ea\u80fd\u786c\u7740\u5934\u76ae\u628a\u5f53\u524d\u5c40\u9762\u63a8\u5230\u89c1\u5206\u6653\u3002",
            "exit_state": ctx["end_state"],
            "key_turn": f"{hero}\u610f\u8bc6\u5230\u8fd9\u573a\u9636\u6bb5\u80dc\u5229\u5e76\u4e0d\u662f\u7ec8\u70b9\uff0c\u800c\u53ea\u662f\u201c{ctx['premise']}\u201d\u66f4\u5927\u98ce\u66b4\u7684\u5f00\u59cb\u3002",
            "focus_characters": [hero, ally, rival],
            "focus_factions": ["\u5f53\u524d\u4e3b\u821e\u53f0", "\u66f4\u9ad8\u5c42\u538b\u529b\u6765\u6e90"],
            "stakes": f"\u8d62\u4e0d\u4e0b\u6765\uff0c\u5377{volume_no:02d}\u524d\u9762\u7684\u79ef\u7d2f\u4f1a\u5927\u5e45\u8d2c\u503c\uff1b\u8d62\u4e0b\u6765\uff0c\u4e5f\u4f1a\u7acb\u523b\u5f15\u6765\u65b0\u7684\u66f4\u5927\u538b\u529b\u3002",
            "delivery": "\u4ea4\u4ed8\u672c\u5377\u9636\u6bb5\u80dc\u5229\u3001\u5377\u672b\u5f3a\u94a9\u5b50\uff0c\u4ee5\u53ca\u540e\u7eed\u5347\u7ea7\u7a7a\u95f4\u3002",
            "estimate_chapters": "2-3",
            "strands": {"quest": 0.45, "fire": 0.35, "constellation": 0.20},
        },
    ]


def _generate_story_units_split(
    paths,
    cfg: dict[str, Any],
    *,
    volume_no: int,
    volume_text: str,
    fallback_stories: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    generated: list[dict[str, Any]] = []
    llm_count = 0
    llm_cfg = cfg.get("llm", {})
    llm_cap = max(1200, int(llm_cfg.get("max_tokens", 3200)))
    timeout_seconds = max(120, int(llm_cfg.get("timeout_seconds", 180)))
    system = (
        "You are a Chinese web novel story architect. "
        "Return YAML only, no code fences. "
        "Write one concrete story unit at a time."
    )

    for index, fallback_story in enumerate(fallback_stories, start=1):
        prior_units = "\n".join(
            f"- {item.get('id')}: {item.get('title')} | {item.get('goal')}"
            for item in generated[-3:]
        ) or "- none yet"
        user = (
            f"Generate story unit {index} for volume {volume_no:02d}.\n"
            "Return YAML only with top-level key 'story'.\n"
            "The story object must include: "
            "id, title, type, purpose, goal, conflicts, entry_state, exit_state, key_turn, "
            "focus_characters, focus_factions, stakes, delivery, estimate_chapters, strands.\n\n"
            f"Volume outline:\n{_truncate(volume_text, 2600)}\n\n"
            f"Already planned story units:\n{prior_units}\n\n"
            f"Fallback guidance YAML:\n{yaml.safe_dump({'story': fallback_story}, allow_unicode=True, sort_keys=False)}\n"
            "Rules:\n"
            "1) Keep it specific to this exact volume outline.\n"
            "2) Do not reuse placeholder names or vague labels.\n"
            "3) conflicts, focus_characters, and focus_factions must be YAML lists.\n"
            "4) strands must be a YAML mapping with numeric weights.\n"
            "5) Build on prior units instead of repeating the same beat.\n"
        )
        raw = ""
        try:
            raw = _generate_text_block(
                cfg,
                system_prompt=system,
                user_prompt=user,
                max_tokens=min(llm_cap, 1100),
                timeout_seconds=timeout_seconds,
                output_format="yaml",
            )
            data = _safe_yaml_obj(raw)
            story = data.get("story") if isinstance(data, dict) else None
            if not isinstance(story, dict):
                raise RuntimeError("split story generation did not return a story mapping")
            generated.append(_normalize_story_unit(story, fallback_story))
            llm_count += 1
        except Exception as exc:  # noqa: BLE001
            log_lines = [
                f"vol={volume_no}",
                f"story_index={index}",
                f"error: {exc}",
            ]
            if raw:
                log_lines.extend(["", "raw_response:", raw])
            _write_log(paths.logs / "rag", "plan-stories-split-error", "\n".join(log_lines) + "\n")
            generated.append(_normalize_story_unit({}, fallback_story))
    return generated, llm_count


def _normalize_story_unit(raw: Any, fallback_story: dict[str, Any]) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    conflicts = data.get("conflicts") if isinstance(data.get("conflicts"), list) else fallback_story.get("conflicts", [])
    strands = data.get("strands") if isinstance(data.get("strands"), dict) else fallback_story.get("strands", {"quest": 0.6})
    return {
        "id": str(data.get("id") or fallback_story["id"]),
        "title": _as_sentence_text(data.get("title"), fallback=fallback_story["title"]),
        "type": _as_sentence_text(data.get("type"), fallback=fallback_story["type"]),
        "purpose": _as_sentence_text(data.get("purpose"), fallback=fallback_story["purpose"]),
        "goal": _as_sentence_text(data.get("goal"), fallback=fallback_story["goal"]),
        "conflicts": _as_text_list(conflicts, fallback=fallback_story.get("conflicts", [])),
        "entry_state": _as_sentence_text(data.get("entry_state"), fallback=fallback_story["entry_state"]),
        "exit_state": _as_sentence_text(data.get("exit_state"), fallback=fallback_story["exit_state"]),
        "key_turn": _as_sentence_text(data.get("key_turn"), fallback=fallback_story["key_turn"]),
        "focus_characters": _as_text_list(data.get("focus_characters"), fallback=fallback_story.get("focus_characters", [])),
        "focus_factions": _as_text_list(data.get("focus_factions"), fallback=fallback_story.get("focus_factions", [])),
        "stakes": _as_sentence_text(data.get("stakes"), fallback=fallback_story.get("stakes", "如果这一单元失败，主角此前积累的筹码和关系都会受到直接打击。")),
        "delivery": _as_sentence_text(data.get("delivery"), fallback=fallback_story.get("delivery", "交付一段可直接展开章节规划的冲突、结果与角色关系变化。")),
        "estimate_chapters": str(data.get("estimate_chapters") or fallback_story.get("estimate_chapters", "2-3")),
        "strands": strands,
    }


def _contains_placeholder_fragments(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_contains_placeholder_fragments(v) for v in value.values())
    if isinstance(value, list):
        return any(_contains_placeholder_fragments(v) for v in value)
    text = str(value or "").strip()
    if not text:
        return True
    lowered = text.lower()
    if "?" in text:
        return True
    placeholder_tokens = ("placeholder", "todo", "\u5f85\u8865", "\u672a\u5b9a", "\u5f85\u5b9a", "\u89d2\u8272xx", "\u4e3b\u89d2xx")
    return any(marker in lowered for marker in placeholder_tokens)


def _validate_chapter_plan_items(chapters: list[dict[str, Any]]) -> dict[str, Any]:
    issues: list[str] = []
    if not chapters:
        issues.append("no chapters generated")
        return {"passed": False, "fallback_quality_ok": False, "issues": issues}
    for item in chapters:
        for key in ("title", "summary", "done_when", "hook"):
            value = str(item.get(key, "")).strip()
            if not value:
                issues.append(f"chapter {item.get('chapter')} has empty {key}")
            elif _contains_placeholder_fragments(value):
                issues.append(f"chapter {item.get('chapter')} has placeholder {key}")
        scenes = item.get("scenes", []) if isinstance(item.get("scenes"), list) else []
        if len(scenes) < 3:
            issues.append(f"chapter {item.get('chapter')} has fewer than 3 scenes")
        for scene in scenes:
            purpose = str(scene.get("purpose", "")).strip()
            if not purpose:
                issues.append(f"chapter {item.get('chapter')} has empty scene purpose")
                break
            if _contains_placeholder_fragments(purpose):
                issues.append(f"chapter {item.get('chapter')} has placeholder scene purpose")
                break
    return {"passed": not issues, "fallback_quality_ok": not issues, "issues": issues[:20]}


def _chapter_plan_issue_numbers(issues: list[str]) -> list[int]:
    numbers: list[int] = []
    for issue in issues:
        match = re.search(r"chapter\s+(\d+)", str(issue))
        if not match:
            continue
        number = int(match.group(1))
        if number not in numbers:
            numbers.append(number)
    return numbers


def _chapter_plan_snapshot(chapter: dict[str, Any] | None) -> str:
    if not isinstance(chapter, dict):
        return "- none"
    title = str(chapter.get("title", "")).strip()
    summary = str(chapter.get("summary", "")).strip()
    hook = str(chapter.get("hook", "")).strip()
    return f"- chapter {chapter.get('chapter')}: {title}\n  - summary: {summary}\n  - hook: {hook}"


def _repair_single_chapter_plan(
    paths,
    cfg: dict[str, Any],
    *,
    volume_no: int,
    chapter_no: int,
    story: dict[str, Any],
    fallback_chapter: dict[str, Any],
    current_chapter: dict[str, Any],
    previous_chapter: dict[str, Any] | None,
    next_chapter: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not has_llm_backend(cfg):
        return None
    llm_cap = max(1200, int(cfg.get("llm", {}).get("max_tokens", 3200)))
    timeout_seconds = max(120, int(cfg.get("llm", {}).get("timeout_seconds", 180)))
    raw = ""
    try:
        raw = _generate_text_block(
            cfg,
            system_prompt=(
                "You repair one Chinese web novel chapter plan. "
                "Return YAML only with top-level key 'chapter'. "
                "The result must be concrete, internally consistent, and directly writable."
            ),
            user_prompt=(
                f"Repair chapter {chapter_no} for volume {volume_no:02d}.\n"
                "Return YAML only with top-level key 'chapter'.\n"
                "The chapter object must include: chapter, title, story_unit_id, goal, strand, summary, done_when, opening_state, ending_state, hook, focus_characters, focus_conflicts, twist, target_words, style_notes, scenes.\n"
                "Every chapter must contain at least 3 scenes. Every scene must include: id, purpose, must_happen, conflict, target_words, end_state.\n"
                "Do not use placeholders. Keep all text in Chinese.\n\n"
                f"Story unit YAML:\n{yaml.safe_dump({'story': story}, allow_unicode=True, sort_keys=False)}\n"
                f"Fallback chapter YAML:\n{yaml.safe_dump({'chapter': fallback_chapter}, allow_unicode=True, sort_keys=False)}\n"
                f"Current broken chapter YAML:\n{yaml.safe_dump({'chapter': current_chapter}, allow_unicode=True, sort_keys=False)}\n"
                f"Previous chapter:\n{_chapter_plan_snapshot(previous_chapter)}\n"
                f"Next chapter:\n{_chapter_plan_snapshot(next_chapter)}\n"
            ),
            max_tokens=min(llm_cap, 1600),
            timeout_seconds=timeout_seconds,
            output_format="yaml",
        )
        data = _safe_yaml_obj(raw)
        chapter = data.get("chapter") if isinstance(data, dict) else None
        if not isinstance(chapter, dict):
            raise RuntimeError("repair chapter did not return a chapter mapping")
        normalized = _normalize_chapter_plan(chapter, fallback_chapter)
        normalized["chapter"] = chapter_no
        normalized["scenes"] = _normalize_scene_items(
            normalized.get("scenes"),
            chapter_no=chapter_no,
            target_words=int(normalized.get("target_words") or fallback_chapter.get("target_words", 2600)),
            title=str(normalized.get("title", "")),
            summary=str(normalized.get("summary", "")),
            done_when=str(normalized.get("done_when", "")),
            opening_state=str(normalized.get("opening_state", "")),
            ending_state=str(normalized.get("ending_state", "")),
            hook=str(normalized.get("hook", "")),
        )
        return normalized
    except Exception as exc:  # noqa: BLE001
        log_lines = [f"vol={volume_no}", f"chapter={chapter_no}", f"error: {exc}"]
        if raw:
            log_lines.extend(["", "raw_response:", raw])
        _write_log(paths.logs / "rag", "plan-chapters-repair-error", "\n".join(log_lines) + "\n")
        return None


def _repair_invalid_chapter_plans(
    paths,
    cfg: dict[str, Any],
    *,
    volume_no: int,
    normalized: list[dict[str, Any]],
    fallback_chapters: list[dict[str, Any]],
    source_stories: list[dict[str, Any]],
    validation: dict[str, Any],
) -> list[dict[str, Any]]:
    invalid_numbers = _chapter_plan_issue_numbers(validation.get("issues", []))
    if not invalid_numbers:
        return normalized
    story_by_id = {
        str(item.get("id") or "").strip(): dict(item)
        for item in source_stories
        if isinstance(item, dict)
    }
    repaired = [dict(item) for item in normalized]
    for chapter_no in invalid_numbers:
        index = next((idx for idx, item in enumerate(repaired) if int(item.get("chapter", -1)) == chapter_no), None)
        if index is None:
            continue
        current = repaired[index]
        fallback = fallback_chapters[min(index, len(fallback_chapters) - 1)]
        story = story_by_id.get(str(current.get("story_unit_id") or fallback.get("story_unit_id") or "").strip(), {})
        fixed = _repair_single_chapter_plan(
            paths,
            cfg,
            volume_no=volume_no,
            chapter_no=chapter_no,
            story=story,
            fallback_chapter=fallback,
            current_chapter=current,
            previous_chapter=repaired[index - 1] if index > 0 else None,
            next_chapter=repaired[index + 1] if index + 1 < len(repaired) else None,
        )
        if fixed is not None:
            repaired[index] = fixed
    return repaired

_PHASE_LABELS = ["\u8d77\u624b", "\u903c\u538b", "\u53cd\u6253", "\u6297\u62e9", "\u6536\u94a9"]


def _default_chapters_for_story(story: dict[str, Any], *, start_no: int, hero_name: str) -> list[dict[str, Any]]:
    count = _parse_estimate_chapters(story.get("estimate_chapters", 3), default=3)
    count = max(2, min(count, 3))
    focus_characters = _as_text_list(story.get("focus_characters"), fallback=[hero_name])
    default_goal = "本章必须推进当前冲突"
    default_title = "故事单元"
    default_purpose = "推进当前冲突"
    default_problem = "解决眼前危机"
    default_entry = "危险局面"
    default_exit = "新的阶段性状态"
    default_change = "新的变化正在逼近"
    focus_conflicts = _as_text_list(story.get("conflicts"), fallback=[story.get("goal", default_goal)])
    results: list[dict[str, Any]] = []
    for idx in range(count):
        phase_label = _PHASE_LABELS[min(idx, len(_PHASE_LABELS) - 1)]
        is_last = idx == count - 1
        story_title = story.get("title", story.get("id", default_title))
        purpose = story.get("purpose", story.get("goal", default_purpose))
        chapter_goal = story.get("goal", default_problem)
        entry_state_text = story.get("entry_state", default_entry)
        exit_state_text = story.get("exit_state", default_exit)
        key_turn = story.get("key_turn", "新的证据、新的敌意或新的机会会在章末出现。")
        title = f"{story_title}·{phase_label}"
        summary = (
            f"这一章要把“{purpose}”真正落到具体行动上。{hero_name}必须围绕“{chapter_goal}”推进一步，"
            f"从“{entry_state_text}”走到新的局面，并把下一章的压力提前埋下。"
        )
        done_when = f"{hero_name}在本章拿到一个看得见的结果，并让当前冲突进入下一档。"
        opening_state = entry_state_text if idx == 0 else f"{story_title}已经推进到更危险的一步，{hero_name}没有退路。"
        ending_state = exit_state_text if is_last else f"{phase_label}之后，局势比开章时更紧，主角必须马上应对下一步。"
        hook = key_turn if is_last else f"{story.get('key_turn', default_change)}，下一章冲突会立刻升级。"
        goal = f"围绕“{story_title}”的{phase_label}阶段，推动“{chapter_goal}”取得明确进展。"
        twist = story.get("key_turn", "关键人物的立场变化让局势突然升级。")
        scenes = [
            {
                "id": f"s{idx+1:02d}-01",
                "purpose": "开场立压迫、立目标、立本章局势",
                "must_happen": [entry_state_text, f"{hero_name}意识到这一章不能再退"],
                "conflict": focus_conflicts[0] if focus_conflicts else "主角必须先顶住眼前压力",
                "target_words": 700,
                "end_state": "主角做出本章第一步行动决定",
            },
            {
                "id": f"s{idx+1:02d}-02",
                "purpose": "推进正面冲突，把人物、利益和筹码撞在一起",
                "must_happen": focus_conflicts[:2] or [chapter_goal],
                "conflict": focus_conflicts[1] if len(focus_conflicts) > 1 else (focus_conflicts[0] if focus_conflicts else "主角必须把冲突顶上正面"),
                "target_words": 1000,
                "end_state": "局势被推到最危险也最有机会翻盘的位置",
            },
            {
                "id": f"s{idx+1:02d}-03",
                "purpose": "打出结果、落下变化，并在章末挂钩子",
                "must_happen": [done_when, hook],
                "conflict": "主角必须拿到结果，否则前面铺垫全部白费",
                "target_words": 900,
                "end_state": ending_state,
            },
        ]
        results.append({
            "chapter": start_no + idx,
            "title": title,
            "story_unit_id": str(story.get("id", "story-unit")),
            "goal": goal,
            "strand": "quest",
            "summary": summary,
            "done_when": done_when,
            "opening_state": opening_state,
            "ending_state": ending_state,
            "hook": hook,
            "focus_characters": focus_characters,
            "focus_conflicts": focus_conflicts,
            "twist": twist,
            "target_words": 2600,
            "style_notes": "番茄爽文向：语言直接，冲突快进，少抒情，多动作，多结果，章末必须留钩子。",
            "scenes": scenes,
        })
    return results

def _normalize_chapter_plan(raw: Any, fallback_chapter: dict[str, Any]) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    scenes = data.get("scenes") if isinstance(data.get("scenes"), list) and data.get("scenes") else fallback_chapter.get("scenes", [])
    return {
        "chapter": int(data.get("chapter", fallback_chapter["chapter"])),
        "title": _as_sentence_text(data.get("title"), fallback=fallback_chapter["title"]),
        "story_unit_id": str(data.get("story_unit_id") or fallback_chapter["story_unit_id"]),
        "goal": _as_sentence_text(data.get("goal"), fallback=fallback_chapter["goal"]),
        "strand": _as_sentence_text(data.get("strand"), fallback=fallback_chapter.get("strand", "quest")),
        "summary": _as_sentence_text(data.get("summary"), fallback=fallback_chapter["summary"]),
        "done_when": _as_sentence_text(data.get("done_when"), fallback=fallback_chapter["done_when"]),
        "opening_state": _as_sentence_text(data.get("opening_state"), fallback=fallback_chapter["opening_state"]),
        "ending_state": _as_sentence_text(data.get("ending_state"), fallback=fallback_chapter["ending_state"]),
        "hook": _as_sentence_text(data.get("hook"), fallback=fallback_chapter["hook"]),
        "focus_characters": _as_text_list(data.get("focus_characters"), fallback=fallback_chapter.get("focus_characters", [])),
        "focus_conflicts": _as_text_list(data.get("focus_conflicts"), fallback=fallback_chapter.get("focus_conflicts", [])),
        "twist": _as_sentence_text(data.get("twist"), fallback=fallback_chapter.get("twist", "\u5173\u952e\u4eba\u7269\u7684\u7acb\u573a\u53d8\u5316\u8ba9\u5c40\u52bf\u7a81\u7136\u5347\u7ea7\u3002")),
        "target_words": int(data.get("target_words") or fallback_chapter.get("target_words", 2600)),
        "style_notes": _as_sentence_text(data.get("style_notes"), fallback=fallback_chapter.get("style_notes", "保持中文网文叙事节奏，语言直接，事件具体，冲突连续推进，章末必须留钩子。")),
        "scenes": scenes,
    }


def _generate_chapter_plans_split(
    paths,
    cfg: dict[str, Any],
    *,
    volume_no: int,
    stories: list[dict[str, Any]],
    fallback_chapters: list[dict[str, Any]],
    start: int,
) -> tuple[list[dict[str, Any]], int]:
    generated: list[dict[str, Any]] = []
    llm_count = 0
    llm_cfg = cfg.get("llm", {})
    llm_cap = max(1200, int(llm_cfg.get("max_tokens", 3200)))
    timeout_seconds = max(120, int(llm_cfg.get("timeout_seconds", 180)))
    system = (
        "You are a Chinese web novel chapter planner. "
        "Return YAML only, no code fences. "
        "Write one chapter contract at a time, already detailed enough to draft directly."
    )

    for index, fallback_chapter in enumerate(fallback_chapters, start=1):
        story_unit_id = str(fallback_chapter.get("story_unit_id") or "")
        story = next((item for item in stories if str(item.get("id") or "") == story_unit_id), {})
        prior_chapters = "\n".join(
            f"- chapter {item.get('chapter')}: {item.get('title')} | {item.get('done_when')}"
            for item in generated[-3:]
        ) or "- none yet"
        user = (
            f"Generate chapter contract {index} for volume {volume_no:02d}, starting chapter number {start}.\n"
            "Return YAML only with top-level key 'chapter'.\n"
            "The chapter object must include: chapter, title, story_unit_id, goal, strand, summary, done_when, "
            "opening_state, ending_state, hook, focus_characters, focus_conflicts, twist, target_words, style_notes, scenes.\n"
            "Every chapter must contain at least 3 scenes. Every scene must include: id, purpose, must_happen, conflict, target_words, end_state.\n\n"
            f"Story unit YAML:\n{yaml.safe_dump({'story': story or {'id': story_unit_id}}, allow_unicode=True, sort_keys=False)}\n"
            f"Fallback chapter YAML:\n{yaml.safe_dump({'chapter': fallback_chapter}, allow_unicode=True, sort_keys=False)}\n"
            f"Already planned chapter briefs:\n{prior_chapters}\n"
            "Rules:\n"
            "1) Build directly from the provided story unit.\n"
            "2) Keep all text in Chinese.\n"
            "3) Do not use placeholders or vague filler.\n"
            "4) Scenes must be executable and sequential.\n"
            "5) The hook must create pressure for the next chapter.\n"
        )
        raw = ""
        try:
            raw = _generate_text_block(
                cfg,
                system_prompt=system,
                user_prompt=user,
                max_tokens=min(llm_cap, 1200),
                timeout_seconds=timeout_seconds,
                output_format="yaml",
            )
            data = _safe_yaml_obj(raw)
            chapter = data.get("chapter") if isinstance(data, dict) else None
            if not isinstance(chapter, dict):
                raise RuntimeError("split chapter generation did not return a chapter mapping")
            normalized = _normalize_chapter_plan(chapter, fallback_chapter)
            normalized["chapter"] = start + index - 1
            normalized["scenes"] = _normalize_scene_items(
                normalized.get("scenes"),
                chapter_no=normalized["chapter"],
                target_words=int(normalized.get("target_words") or fallback_chapter.get("target_words", 2600)),
                title=str(normalized.get("title", "")),
                summary=str(normalized.get("summary", "")),
                done_when=str(normalized.get("done_when", "")),
                opening_state=str(normalized.get("opening_state", "")),
                ending_state=str(normalized.get("ending_state", "")),
                hook=str(normalized.get("hook", "")),
            )
            generated.append(normalized)
            llm_count += 1
        except Exception as exc:  # noqa: BLE001
            log_lines = [
                f"vol={volume_no}",
                f"chapter_index={index}",
                f"error: {exc}",
            ]
            if raw:
                log_lines.extend(["", "raw_response:", raw])
            _write_log(paths.logs / "rag", "plan-chapters-split-error", "\n".join(log_lines) + "\n")
            normalized = _normalize_chapter_plan({}, fallback_chapter)
            normalized["chapter"] = start + index - 1
            normalized["scenes"] = _normalize_scene_items(
                normalized.get("scenes"),
                chapter_no=normalized["chapter"],
                target_words=int(normalized.get("target_words") or fallback_chapter.get("target_words", 2600)),
                title=str(normalized.get("title", "")),
                summary=str(normalized.get("summary", "")),
                done_when=str(normalized.get("done_when", "")),
                opening_state=str(normalized.get("opening_state", "")),
                ending_state=str(normalized.get("ending_state", "")),
                hook=str(normalized.get("hook", "")),
            )
            generated.append(normalized)
    return generated, llm_count


def _handle_plan_stories(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    volumes = _parse_range(args.range)
    blocked = False
    for volume_no in volumes:
        stories_file = paths.outline / f"volume-{volume_no:02d}-stories.yml"
        if (not args.overwrite) and _load_yaml(stories_file).get("stories"):
            continue
        volume_file = paths.outline / f"volume-{volume_no:02d}.md"
        volume_text = _read_text(volume_file)
        if not _has_substantive_outline(volume_text):
            message = f"volume-{volume_no:02d}.md is empty or placeholder"
            if not args.allow_fallback:
                print(f"plan stories blocked: {message}. Use --allow-fallback to continue.", file=sys.stderr)
                blocked = True
                continue
            print(f"plan stories warning: {message}; using fallback generation")

        fallback_stories = _default_story_units(paths, volume_no)
        stories: list[dict[str, Any]] = []
        llm_used = False
        fallback_used = True
        if has_llm_backend(cfg) and _has_substantive_outline(volume_text):
            raw = ""
            try:
                system = (
                    "You are a Chinese web novel story architect. Return YAML only. "
                    "Use concrete, publishable planning language rather than placeholders."
                )
                user = (
                    f"Generate story units for volume {volume_no:02d} in YAML.\n"
                    "Return a top-level key 'stories'. Each story item must include: "
                    "id, title, type, purpose, goal, conflicts, entry_state, exit_state, key_turn, focus_characters, focus_factions, stakes, delivery, estimate_chapters, strands.\n\n"
                    f"Volume outline:\n{_truncate(volume_text, 2200)}"
                )
                raw = _generate_text_block(
                    cfg,
                    system_prompt=system,
                    user_prompt=user,
                    max_tokens=2600,
                    timeout_seconds=max(120, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
                    output_format="yaml",
                )
                data = _safe_yaml_obj(raw)
                if isinstance(data, dict) and isinstance(data.get("stories"), list):
                    stories = data["stories"]
                    llm_used = True
                    fallback_used = False
            except Exception as exc:  # noqa: BLE001
                log_lines = [f"vol={volume_no}", f"error: {exc}"]
                if raw:
                    log_lines.extend(["", "raw_response:", raw])
                _write_log(paths.logs / "rag", "plan-stories-llm-error", "\n".join(log_lines) + "\n")

            if not stories:
                split_stories, llm_count = _generate_story_units_split(
                    paths,
                    cfg,
                    volume_no=volume_no,
                    volume_text=volume_text,
                    fallback_stories=fallback_stories,
                )
                if llm_count:
                    stories = split_stories
                    llm_used = True
                    fallback_used = llm_count < len(fallback_stories)

        normalized = []
        source = stories if stories else fallback_stories
        for idx, item in enumerate(source):
            fallback_story = fallback_stories[min(idx, len(fallback_stories) - 1)]
            normalized.append(_normalize_story_unit(item, fallback_story))
        if stories and not fallback_used:
            fallback_used = False
        elif not stories:
            fallback_used = True

        _dump_yaml(stories_file, {"stories": normalized})
        print(f"plan stories volume {volume_no:02d}: llm_used={llm_used} fallback_used={fallback_used} stories={len(normalized)}")
    print(f"generated story units for volumes: {args.range}")
    return 1 if blocked else 0


def _handle_plan_chapters(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    volumes = _parse_range(args.range)
    names = _story_character_names(paths)
    for volume_no in volumes:
        stories = _load_yaml(paths.outline / f"volume-{volume_no:02d}-stories.yml").get("stories", [])
        if not stories:
            print(f"skip volume {volume_no:02d}: missing stories", file=sys.stderr)
            continue
        chapters_file = paths.outline / f"volume-{volume_no:02d}-chapters.yml"
        if (not args.overwrite) and _load_yaml(chapters_file).get("chapters"):
            continue

        start = _chapter_plan_start_for_volume(paths, volume_no)
        llm_used = False
        fallback_used = True
        chapters: list[dict[str, Any]] = []

        fallback_chapters: list[dict[str, Any]] = []
        seq = start
        source_stories = list(stories)
        for story in source_stories:
            generated = _default_chapters_for_story(story, start_no=seq, hero_name=names["hero"])
            fallback_chapters.extend(generated)
            seq += len(generated)
        expected_story_ids = [str(item.get("id") or "").strip() for item in source_stories if isinstance(item, dict)]

        if has_llm_backend(cfg):
            raw = ""
            try:
                system = "You are a Chinese web novel chapter planner. Return YAML only. Every chapter must already be detailed enough to be written directly."
                user = (
                    f"Generate chapter contracts for volume {volume_no:02d} in YAML, starting chapter number {start}.\n"
                    "Return a top-level key 'chapters'. Every chapter item must include: chapter, title, story_unit_id, goal, strand, summary, done_when, opening_state, ending_state, hook, focus_characters, focus_conflicts, twist, target_words, style_notes, scenes.\n"
                    "Every chapter must contain at least 3 scenes. Every scene must include: id, purpose, must_happen, conflict, target_words, end_state.\n"
                    "Write in a concrete web novel planning style. Avoid placeholders and avoid vague phrases that do not point to a specific event, pressure, or action.\n\n"
                    f"stories:\n{yaml.safe_dump({'stories': stories}, allow_unicode=True, sort_keys=False)}"
                )
                raw = _generate_text_block(
                    cfg,
                    system_prompt=system,
                    user_prompt=user,
                    max_tokens=3200,
                    timeout_seconds=max(120, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
                    output_format="yaml",
                )
                data = _safe_yaml_obj(raw)
                if isinstance(data, dict) and isinstance(data.get("chapters"), list):
                    candidate_chapters = data["chapters"]
                    if _chapter_plan_has_sufficient_coverage(
                        candidate_chapters,
                        expected_story_ids=expected_story_ids,
                        expected_min_count=len(fallback_chapters),
                    ):
                        chapters = candidate_chapters
                        llm_used = True
                        fallback_used = False
            except Exception as exc:  # noqa: BLE001
                log_lines = [f"vol={volume_no}", f"error: {exc}"]
                if raw:
                    log_lines.extend(["", "raw_response:", raw])
                _write_log(paths.logs / "rag", "plan-chapters-llm-error", "\n".join(log_lines) + "\n")

        if has_llm_backend(cfg) and not chapters:
            split_chapters, llm_count = _generate_chapter_plans_split(
                paths,
                cfg,
                volume_no=volume_no,
                stories=source_stories,
                fallback_chapters=fallback_chapters,
                start=start,
            )
            if llm_count:
                chapters = split_chapters
                llm_used = True
                fallback_used = llm_count < len(fallback_chapters)

        source = chapters if chapters else fallback_chapters
        normalized: list[dict[str, Any]] = []
        seq = start
        for idx, item in enumerate(source):
            fallback_chapter = fallback_chapters[min(idx, len(fallback_chapters) - 1)]
            normalized_item = _normalize_chapter_plan(item, fallback_chapter)
            normalized_item["chapter"] = seq
            normalized_item["scenes"] = _normalize_scene_items(
                normalized_item.get("scenes"),
                chapter_no=seq,
                target_words=int(normalized_item.get("target_words") or fallback_chapter.get("target_words", 2600)),
                title=str(normalized_item.get("title", "")),
                summary=str(normalized_item.get("summary", "")),
                done_when=str(normalized_item.get("done_when", "")),
                opening_state=str(normalized_item.get("opening_state", "")),
                ending_state=str(normalized_item.get("ending_state", "")),
                hook=str(normalized_item.get("hook", "")),
            )
            normalized.append(normalized_item)
            seq += 1

        if not chapters:
            fallback_used = True

        validation = _validate_chapter_plan_items(normalized)
        if (not validation["passed"]) and has_llm_backend(cfg):
            repaired = _repair_invalid_chapter_plans(
                paths,
                cfg,
                volume_no=volume_no,
                normalized=normalized,
                fallback_chapters=fallback_chapters,
                source_stories=source_stories,
                validation=validation,
            )
            repaired_validation = _validate_chapter_plan_items(repaired)
            if repaired_validation["passed"]:
                normalized = repaired
                validation = repaired_validation
            else:
                normalized = repaired
                validation = repaired_validation
        if not validation["passed"]:
            _write_log(paths.logs / "write", f"plan-chapters-invalid-{volume_no:02d}", "\n".join(validation["issues"]) + "\n")
            for issue in validation["issues"][:8]:
                print(f"- {issue}", file=sys.stderr)
            print(
                f"plan chapters volume {volume_no:02d}: FAIL llm_used={llm_used} fallback_used={fallback_used} "
                f"chapter_count={len(normalized)} source_story_units={min(len(stories), 4)} validation_passed=False fallback_quality_ok=False",
                file=sys.stderr,
            )
            return 1

        _dump_yaml(chapters_file, {"chapters": normalized})
        print(
            f"plan chapters volume {volume_no:02d}: llm_used={llm_used} fallback_used={fallback_used} "
            f"chapter_count={len(normalized)} source_story_units={min(len(stories), 4)} validation_passed=True fallback_quality_ok=True"
        )

    print(f"generated chapter beats for volumes: {args.range}")
    return 0

def _handle_plan_backfill(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    volumes = _parse_range(args.range)
    target_words = int(cfg.get("project", {}).get("chapter", {}).get("target_words", 2500))
    updated_count = 0
    scanned_count = 0

    for volume_no in volumes:
        chapters_file = paths.outline / f"volume-{volume_no:02d}-chapters.yml"
        data = _load_yaml(chapters_file)
        chapters = data.get("chapters", [])
        if not isinstance(chapters, list) or not chapters:
            continue

        changed = False
        normalized: list[dict[str, Any]] = []
        for raw_item in chapters:
            if not isinstance(raw_item, dict):
                continue
            scanned_count += 1
            item = dict(raw_item)
            chapter_no = int(item.get("chapter", -1))
            if chapter_no < 0:
                normalized.append(item)
                continue

            need_brief = args.overwrite or (not all(str(item.get(key, "")).strip() for key in ("summary", "done_when", "opening_state", "ending_state", "hook")))
            if need_brief:
                enriched = _generate_chapter_brief(paths, cfg, chapter_no, volume_no, item)
                for key, value in enriched.items():
                    if args.overwrite or (not str(item.get(key, "")).strip()):
                        item[key] = value
                changed = True

            need_scenes = args.overwrite or (not isinstance(item.get("scenes"), list) or (not item.get("scenes")))
            if need_scenes:
                scenes = _generate_chapter_scenes(paths, cfg, chapter_no, volume_no, item, target_words=target_words)
                item["scenes"] = scenes
                changed = True

            normalized.append(item)

        if changed:
            _dump_yaml(chapters_file, {"chapters": normalized})
            updated_count += 1

    _sync_files_to_index(paths)
    print(f"backfill completed: volumes_updated={updated_count}, chapters_scanned={scanned_count}")
    print(f"- llm_backend_available: {has_llm_backend(cfg)}")
    print(f"- fallback_possible: {not has_llm_backend(cfg)}")
    return 0


def _extract_state_delta_from_chapter(paths, cfg: dict[str, Any], chapter_no: int, chapter_text: str) -> dict[str, Any] | None:
    if not has_llm_backend(cfg):
        _write_log(paths.logs / "write", f"state-delta-skip-{chapter_no:04d}", "llm backend unavailable\n")
        return None

    current_state = _load_state(paths.state_file)
    system = (
        "You extract structured novel state deltas. Return JSON only with keys: "
        "characters, factions, cheats, timeline, chapter_facts. Include only new facts or changed facts from this chapter."
    )
    schema_hint = (
        "{\n"
        '  "characters": [{"id": "existing-or-new", "name": "", "current_status": "", "goal": "", "faction": "", "relations": [{"target": "", "type": "", "note": ""}], "skills": [""]}],\n'
        '  "factions": [{"name": "", "status": "", "goal": "", "note": ""}],\n'
        '  "cheats": [{"id": "existing-or-new", "name": "", "owner": "", "current_use": "", "rules": [""] , "cost": ""}],\n'
        f'  "timeline": [{{"id": "optional", "chapter": {chapter_no}, "summary": "", "type": "", "actors": [""] , "impact": "", "location": ""}}]\n'
        "}"
    )
    user = (
        f"Chapter number: {chapter_no}\n\n"
        "Current runtime state JSON:\n"
        f"{_truncate(json.dumps(current_state, ensure_ascii=False, indent=2), 5000)}\n\n"
        "New chapter text:\n"
        f"{_truncate(chapter_text, 7000)}\n\n"
        "Return JSON with this shape:\n"
        f"{schema_hint}\n\n"
        "Rules:\n"
        "1) Do not repeat unchanged records.\n"
        "2) timeline must contain 1-4 major events from this chapter.\n"
        "3) Keep ids stable when possible.\n"
        "4) If nothing changed for a section, return an empty list for that section.\n"
    )
    try:
        llm_cap = max(1200, int(cfg.get("llm", {}).get("max_tokens", 3200)))
        raw = generate_text(
            cfg,
            system_prompt=system,
            user_prompt=user,
            max_tokens=min(llm_cap, 2600),
            timeout_seconds=max(120, int(cfg.get("llm", {}).get("timeout_seconds", 180))),
        )
        data = _parse_llm_json_object(raw)
        if not isinstance(data, dict):
            raise RuntimeError("state delta parse failed: not dict")
        delta = {
            "characters": data.get("characters", []),
            "factions": data.get("factions", []),
            "cheats": data.get("cheats", []),
            "timeline": data.get("timeline", []),
            "chapter_facts": data.get("chapter_facts", []),
        }
        for key in delta:
            if not isinstance(delta[key], list):
                delta[key] = []
        return delta
    except Exception as exc:  # noqa: BLE001
        _write_log(paths.logs / "write", f"state-delta-error-{chapter_no:04d}", f"{exc}\n")
        return None


def _apply_state_delta_from_chapter(paths, cfg: dict[str, Any], chapter_no: int, chapter_text: str) -> bool:
    delta = _extract_state_delta_from_chapter(paths, cfg, chapter_no, chapter_text)
    if delta is None:
        return False

    state = _merge_state(_load_state(paths.state_file), delta, chapter_no=chapter_no)
    _save_state(paths, state)
    _write_log(
        paths.logs / "write",
        f"state-delta-{chapter_no:04d}",
        json.dumps(delta, ensure_ascii=False, indent=2) + "\n",
    )
    _write_log(paths.logs / "write", f"setting-auto-update-{chapter_no:04d}", "state updated\n")
    return True


def _handle_write(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    chapter_nos = _parse_range(args.range)
    written: list[int] = []
    failed: list[int] = []

    for chapter_no in chapter_nos:
        try:
            volume_no, chapter_plan = _find_volume_for_chapter(paths, chapter_no)
            if not isinstance(chapter_plan, dict):
                raise RuntimeError(_missing_chapter_plan_message(paths, chapter_no))
            output = paths.chapters / _chapter_filename(chapter_no)
            if bool(getattr(args, "skip_existing", False)) and output.exists():
                old_text = _read_text(output)
                if old_text.strip() and (not _is_placeholder_markdown(old_text)):
                    print(f"write chapter {chapter_no:04d}: SKIP existing")
                    continue
            content, meta = _generate_chapter_content(paths, cfg, chapter_no, chapter_plan, fast=args.fast, minimal=args.minimal, no_rag=args.no_rag)
            if has_llm_backend(cfg) and (not meta.get("llm_used", False)) and (not args.no_rag):
                retry_content, retry_meta = _generate_chapter_content(paths, cfg, chapter_no, chapter_plan, fast=args.fast, minimal=args.minimal, no_rag=True)
                if retry_meta.get("llm_used", False):
                    content, meta = retry_content, retry_meta

            if has_llm_backend(cfg) and (not meta.get("llm_used", False)):
                failed.append(chapter_no)
                _write_log(
                    paths.logs / "write",
                    f"write-{chapter_no:04d}-error",
                    "llm generation failed after retries; chapter not written\n",
                )
                print(f"write chapter {chapter_no:04d}: FAIL llm_used=False fallback_used={meta.get('fallback_used', False)}")
                continue

            completion = meta.get("completion")
            completion_passed = bool(isinstance(completion, dict) and completion.get("passed", False))
            if has_llm_backend(cfg) and isinstance(completion, dict) and (not completion_passed):
                best_content = content
                best_meta = meta
                best_completion = completion
                best_score = _completion_score(completion)
                if not args.no_rag:
                    retry_content, retry_meta = _generate_chapter_content(
                        paths,
                        cfg,
                        chapter_no,
                        chapter_plan,
                        fast=args.fast,
                        minimal=args.minimal,
                        no_rag=True,
                    )
                    retry_completion = retry_meta.get("completion")
                    retry_score = _completion_score(retry_completion) if isinstance(retry_completion, dict) else -1
                    if retry_score > best_score:
                        best_content = retry_content
                        best_meta = retry_meta
                        best_completion = retry_completion if isinstance(retry_completion, dict) else retry_completion
                        best_score = retry_score
                if isinstance(best_completion, dict) and (not bool(best_completion.get("passed", False))):
                    repaired = _repair_failed_chapter_completion(
                        paths,
                        cfg,
                        chapter_no=chapter_no,
                        chapter_plan=chapter_plan,
                        content=best_content,
                        report=best_completion,
                        no_rag=bool(best_meta.get("rag_used") is False),
                    )
                    if repaired:
                        repaired_content, repaired_completion = repaired
                        repaired_score = _completion_score(repaired_completion)
                        if repaired_score > best_score:
                            best_content = repaired_content
                            best_completion = repaired_completion
                            best_meta = dict(best_meta)
                            best_meta["completion"] = repaired_completion
                            best_meta["completion_repair_used"] = True
                            best_score = repaired_score
                content = best_content
                meta = best_meta
                completion = best_completion
                completion_passed = bool(isinstance(completion, dict) and completion.get("passed", False))
            if isinstance(completion, dict) and (not completion_passed):
                failure_lines = _completion_failure_reasons(completion)
                _write_log(
                    paths.logs / "write",
                    f"completion-check-{chapter_no:04d}",
                    json.dumps(
                        {
                            "report": completion,
                            "reasons": failure_lines,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                )
                failed.append(chapter_no)
                print(
                    f"write chapter {chapter_no:04d}: FAIL completion_passed=False truncated={bool(completion.get('truncated', False))}",
                    file=sys.stderr,
                )
                for line in failure_lines[:4]:
                    print(f"- {line}", file=sys.stderr)
                continue
            if not args.dry_run:
                output.write_text(content, encoding="utf-8")
                upsert_document(paths.index_file, path=str(output.relative_to(paths.root)), kind="chapter", content=content)
                if meta.get("llm_used", False) and (not _is_placeholder_markdown(content)):
                    _apply_state_delta_from_chapter(paths, cfg, chapter_no, content)
                    _sync_files_to_index(paths)
                written.append(chapter_no)
            _write_log(
                paths.logs / "write",
                f"write-{chapter_no:04d}",
                f"- chapter: {chapter_no}\n- volume: {volume_no:02d}\n- dry_run: {args.dry_run}\n- timestamp: {now_iso()}\n- meta: {json.dumps(meta, ensure_ascii=False)}\n",
            )
            print(
                f"write chapter {chapter_no:04d}: "
                f"llm_used={meta.get('llm_used', False)} "
                f"rag_used={meta.get('rag_used', False)} "
                f"completion_passed={completion_passed} "
                f"fallback_used={meta.get('fallback_used', False)}"
            )
        except Exception as exc:  # noqa: BLE001
            failed.append(chapter_no)
            _write_log(paths.logs / "write", f"write-{chapter_no:04d}-error", f"{exc}\n")
            print(f"write chapter {chapter_no:04d}: FAIL {exc}")

    if args.dry_run:
        print("dry-run completed")
    else:
        print(f"written chapters: {written}")
    if failed:
        print(f"failed chapters: {failed}", file=sys.stderr)
        return 1
    return 0

def _handle_autopilot(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    ap = cfg.get("project", {}).get("autopilot", {})
    target_chapters = int(args.target_chapters or ap.get("target_chapters", 120))
    target_words = int(args.target_words or ap.get("target_words", 300000))
    batch_size = int(args.batch_size or ap.get("batch_size", 2))
    max_rounds = int(args.max_rounds or ap.get("max_rounds", 200))

    _handle_setting_sync(argparse.Namespace())

    round_no = 0
    while round_no < max_rounds:
        nums = _existing_chapter_numbers(paths.chapters)
        words = _count_current_words(paths.chapters)
        if len(nums) >= target_chapters and words >= target_words:
            break
        start = (max(nums) + 1) if nums else 1
        end = start + batch_size - 1
        print(f"[autopilot] round={round_no+1}, write {start}-{end}")
        rc = _handle_write(argparse.Namespace(range=f"{start}-{end}", fast=False, minimal=False, dry_run=False, no_rag=False))
        if rc != 0:
            return rc
        if args.with_review:
            _handle_review(argparse.Namespace(range=f"{start}-{end}", focus=None))
        round_no += 1

    nums = _existing_chapter_numbers(paths.chapters)
    words = _count_current_words(paths.chapters)
    print(f"autopilot done: chapters={len(nums)}, words={words}, rounds={round_no}")
    return 0


def _handle_validate_setting(args: argparse.Namespace) -> int:  # noqa: ARG001
    paths = detect_project_root()
    errors: list[str] = []
    for fp in _iter_setting_files(paths):
        if not fp.exists() or _read_text(fp).strip() == "":
            errors.append(f"empty/missing: {fp.name}")
    if not _load_yaml(paths.setting / "characters.yml").get("characters"):
        errors.append("characters.yml has no characters")
    if not _load_yaml(paths.setting / "cheats.yml").get("cheats"):
        errors.append("cheats.yml has no cheats")
    if errors:
        print("validate setting: FAILED", file=sys.stderr)
        for e in errors:
            print(f"- {e}", file=sys.stderr)
        return 1
    print("validate setting: OK")
    return 0


def _handle_validate_outline(args: argparse.Namespace) -> int:  # noqa: ARG001
    paths = detect_project_root()
    issues: list[str] = []
    volume_files = sorted(paths.outline.glob("volume-*.md"))
    if not volume_files:
        issues.append("no volume markdown files")
    for vf in volume_files:
        m = re.search(r"volume-(\d+)\.md", vf.name)
        if not m:
            continue
        vol = int(m.group(1))
        if not (paths.outline / f"volume-{vol:02d}-stories.yml").exists():
            issues.append(f"missing volume-{vol:02d}-stories.yml")
        if not (paths.outline / f"volume-{vol:02d}-chapters.yml").exists():
            issues.append(f"missing volume-{vol:02d}-chapters.yml")
    if issues:
        print("validate outline: FAILED", file=sys.stderr)
        for item in issues:
            print(f"- {item}", file=sys.stderr)
        return 1
    print("validate outline: OK")
    return 0


def _handle_validate_consistency(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    chapter_nos = _parse_range(args.range)
    missing = [c for c in chapter_nos if not (paths.chapters / _chapter_filename(c)).exists()]
    if missing:
        print(f"validate consistency: FAILED (missing chapters: {missing})", file=sys.stderr)
        return 1
    print("validate consistency: OK")
    return 0


def _handle_review(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    chapter_nos = _parse_range(args.range)
    lines = ["# Review Report", "", f"- range: {args.range}", f"- focus: {args.focus or 'all'}", f"- generated_at: {now_iso()}", "", "| chapter | score | note |", "|---|---:|---|"]
    for chapter_no in chapter_nos:
        text = _read_text(paths.chapters / _chapter_filename(chapter_no))
        if not text:
            lines.append(f"| {chapter_no} | 0 | missing chapter |")
            continue
        score = min(100, max(40, int(len(text) / 80) + int((text.count(chr(10)) + 1) / 4)))
        note = "ok" if score >= 60 else "thin content"
        lines.append(f"| {chapter_no} | {score} | {note} |")
    out = _write_log(paths.logs / "review", "review", "\n".join(lines) + "\n")
    print(f"review report: {out}")
    return 0


def _handle_polish_txt(args: argparse.Namespace) -> int:
    source_dir, output_dir, cfg = _resolve_polish_txt_paths(Path(args.path))
    md_files = sorted(source_dir.glob("*.md"))
    if not md_files:
        print(f"polish-txt: no markdown chapters found in {source_dir}", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    llm_used_any = False
    total = len(md_files)
    for index, md_file in enumerate(md_files, start=1):
        print(f"polish-txt [{index}/{total}]: {md_file.name}")
        source = _read_text(md_file)
        try:
            polished, llm_used = _polish_text_to_txt(cfg, source)
        except Exception as exc:  # noqa: BLE001
            polished = _strip_markdown_to_plain_text(source)
            llm_used = False
            print(f"polish-txt [{index}/{total}]: fallback to plain txt for {md_file.name} ({exc})")
        llm_used_any = llm_used_any or llm_used
        out_file = output_dir / f"{md_file.stem}.txt"
        out_file.write_text(polished, encoding="utf-8")
        written.append(out_file.name)
    print(
        f"polish-txt completed: source={source_dir} output={output_dir} "
        f"files={len(written)} llm_used={llm_used_any}"
    )
    return 0

def _handle_query(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    docs = _retrieve_rag_candidates(paths, cfg, args.question, top_k=max(1, args.top_k))
    if not docs:
        print("no results")
        return 0
    if args.raw:
        print(json.dumps(docs, ensure_ascii=False, indent=2))
        return 0
    if has_llm_backend(cfg):
        context = "\n\n".join(f"[{i}] {d['path']} ({d['kind']})\n{_truncate(d['content'], 900)}" for i, d in enumerate(docs, start=1))
        system = "You are a novel-project knowledge base assistant. Answer only from the provided context."
        user = (
            f"Question: {args.question}\n\n"
            f"Retrieved context:\n{context}\n\n"
            "Give a concise, structured answer. After each point, cite the source path."
        )
        try:
            print(generate_text(cfg, system_prompt=system, user_prompt=user, max_tokens=1600))
            return 0
        except Exception as exc:  # noqa: BLE001
            _write_log(paths.logs / "rag", "query-llm-error", f"{exc}\n")
    for idx, item in enumerate(docs, start=1):
        snippet = item["content"].replace("\n", " ").strip()[:180]
        print(f"[{idx}] {item['path']} ({item['kind']}) score={item.get('_score', 0):.3f}")
        print(f"    {snippet}")
    return 0


def _handle_resume(args: argparse.Namespace) -> int:  # noqa: ARG001
    paths = detect_project_root()
    logs = sorted((paths.logs / "write").glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not logs:
        print("no unfinished task found")
        return 0
    latest = logs[0]
    print(f"last write log: {latest}")
    print(_read_text(latest))
    return 0


def _handle_dashboard(args: argparse.Namespace) -> int:  # noqa: ARG001
    detect_project_root()
    print("dashboard is reserved but not implemented yet.", file=sys.stderr)
    return 1


def _collect_files_for_rebuild(paths, chapter_nos: list[int] | str) -> list[Path]:
    if chapter_nos == "all":
        return sorted(paths.chapters.glob("*.md"))
    return [paths.chapters / _chapter_filename(no) for no in chapter_nos]


def _handle_rag_rebuild(args: argparse.Namespace) -> int:
    paths = detect_project_root()
    target = _parse_range(args.range, allow_all=True)
    _sync_files_to_index(paths)
    rebuilt = 0
    for fp in _collect_files_for_rebuild(paths, target):
        if not fp.exists():
            continue
        upsert_document(paths.index_file, path=str(fp.relative_to(paths.root)), kind="chapter", content=_read_text(fp))
        rebuilt += 1
    meta = {}
    if paths.rag_meta_file.exists():
        try:
            meta = json.loads(paths.rag_meta_file.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            meta = {}
    meta["last_rebuild_at"] = now_iso()
    paths.rag_meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"rag rebuild completed, chapters indexed: {rebuilt}")
    if not has_embedding_backend(load_config(paths.config_file)):
        print("- mode: lexical-only (embedding disabled)")
    return 0


def _handle_rag_stats(args: argparse.Namespace) -> int:  # noqa: ARG001
    paths = detect_project_root()
    cfg = load_config(paths.config_file)
    stats = index_stats(paths.index_file)
    stats["llm_backend"] = has_llm_backend(cfg)
    stats["embedding_backend"] = has_embedding_backend(cfg)
    stats["rerank_backend"] = has_rerank_backend(cfg)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if not stats["embedding_backend"]:
        print("rag stats note: embedding backend disabled, lexical retrieval only")
    if not stats["rerank_backend"]:
        print("rag stats note: rerank backend disabled, simpler ranking only")
    return 0


def _handle_rag_gc(args: argparse.Namespace) -> int:  # noqa: ARG001
    paths = detect_project_root()
    removed = delete_missing_documents(paths.index_file, paths.root)
    print(f"rag gc removed entries: {removed}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 1
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())







