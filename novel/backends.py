from __future__ import annotations

import json
import math
import time
from typing import Any
from urllib import error, parse, request


def _strip_outer_quotes(text: str) -> str:
    s = (text or "").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
        s = s[1:-1].strip()
    return s


def _sanitize_url_input(text: str) -> str:
    # Defensive cleanup for common copy-paste errors in config values.
    cleaned = _strip_outer_quotes(text).replace('\\"', "").replace('\\\"', "")
    return cleaned.replace('"', "").replace("'", "").strip()


def _validate_http_url(url: str) -> str:
    parsed = parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise RuntimeError(f"Invalid backend URL: {url!r}")
    return url


def _join_url(base_url: str, endpoint: str) -> str:
    base = _sanitize_url_input(base_url).rstrip("/")
    ep = _sanitize_url_input(endpoint)
    if not ep:
        return _validate_http_url(base)
    if ep.startswith("http://") or ep.startswith("https://"):
        return _validate_http_url(ep)
    if not ep.startswith("/"):
        ep = "/" + ep
    return _validate_http_url(base + ep)




def _is_retryable_http_status(code: int) -> bool:
    return code in {408, 409, 425, 429, 500, 502, 503, 504}

def _is_transient_network_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    transient_flags = [
        "timed out",
        "timeout",
        "connection reset",
        "connection aborted",
        "temporarily unavailable",
        "tls",
        "ssl",
        "eof",
    ]
    return any(flag in msg for flag in transient_flags)


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str,
    timeout: int,
    retries: int,
    retry_backoff_seconds: float,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    attempts = max(1, int(retries) + 1)
    last_exc: Exception | None = None

    for attempt in range(1, attempts + 1):
        req = request.Request(url=url, data=data, headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            last_exc = RuntimeError(f"HTTP {exc.code} calling {url}: {detail}")
            if attempt >= attempts or not _is_retryable_http_status(exc.code):
                raise last_exc from exc
        except error.URLError as exc:
            last_exc = exc
            if attempt >= attempts or not _is_transient_network_error(exc):
                raise RuntimeError(f"Network error calling {url}: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= attempts or not _is_transient_network_error(exc):
                raise RuntimeError(f"Unexpected network error calling {url}: {exc}") from exc

        delay = max(0.0, float(retry_backoff_seconds)) * attempt
        time.sleep(min(delay, 8.0))

    raise RuntimeError(f"Network error calling {url}: {last_exc}")


def has_llm_backend(cfg: dict[str, Any]) -> bool:
    llm = cfg.get("llm", {})
    return bool(llm.get("base_url") and llm.get("model"))


def has_embedding_backend(cfg: dict[str, Any]) -> bool:
    emb = cfg.get("embedding", {})
    return bool(emb.get("base_url") and emb.get("model"))


def has_rerank_backend(cfg: dict[str, Any]) -> bool:
    rerank = cfg.get("rerank", {})
    return bool(rerank.get("base_url") and rerank.get("model"))


def generate_text(
    cfg: dict[str, Any],
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int | None = None,
    temperature: float | None = None,
    timeout_seconds: int | None = None,
) -> str:
    llm = cfg.get("llm", {})
    if not has_llm_backend(cfg):
        raise RuntimeError("LLM backend is not configured")

    url = _join_url(llm.get("base_url", ""), llm.get("endpoint", "/chat/completions"))
    payload = {
        "model": llm.get("model"),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(temperature if temperature is not None else llm.get("temperature", 0.8)),
        "max_tokens": int(max_tokens if max_tokens is not None else llm.get("max_tokens", 2200)),
    }
    response = _post_json(
        url,
        payload,
        api_key=llm.get("api_key", ""),
        timeout=int(timeout_seconds if timeout_seconds is not None else llm.get("timeout_seconds", 60)),
        retries=int(llm.get("retries", 2)),
        retry_backoff_seconds=float(llm.get("retry_backoff_seconds", 1.0)),
    )

    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message", {})
        content = msg.get("content", "")
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "\n".join(p for p in parts if p).strip()
        content_text = str(content).strip()
        if not content_text:
            raise RuntimeError("LLM returned empty content")
        return content_text

    if isinstance(response.get("output_text"), str):
        content_text = response["output_text"].strip()
        if not content_text:
            raise RuntimeError("LLM returned empty output_text")
        return content_text

    output = response.get("output")
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            for c in item.get("content", []):
                if isinstance(c, dict) and c.get("type") == "output_text":
                    parts.append(str(c.get("text", "")))
        if parts:
            return "\n".join(parts).strip()

    raise RuntimeError(f"Unsupported LLM response format: {response}")


def embed_texts(cfg: dict[str, Any], texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if not has_embedding_backend(cfg):
        raise RuntimeError("Embedding backend is not configured")

    emb = cfg.get("embedding", {})
    url = _join_url(emb.get("base_url", ""), emb.get("endpoint", "/embeddings"))
    payload = {"model": emb.get("model"), "input": texts}
    response = _post_json(
        url,
        payload,
        api_key=emb.get("api_key", ""),
        timeout=int(emb.get("timeout_seconds", 30)),
        retries=int(emb.get("retries", 2)),
        retry_backoff_seconds=float(emb.get("retry_backoff_seconds", 0.5)),
    )

    data = response.get("data", [])
    vectors: list[list[float]] = []
    for item in data:
        vec = item.get("embedding") if isinstance(item, dict) else None
        if isinstance(vec, list):
            vectors.append([float(x) for x in vec])
    if len(vectors) != len(texts):
        raise RuntimeError("Embedding response size mismatch")
    return vectors


def rerank_scores(cfg: dict[str, Any], *, query: str, documents: list[str]) -> list[float]:
    if not documents:
        return []
    if not has_rerank_backend(cfg):
        raise RuntimeError("Rerank backend is not configured")

    rr = cfg.get("rerank", {})
    url = _join_url(rr.get("base_url", ""), rr.get("endpoint", "/rerank"))
    payload = {"model": rr.get("model"), "query": query, "documents": documents}
    response = _post_json(
        url,
        payload,
        api_key=rr.get("api_key", ""),
        timeout=int(rr.get("timeout_seconds", 30)),
        retries=int(rr.get("retries", 2)),
        retry_backoff_seconds=float(rr.get("retry_backoff_seconds", 0.5)),
    )

    results = response.get("results")
    if isinstance(results, list) and results:
        scores = [0.0] * len(documents)
        for item in results:
            if not isinstance(item, dict):
                continue
            idx = item.get("index")
            score = item.get("relevance_score", item.get("score", 0.0))
            if isinstance(idx, int) and 0 <= idx < len(scores):
                scores[idx] = float(score)
        return scores

    if isinstance(response.get("scores"), list):
        return [float(x) for x in response["scores"]]

    raise RuntimeError(f"Unsupported rerank response format: {response}")


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


