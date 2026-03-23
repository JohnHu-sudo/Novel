from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
import re
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


_DEFAULT_CONFIG: dict[str, Any] = {
    "project": {
        "language": "zh-CN",
        "chapter": {
            "target_words": 2500,
            "title_prefix": "第{num:02d}章",
        },
        "autopilot": {
            "batch_size": 2,
            "target_chapters": 120,
            "target_words": 300000,
            "max_rounds": 200,
        },
    },
    "llm": {
        "base_url": "${LLM_BASE_URL}",
        "model": "${LLM_MODEL}",
        "api_key": "${LLM_API_KEY}",
        "endpoint": "/chat/completions",
        "temperature": 0.8,
        "max_tokens": 3200,
        "timeout_seconds": 180,
        "retries": 2,
        "retry_backoff_seconds": 1.0,
    },
    "rag": {
        "strategy": "auto",
        "top_k": 12,
        "candidate_k": 36,
        "bm25": {"index_path": ".novel/index.db"},
        "vector": {"index_path": ".novel/vectors", "dim": 1024},
        "graph": {"enabled": False},
    },
    "embedding": {
        "base_url": "${EMBED_BASE_URL}",
        "model": "${EMBED_MODEL}",
        "api_key": "${EMBED_API_KEY}",
        "endpoint": "/embeddings",
        "timeout_seconds": 45,
        "retries": 2,
        "retry_backoff_seconds": 0.5,
    },
    "rerank": {
        "base_url": "${RERANK_BASE_URL}",
        "model": "${RERANK_MODEL}",
        "api_key": "${RERANK_API_KEY}",
        "endpoint": "/rerank",
        "timeout_seconds": 45,
        "retries": 2,
        "retry_backoff_seconds": 0.5,
    },
}


def default_config() -> dict[str, Any]:
    return deepcopy(_DEFAULT_CONFIG)


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_env_vars(value: Any) -> Any:
    if isinstance(value, str):

        def _replace(match: re.Match[str]) -> str:
            name = match.group(1)
            return os.getenv(name, "")

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [_resolve_env_vars(item) for item in value]
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    return value


def load_config(config_file: Path) -> dict[str, Any]:
    cfg = default_config()
    if config_file.exists():
        loaded = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid config file format: {config_file}")
        cfg = _merge_dict(cfg, loaded)
    return _resolve_env_vars(cfg)


def save_config(config_file: Path, config: dict[str, Any]) -> None:
    config_file.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def validate_config(config: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    def _require(path: str, expected_type: type | tuple[type, ...]) -> Any | None:
        cur: Any = config
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                errors.append(f"missing key: {path}")
                return None
            cur = cur[part]
        if not isinstance(cur, expected_type):
            if isinstance(expected_type, tuple):
                type_name = "|".join(t.__name__ for t in expected_type)
            else:
                type_name = expected_type.__name__
            errors.append(f"invalid type: {path}, expect {type_name}")
            return None
        return cur

    target_words = _require("project.chapter.target_words", int)
    if isinstance(target_words, int) and target_words < 800:
        warnings.append("project.chapter.target_words is very low (<800)")

    max_tokens = _require("llm.max_tokens", int)
    if isinstance(max_tokens, int) and isinstance(target_words, int):
        recommend = min(target_words + 300, 2800)
        if max_tokens < recommend:
            warnings.append(
                f"llm.max_tokens({max_tokens}) may truncate chapter target_words({target_words}), recommend >= {recommend}"
            )
        if max_tokens > 65536:
            errors.append("llm.max_tokens is unreasonably high (>65536), likely a misconfiguration")
        elif max_tokens > 12000:
            warnings.append("llm.max_tokens is very high (>12000), check provider compatibility")

    timeout = _require("llm.timeout_seconds", int)
    if isinstance(timeout, int) and timeout < 90:
        warnings.append("llm.timeout_seconds is low (<90), may cause timeout on long chapter generation")

    llm_retries = _require("llm.retries", int)
    if isinstance(llm_retries, int) and llm_retries < 0:
        errors.append("llm.retries must be >= 0")
    llm_backoff = _require("llm.retry_backoff_seconds", (int, float))
    if isinstance(llm_backoff, (int, float)) and llm_backoff < 0:
        errors.append("llm.retry_backoff_seconds must be >= 0")

    for key in [
        "rag.top_k",
        "rag.candidate_k",
        "project.autopilot.batch_size",
        "project.autopilot.target_chapters",
        "project.autopilot.target_words",
        "project.autopilot.max_rounds",
    ]:
        value = _require(key, int)
        if isinstance(value, int) and value <= 0:
            errors.append(f"{key} must be > 0")

    llm = config.get("llm", {}) if isinstance(config.get("llm"), dict) else {}
    if not llm.get("base_url") or not llm.get("model"):
        warnings.append("LLM backend not fully configured (llm.base_url/model)")

    base_url = str(llm.get("base_url", "")).strip()
    endpoint = str(llm.get("endpoint", "")).strip()
    if '"' in base_url or "'" in base_url or '"' in endpoint or "'" in endpoint:
        warnings.append("llm.base_url/endpoint contains quote characters; check config copy-paste")
    if base_url and not (base_url.startswith("http://") or base_url.startswith("https://")):
        warnings.append("llm.base_url should start with http:// or https://")

    for section in ("embedding", "rerank"):
        backend = config.get(section, {}) if isinstance(config.get(section), dict) else {}
        backend_url = str(backend.get("base_url", "")).strip()
        backend_model = str(backend.get("model", "")).strip()
        backend_endpoint = str(backend.get("endpoint", "")).strip()
        if bool(backend_url) ^ bool(backend_model):
            warnings.append(f"{section} backend is partially configured (base_url/model should be set together)")
        if backend_url and not (backend_url.startswith("http://") or backend_url.startswith("https://")):
            warnings.append(f"{section}.base_url should start with http:// or https://")
        if '"' in backend_url or "'" in backend_url or '"' in backend_endpoint or "'" in backend_endpoint:
            warnings.append(f"{section}.base_url/endpoint contains quote characters; check config copy-paste")

    if not str(config.get("embedding", {}).get("model", "")).strip():
        warnings.append("embedding backend is disabled; RAG will use lexical retrieval only")
    if not str(config.get("rerank", {}).get("model", "")).strip():
        warnings.append("rerank backend is disabled; query ranking will use simpler scoring")

    is_ok = len(errors) == 0
    return is_ok, errors, warnings

