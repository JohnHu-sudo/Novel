from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import default_config, save_config
from .runtime import ensure_index_db


@dataclass()
class ProjectPaths:
    root: Path
    setting: Path
    outline: Path
    chapters: Path
    runtime: Path
    vectors: Path
    logs: Path
    config_file: Path
    state_file: Path
    index_file: Path
    rag_meta_file: Path

    @classmethod
    def from_root(cls, root: Path) -> "ProjectPaths":
        runtime = root / ".novel"
        return cls(
            root=root,
            setting=root / "setting",
            outline=root / "outline",
            chapters=root / "chapters",
            runtime=runtime,
            vectors=runtime / "vectors",
            logs=runtime / "logs",
            config_file=root / "config.yaml",
            state_file=runtime / "state.json",
            index_file=runtime / "index.db",
            rag_meta_file=runtime / "rag_meta.json",
        )


def _ensure_dirs(dirs: Iterable[Path]) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def _write_if_missing(path: Path, content: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8").strip() == "":
        path.write_text(content, encoding="utf-8")


def init_project(parent: Path, name: str, *, force: bool = False) -> ProjectPaths:
    root = parent / name
    if root.exists() and not force:
        raise FileExistsError(
            f"Target directory already exists: {root}. Use --force to continue."
        )

    paths = ProjectPaths.from_root(root)
    _ensure_dirs(
        [
            paths.root,
            paths.setting,
            paths.outline,
            paths.chapters,
            paths.runtime,
            paths.vectors,
            paths.logs / "write",
            paths.logs / "review",
            paths.logs / "rag",
        ]
    )

    _write_if_missing(
        paths.setting / "world.md",
        "# World\n\n- Era:\n- Power system:\n- Main factions:\n- Core constraints:\n",
    )
    _write_if_missing(
        paths.setting / "plot_blueprint.md",
        "# Plot Blueprint\n\n## Opening\n\n## Midpoint\n\n## Finale\n",
    )
    _write_if_missing(
        paths.setting / "characters.yml",
        "characters:\n"
        "  - id: hero\n"
        "    name: 主角\n"
        "    role: protagonist\n"
        "    goal: 待补充\n"
        "    flaw: 待补充\n",
    )
    _write_if_missing(
        paths.setting / "cheats.yml",
        "cheats:\n"
        "  - id: cheat-01\n"
        "    owner: hero\n"
        "    name: 待补充\n"
        "    source: 待补充\n"
        "    limit: 待补充\n",
    )

    _write_if_missing(paths.outline / "global-outline.md", "# Global Outline\n")
    _write_if_missing(paths.outline / "volume-01.md", "# Volume 01\n")
    _write_if_missing(paths.outline / "volume-01-stories.yml", "stories: []\n")
    _write_if_missing(paths.outline / "volume-01-chapters.yml", "chapters: []\n")

    if not paths.state_file.exists() or paths.state_file.read_text(encoding="utf-8").strip() == "":
        initial_state = {
            "version": 2,
            "synced_at": "",
            "characters": [],
            "factions": [],
            "timeline": [],
            "cheats": [],
            "chapter_facts": [],
        }
        paths.state_file.write_text(
            json.dumps(initial_state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    ensure_index_db(paths.index_file)
    if not paths.rag_meta_file.exists() or paths.rag_meta_file.read_text(encoding="utf-8").strip() == "":
        rag_meta = {
            "index_version": 1,
            "embedding_model": "",
            "embedding_dim": 0,
            "rerank_model": "",
            "last_rebuild_at": "",
        }
        paths.rag_meta_file.write_text(
            json.dumps(rag_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if not paths.config_file.exists():
        save_config(paths.config_file, default_config())

    return paths


def detect_project_root(start: Path | None = None) -> ProjectPaths:
    root = (start or Path.cwd()).resolve()
    paths = ProjectPaths.from_root(root)
    required = [paths.setting, paths.outline, paths.chapters, paths.runtime, paths.config_file]
    missing = [p for p in required if not p.exists()]
    if missing:
        missing_rel = ", ".join(str(p.relative_to(root)) for p in missing)
        raise RuntimeError(
            f"Current directory is not a valid novel project root. Missing: {missing_rel}"
        )
    return paths
