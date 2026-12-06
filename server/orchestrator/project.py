"""A user's project: its root folder and its `.smallagent.yaml` (PLAN §5.4)."""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path

import yaml

CONFIG_NAME = ".smallagent.yaml"

# Always skipped, on top of the project's own `ignore:` list.
DEFAULT_IGNORE = (
    ".git", ".hg", ".svn", ".smallagent", "node_modules", ".venv", "venv", "env", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".nox", ".idea", ".vscode", "dist",
    "build", "*.egg-info", ".terraform", "target", ".next", "coverage", "htmlcov",
)


@dataclass
class ProjectConfig:
    root: Path
    languages: list[str] = field(default_factory=list)
    commands: dict[str, str] = field(default_factory=dict)
    timeouts_s: dict[str, float] = field(default_factory=dict)
    ignore: list[str] = field(default_factory=list)
    mode: str = "propose"

    def ignored(self, rel_path: str) -> bool:
        return is_ignored(rel_path, (*DEFAULT_IGNORE, *self.ignore))


def is_ignored(rel_path: str, patterns: tuple[str, ...] | list[str]) -> bool:
    """A pattern without '/' matches any path component ("dist", "*.min.js"); one with '/'
    matches the relative path or a folder prefix of it ("docs/build")."""
    rel = rel_path.replace("\\", "/").strip("/")
    parts = rel.split("/")
    for pat in patterns:
        pat = pat.replace("\\", "/").strip("/")
        if not pat:
            continue
        if "/" in pat:
            if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, pat + "/*"):
                return True
        elif any(fnmatch.fnmatch(p, pat) for p in parts):
            return True
    return False


def load_project(root: Path) -> ProjectConfig:
    root = Path(root).resolve()
    cfg = ProjectConfig(root=root)
    path = root / CONFIG_NAME
    if not path.is_file():
        return cfg
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return cfg
    if not isinstance(data, dict):
        return cfg
    cfg.languages = [str(x) for x in data.get("languages") or []]
    cfg.commands = {str(k): str(v) for k, v in (data.get("commands") or {}).items()}
    cfg.timeouts_s = {str(k): float(v) for k, v in (data.get("timeouts_s") or {}).items()}
    cfg.ignore = [str(x) for x in data.get("ignore") or []]
    if data.get("mode") in ("propose", "apply"):
        cfg.mode = data["mode"]
    return cfg


def find_root(path: Path) -> Path | None:
    """The nearest folder at or above `path` with a .smallagent.yaml, else with a .git."""
    path = Path(path)
    start = path if path.is_dir() else path.parent
    chain = [start, *start.parents]
    for marker in (CONFIG_NAME, ".git"):
        for d in chain:
            if (d / marker).exists():
                return d
    return None
