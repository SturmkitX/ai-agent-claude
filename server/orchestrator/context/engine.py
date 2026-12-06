"""The context engine: one index per project, refreshed incrementally, queried per request.

The project root comes from SMALLAGENT_WORKSPACE (`agentctl up --workspace DIR`), or else from
an absolute path in a code block's info string that Continue sent: the nearest folder above it
with a .smallagent.yaml or a .git.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from pathlib import Path

from orchestrator.context.index_fts import CodeIndex, UpdateStats
from orchestrator.context.ranker import ContextPack, Ranker, RequestInfo, parse_request
from orchestrator.project import ProjectConfig, find_root, load_project

log = logging.getLogger("smallagent")


class Workspace:
    def __init__(self, root: Path, index_dir: Path, refresh_interval_s: float = 5.0):
        self.root = Path(root).resolve()
        self.config: ProjectConfig = load_project(self.root)
        digest = hashlib.sha1(str(self.root).lower().encode()).hexdigest()[:10]
        db = Path(index_dir) / f"{self.root.name}-{digest}.sqlite"
        self.index = CodeIndex(self.root, db, self.config.ignored)
        self.refresh_interval_s = refresh_interval_s
        self._update_lock = threading.Lock()
        self.last_stats: UpdateStats | None = None

    def refresh(self, force: bool = False) -> UpdateStats | None:
        """Bring the index up to date unless it was updated in the last few seconds."""
        if not force and time.monotonic() - self.index.last_update < self.refresh_interval_s:
            return None
        with self._update_lock:
            if not force and time.monotonic() - self.index.last_update < self.refresh_interval_s:
                return None
            stats = self.index.update()
            self.last_stats = stats
            if stats.indexed or stats.removed:
                log.info("index %s: %d files read, %d removed, %d chunks in %.2fs (%d files)",
                         self.root, stats.indexed, stats.removed, stats.chunks, stats.seconds, stats.files)
            return stats

    def gather(self, info: RequestInfo, budget: int, exclude: set[str] = frozenset()) -> ContextPack:
        self.refresh()
        return Ranker(self.index, budget).rank(info, exclude)

    def close(self) -> None:
        self.index.close()


class ContextEngine:
    def __init__(self, index_dir: Path, default_root: Path | None = None):
        self.index_dir = Path(index_dir)
        self.default_root = Path(default_root).resolve() if default_root else None
        self._workspaces: dict[Path, Workspace] = {}
        self._lock = threading.Lock()

    def workspace(self, root: Path) -> Workspace:
        root = Path(root).resolve()
        with self._lock:
            ws = self._workspaces.get(root)
            if ws is None:
                ws = self._workspaces[root] = Workspace(root, self.index_dir)
            return ws

    def root_for(self, info: RequestInfo) -> Path | None:
        if self.default_root is not None:
            return self.default_root
        for b in info.blocks:
            if b.path:
                p = b.path.replace("file:///", "").replace("file://", "")
                path = Path(p)
                if path.is_absolute() and path.exists():
                    root = find_root(path)
                    if root is not None:
                        return root
        return None

    def workspace_for(self, text: str) -> tuple[Workspace | None, RequestInfo]:
        info = parse_request(text)
        root = self.root_for(info)
        return (self.workspace(root) if root else None), info

    def close(self) -> None:
        with self._lock:
            for ws in self._workspaces.values():
                ws.close()
            self._workspaces.clear()
