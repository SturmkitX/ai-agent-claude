"""Apply mode: write the overlay to disk, with a checkpoint for `agentctl undo` (PLAN §5.2 step 5).

A checkpoint is a folder under `<project>/.smallagent/checkpoints/<id>/`: `manifest.json` and a
copy of each file's original bytes. It works with or without git, and doesn't touch the
user's index, stash or refs. (`.smallagent/checkpoints/` gets its own `.gitignore`, so backups
stay out of commits while `.smallagent/skills/` can be committed; the index skips both.)

Writing keeps each file's line endings: the overlay holds text with `\\n`, and a file that used
`\\r\\n` on disk gets `\\r\\n` back. New files use `\\n`.

Both directions refuse to overwrite work they didn't make: apply checks that each file is still
what the run read, and undo checks that each file is still what apply wrote (unless forced).
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

STATE_DIR = ".smallagent"
CHECKPOINTS = "checkpoints"


class ApplyError(Exception):
    pass


@dataclass
class Checkpoint:
    id: str
    root: Path
    created: float
    label: str
    files: dict[str, dict] = field(default_factory=dict)  # path -> {existed, after_sha}
    undone: bool = False

    @property
    def dir(self) -> Path:
        return checkpoints_dir(self.root) / self.id

    def describe(self) -> str:
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.created))
        state = " (undone)" if self.undone else ""
        return f"{self.id}  {when}  {len(self.files)} file(s){state}  {self.label}"


def checkpoints_dir(root: Path) -> Path:
    return Path(root) / STATE_DIR / CHECKPOINTS


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_path(root: Path, rel: str) -> Path:
    p = (Path(root) / rel).resolve()
    if not p.is_relative_to(Path(root).resolve()) or rel.startswith((STATE_DIR + "/", ".git/")):
        raise ApplyError(f"refusing to write outside the project or into its state: {rel}")
    return p


def _as_text(data: bytes) -> str | None:
    """Bytes as the overlay sees them (Overlay.read uses universal newlines)."""
    try:
        return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        return None


def to_disk(text: str, original: bytes | None) -> bytes:
    """Encode `text` with the line endings the original file used."""
    text = text.replace("\r\n", "\n")
    if original is not None and original.count(b"\r\n") * 2 > original.count(b"\n"):
        text = text.replace("\n", "\r\n")
    return text.encode("utf-8")


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".smallagent-{secrets.token_hex(3)}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _ensure_state_dir(root: Path) -> Path:
    d = checkpoints_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    gi = d / ".gitignore"
    if not gi.exists():
        gi.write_text("*\n", encoding="utf-8")
    return d


def apply_changes(root: Path, changed: dict[str, tuple[str | None, str]], label: str = "") -> Checkpoint:
    """Write {path: (original text or None, new text)} to disk after saving a checkpoint.
    All or nothing: if any file changed on disk since the run read it, nothing is written."""
    root = Path(root).resolve()
    if not changed:
        raise ApplyError("there is nothing to apply")
    plan: list[tuple[str, Path, bytes | None, bytes]] = []
    stale = []
    for rel, (old, new) in sorted(changed.items()):
        p = _safe_path(root, rel)
        current = p.read_bytes() if p.is_file() else None
        if (current is None) != (old is None) or (current is not None and _as_text(current) != old):
            stale.append(rel)
            continue
        plan.append((rel, p, current, to_disk(new, current)))
    if stale:
        raise ApplyError("these files changed on disk during the run, so nothing was written: "
                         + ", ".join(stale))

    cid = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    cp = Checkpoint(cid, root, time.time(), label[:200])
    d = _ensure_state_dir(root) / cid
    (d / "files").mkdir(parents=True)
    for rel, _, current, data in plan:
        if current is not None:
            backup = d / "files" / rel
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(current)
        cp.files[rel] = {"existed": current is not None, "after_sha": _sha(data)}
    _save(cp)                                   # the manifest exists before anything is written

    written: list[tuple[str, Path, bytes | None]] = []
    try:
        for rel, p, current, data in plan:
            _write_atomic(p, data)
            written.append((rel, p, current))
    except OSError as e:
        for _, p, current in reversed(written):   # put back what was already written
            if current is None:
                p.unlink(missing_ok=True)
            else:
                _write_atomic(p, current)
        shutil.rmtree(d, ignore_errors=True)
        raise ApplyError(f"writing failed, nothing was changed: {e}") from e
    return cp


def _save(cp: Checkpoint) -> None:
    data = {"id": cp.id, "created": cp.created, "label": cp.label, "files": cp.files,
            "undone": cp.undone}
    (cp.dir / "manifest.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


def _load(root: Path, d: Path) -> Checkpoint | None:
    try:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        return Checkpoint(m["id"], Path(root), float(m["created"]), m.get("label", ""),
                          dict(m["files"]), bool(m.get("undone")))
    except (OSError, ValueError, KeyError):
        return None


def list_checkpoints(root: Path, include_undone: bool = False) -> list[Checkpoint]:
    """Newest first."""
    d = checkpoints_dir(root)
    if not d.is_dir():
        return []
    cps = [cp for sub in d.iterdir() if sub.is_dir() and (cp := _load(root, sub))]
    cps = [cp for cp in cps if include_undone or not cp.undone]
    return sorted(cps, key=lambda c: (c.created, c.id), reverse=True)


@dataclass
class UndoResult:
    checkpoint: Checkpoint
    restored: list[str]
    deleted: list[str]


def undo(root: Path, cid: str | None = None, force: bool = False) -> UndoResult:
    """Restore the files of a checkpoint (the newest one not yet undone, by default)."""
    root = Path(root).resolve()
    cps = list_checkpoints(root, include_undone=cid is not None)
    if cid is not None:
        cps = [c for c in cps if c.id == cid or c.id.startswith(cid)]
        if len(cps) > 1:
            raise ApplyError(f"{cid} matches {len(cps)} checkpoints; give more of the id")
    if not cps:
        raise ApplyError(f"no checkpoint {cid}" if cid else "there is nothing to undo")
    cp = cps[0]
    if cp.undone:
        raise ApplyError(f"checkpoint {cp.id} was already undone")
    edited = []
    for rel, info in cp.files.items():
        p = _safe_path(root, rel)
        now = p.read_bytes() if p.is_file() else None
        if now is None or _sha(now) != info["after_sha"]:
            edited.append(rel)
    if edited and not force:
        raise ApplyError("these files were changed after smallagent wrote them: " + ", ".join(edited)
                         + ". Undo would lose that work; use --force to undo anyway.")
    restored, deleted = [], []
    for rel, info in cp.files.items():
        p = _safe_path(root, rel)
        if info["existed"]:
            _write_atomic(p, (cp.dir / "files" / rel).read_bytes())
            restored.append(rel)
        elif p.exists():
            p.unlink()
            deleted.append(rel)
    cp.undone = True
    _save(cp)
    return UndoResult(cp, restored, deleted)
