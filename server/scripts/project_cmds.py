"""Project commands: undo an apply, list checkpoints, list skills.

    agentctl undo [--workspace DIR] [--id ID] [--force]   revert the last apply (or checkpoint ID)
    agentctl undo --list [--workspace DIR]                list checkpoints, newest first
    agentctl skills [--workspace DIR]                     skills the orchestrator would use

The workspace defaults to SMALLAGENT_WORKSPACE, then the project around the current folder.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orchestrator import skills as sk  # noqa: E402
from orchestrator.checkpoint import ApplyError, list_checkpoints, undo  # noqa: E402
from orchestrator.project import find_root  # noqa: E402


def workspace_root(arg: str | None) -> Path | None:
    if arg:
        p = Path(arg).expanduser().resolve()
        return p if p.is_dir() else None
    env = os.environ.get("SMALLAGENT_WORKSPACE")
    if env:
        return Path(env).expanduser().resolve()
    return find_root(Path.cwd())


def _parser(prog: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"agentctl {prog}", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", "-w", help="the project folder")
    return ap


def undo_main(argv: list[str]) -> int:
    ap = _parser("undo")
    ap.add_argument("--id", help="the checkpoint to undo (a prefix is enough); default: the last one")
    ap.add_argument("--list", action="store_true", help="list checkpoints instead")
    ap.add_argument("--force", action="store_true", help="undo even if the files were edited since")
    args = ap.parse_args(argv)
    root = workspace_root(args.workspace)
    if root is None:
        print("no workspace: pass --workspace DIR (or set SMALLAGENT_WORKSPACE)", file=sys.stderr)
        return 2
    if args.list:
        cps = list_checkpoints(root, include_undone=True)
        print("\n".join(cp.describe() for cp in cps) if cps else f"no checkpoints in {root}")
        return 0
    try:
        r = undo(root, args.id, force=args.force)
    except ApplyError as e:
        print(f"undo failed: {e}", file=sys.stderr)
        return 1
    print(f"undid checkpoint {r.checkpoint.id} in {root}")
    for p in r.restored:
        print(f"  restored {p}")
    for p in r.deleted:
        print(f"  deleted  {p} (it was new)")
    return 0


def skills_main(argv: list[str]) -> int:
    args = _parser("skills").parse_args(argv)
    root = workspace_root(args.workspace)
    user = sk.user_skills_dir()
    found = sk.load_skills(root, user)
    print(f"user skills:    {user}")
    print(f"project skills: {sk.project_skills_dir(root) if root else '(no workspace)'}")
    print()
    print(sk.describe(found))
    return 0
