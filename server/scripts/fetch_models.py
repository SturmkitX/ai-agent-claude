"""Download the GGUF models a profile needs, after confirmation, and verify their sha256.

    python scripts/fetch_models.py --profile gpu-4g
    python scripts/fetch_models.py --all --include-optional --dry-run
    python scripts/fetch_models.py --profile cpu-8g --role fim
    python scripts/fetch_models.py --all --verify          # re-hash files already on disk

Filenames, sizes and hashes come only from profiles/*.yaml. Files land in models/.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (MODELS_DIR, DownloadError, confirm, download,  # noqa: E402
                            human_size, list_profiles, load_profile, model_path,
                            model_url, sha256_file)


def collect(profiles: list[str], roles: set[str] | None, include_optional: bool) -> dict[str, dict]:
    """Unique models (by file name) wanted by the given profiles."""
    wanted: dict[str, dict] = {}
    for name in profiles:
        for role, m in load_profile(name)["models"].items():
            if roles and role not in roles:
                continue
            if m.get("optional") and not include_optional:
                continue
            entry = wanted.setdefault(m["file"], {**m, "used_by": []})
            if entry["sha256"] != m["sha256"]:
                raise SystemExit(f"{m['file']}: profiles disagree on its sha256")
            entry["used_by"].append(f"{name}:{role}")
    return wanted


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", action="append", default=[], help="repeatable")
    ap.add_argument("--all", action="store_true", help="every profile")
    ap.add_argument("--role", action="append", help="only these roles (fim, agent, ...)")
    ap.add_argument("--include-optional", action="store_true", help="also optional models")
    ap.add_argument("--dry-run", action="store_true", help="show what would be downloaded")
    ap.add_argument("--verify", action="store_true", help="re-hash files that are already present")
    ap.add_argument("--yes", "-y", action="store_true", help="don't ask for confirmation")
    args = ap.parse_args(argv)

    profiles = list_profiles() if args.all else args.profile
    if not profiles:
        ap.error("give --profile <name> or --all")
    wanted = collect(profiles, set(args.role) if args.role else None, args.include_optional)

    todo, bad = [], 0
    for file, m in wanted.items():
        path = model_path(m)
        used = ", ".join(m["used_by"])
        if path.is_file() and path.stat().st_size == m["size"]:
            if args.verify:
                ok = sha256_file(path) == m["sha256"]
                print(f"  {'ok ' if ok else 'BAD'}  {file}  ({used})")
                if not ok:
                    bad += 1
                    todo.append(m)
            else:
                print(f"  have {file}  ({used})")
        else:
            print(f"  need {file}  {human_size(m['size'])}  from {m['repo']}  ({used})")
            todo.append(m)

    if not todo:
        print("Nothing to download.")
        return 1 if bad else 0

    total = sum(m["size"] for m in todo)
    print(f"To download: {len(todo)} file(s), {human_size(total)}")
    free = shutil.disk_usage(MODELS_DIR.parent).free
    if total > free:
        print(f"Not enough disk space: {human_size(free)} free.")
        return 1
    if args.dry_run:
        return 0
    if not confirm(f"Download {human_size(total)} into {MODELS_DIR}?", args.yes):
        return 1

    failed = 0
    for m in todo:
        path = model_path(m)
        if path.exists():
            path.unlink()  # failed --verify
        try:
            download(model_url(m), path, sha256=m["sha256"], size=m["size"])
            print(f"  ok {path.name}")
        except DownloadError as e:
            print(f"  ! {e}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
