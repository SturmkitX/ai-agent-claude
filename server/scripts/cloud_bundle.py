"""Pack the project for a rented machine: `agentctl bundle` -> dist/smallagent-sweep.tar.gz.

    agentctl bundle                     # git-tracked and new (not ignored) files under server/
    agentctl bundle --out my.tar.gz

The archive holds the code, the bench and the sweep files, but no models, llama.cpp builds,
virtualenv or runtime state: the machine fetches those itself (scripts/cloud/setup.sh).
It unpacks into a `smallagent/` folder. Shell scripts get LF line endings whatever the
checkout uses, so bash on Linux can run them.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import ROOT, human_size  # noqa: E402

SKIP_PREFIXES = ("runtime/", "models/", ".venv/", "dist/", ".pytest_tmp/", "bench/results/sweep/")
LF_SUFFIXES = (".sh",)


def project_files() -> list[str]:
    """Files under server/ that git tracks or would track (new, not ignored)."""
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "."],
                         cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    files = sorted({f for f in out.split("\0") if f})
    return [f for f in files if not f.startswith(SKIP_PREFIXES) and "__pycache__" not in f
            and not f.endswith(".pyc") and (ROOT / f).is_file()]


def build(dest: Path) -> tuple[int, int]:
    files = project_files()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tar:
        for rel in files:
            data = (ROOT / rel).read_bytes()
            if rel.endswith(LF_SUFFIXES):
                data = data.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(f"smallagent/{rel}")
            info.size = len(data)
            info.mtime = int(time.time())
            info.mode = 0o755 if rel.endswith(LF_SUFFIXES) or rel.startswith("scripts/agentctl") else 0o644
            tar.addfile(info, io.BytesIO(data))
    return len(files), dest.stat().st_size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentctl bundle", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "dist" / "smallagent-sweep.tar.gz"))
    args = ap.parse_args(argv)
    n, size = build(Path(args.out))
    print(f"wrote {args.out}: {n} files, {human_size(size)}")
    print("on the machine:  tar xzf smallagent-sweep.tar.gz && cd smallagent && bash scripts/cloud/setup.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
