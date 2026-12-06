"""M3 benchmark: index a real ~50K-line Python repo from scratch, then time queries.

    python bench/context_bench.py                 # clones rich (MIT, ~35 MB) on first run
    python bench/context_bench.py --repo DIR      # any other project

The default repo is Textualize/rich at a pinned commit, cloned shallowly into
runtime/bench-repos/. It is only read and indexed, never run. Results go to
bench/results/m3_context.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orchestrator.context.engine import Workspace  # noqa: E402
from orchestrator.context.ranker import parse_request  # noqa: E402

RICH_URL = "https://github.com/Textualize/rich.git"
RICH_COMMIT = "3a109ccdffe5b2d0e30684a304fbd388e99ce57b"
REPOS_DIR = ROOT / "runtime" / "bench-repos"

QUERIES = [
    "How does Segment.split_cells handle double-width characters?",
    "Add a strip_trailing option to render_lines in console.py",
    "Why does Console.print ignore the soft_wrap argument?",
    "Explain how Live refreshes the screen",
    "Add a `max_depth` parameter to Pretty and pass it to pretty_repr",
    "fix the MarkupError raised for escaped closing tags",
    "What does Table.add_row do with renderables that are None?",
    "Rename Padding.unpack to Padding.parse_padding and update callers",
    "Where is the color system detected on Windows?",
    "write tests for Text.wrap with justify='full'",
]


def clone_rich() -> Path:
    dest = REPOS_DIR / "rich"
    if (dest / ".git").is_dir():
        return dest
    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"cloning {RICH_URL} (shallow, ~35 MB) into {dest}")
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "fetch", "-q", "--depth", "1", RICH_URL, RICH_COMMIT], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"], check=True)
    return dest


def python_lines(root: Path, ws: Workspace) -> int:
    n = 0
    for f in ws.index.files():
        if f.endswith(".py"):
            info = ws.index.file_info(f)
            n += info[1] if info else 0
    return n


def rss_mb() -> float | None:
    try:
        from scripts.stack import pid_memory_mb
        return pid_memory_mb(os.getpid())
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, help="project to index (default: rich, cloned on first run)")
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=ROOT / "bench" / "results" / "m3_context.json")
    args = ap.parse_args(argv)

    repo = args.repo.resolve() if args.repo else clone_rich()
    index_dir = ROOT / "runtime" / "bench-index"
    shutil.rmtree(index_dir, ignore_errors=True)
    mem0 = rss_mb()
    ws = Workspace(repo, index_dir)
    full = ws.refresh(force=True)
    noop = ws.refresh(force=True)
    py_lines = python_lines(repo, ws)
    print(f"{repo}: {full.files} files, {full.lines} lines indexed ({py_lines} Python), "
          f"{full.chunks} chunks in {full.seconds:.2f} s; no-op refresh {noop.seconds * 1000:.0f} ms")

    times, rows = [], []
    for q in QUERIES:
        info = parse_request(q)
        t0 = time.perf_counter()
        pack = ws.gather(info, args.budget)       # includes the (throttled) refresh check
        ms = (time.perf_counter() - t0) * 1000
        times.append(ms)
        rows.append({"query": q, "ms": round(ms, 1), "items": len(pack.items), "tokens": pack.tokens,
                     "top": [f"{i.kind} {i.path}:{i.start} {i.label}".strip()
                             for i in sorted(pack.items, key=lambda i: -i.score)[:3]]})
        print(f"{ms:6.1f} ms  {len(pack.items)} items {pack.tokens:5d} tok  {q}")
    mem1 = rss_mb()
    result = {
        "repo": str(repo), "commit": RICH_COMMIT if not args.repo else None,
        "files": full.files, "lines_indexed": full.lines, "python_lines": py_lines,
        "chunks": full.chunks, "index_s": round(full.seconds, 2),
        "noop_refresh_ms": round(noop.seconds * 1000, 1),
        "query_ms": {"median": round(statistics.median(times), 1), "max": round(max(times), 1)},
        "budget": args.budget, "rss_mb": {"before": mem0, "after": mem1},
        "db_mb": round(ws.index.db_path.stat().st_size / 2**20, 1),
        "queries": rows,
    }
    ws.close()
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"index {full.seconds:.2f} s (target < 60), query median {result['query_ms']['median']} ms, "
          f"max {result['query_ms']['max']} ms (target < 200); RSS {mem0} -> {mem1} MB; wrote {args.out}")
    return 0 if full.seconds < 60 and max(times) < 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
