"""Measure FIM autocomplete latency against the running stack (`agentctl up` first).

    python bench/fim_latency.py                     # 10 cursor positions x 3 keystrokes
    python bench/fim_latency.py --positions 30 --src ../some/repo

For each random cursor position in a real source file, it sends one /infill request, then
"types" a few characters and sends follow-ups, as an editor would. Follow-ups show how much
llama-server's prompt cache helps. Latency is wall time per request, end to end through
llama-swap.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def pick_positions(files: list[Path], n: int, rng: random.Random,
                   n_prefix: int = 120, n_suffix: int = 40) -> list[tuple[Path, str, str]]:
    out = []
    while len(out) < n:
        f = rng.choice(files)
        text = f.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        if len(lines) < 20:
            continue
        i = rng.randrange(10, len(lines) - 5)
        line = lines[i]
        # Mostly at the end of a partly typed line, as when writing new code.
        stripped = line.rstrip()
        col = len(stripped) if rng.random() < 0.7 else rng.randrange(0, len(stripped) // 2 + 1)
        # Editors send a window around the cursor, not the whole file.
        prefix = "".join(lines[max(0, i - n_prefix):i]) + line[:col]
        suffix = line[col:] + "".join(lines[i + 1:i + 1 + n_suffix])
        out.append((f, prefix, suffix))
    return out


def infill(client: httpx.Client, url: str, prefix: str, suffix: str, n_predict: int) -> tuple[float, dict]:
    body = {"input_prefix": prefix, "input_suffix": suffix, "input_extra": [],
            "n_predict": n_predict, "temperature": 0, "top_k": 40, "top_p": 0.99,
            "samplers": ["top_k", "top_p", "infill"], "cache_prompt": True,
            "stream": False, "t_max_predict_ms": 1000}
    t0 = time.perf_counter()
    r = client.post(url, json=body)
    elapsed = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    return elapsed, r.json()


def pct(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p * (len(values) - 1))))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080/upstream/fim/infill")
    ap.add_argument("--src", type=Path, default=ROOT / "scripts", help="folder of source files to sample")
    ap.add_argument("--glob", default="*.py")
    ap.add_argument("--positions", type=int, default=10)
    ap.add_argument("--keystrokes", type=int, default=2, help="follow-up requests per position")
    ap.add_argument("--n-predict", type=int, default=32)
    ap.add_argument("--prefix-lines", type=int, default=60, help="lines before the cursor")
    ap.add_argument("--suffix-lines", type=int, default=20, help="lines after the cursor")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    files = sorted(args.src.rglob(args.glob))
    if not files:
        raise SystemExit(f"no {args.glob} files under {args.src}")
    rng = random.Random(args.seed)
    positions = pick_positions(files, args.positions, rng, args.prefix_lines, args.suffix_lines)

    first, follow, prompt_ms, gen_ms, gen_n = [], [], [], [], []
    with httpx.Client(timeout=60) as client:
        infill(client, args.url, "def warmup():\n    ", "\n", 4)  # loads the model if needed
        for _, prefix, suffix in positions:
            ms, data = infill(client, args.url, prefix, suffix, args.n_predict)
            first.append(ms)
            t = data.get("timings", {})
            prompt_ms.append(t.get("prompt_ms", 0))
            gen_ms.append(t.get("predicted_ms", 0))
            gen_n.append(t.get("predicted_n", 0))
            typed = prefix
            for _ in range(args.keystrokes):
                typed += rng.choice(["a", "s", "e", "(", " ", "_", "x"])
                ms, _ = infill(client, args.url, typed, suffix, args.n_predict)
                follow.append(ms)

    allv = first + follow
    print(f"FIM latency over {len(allv)} requests (n_predict {args.n_predict}):")
    print(f"  all:        median {statistics.median(allv):6.0f} ms   p90 {pct(allv, 0.9):6.0f} ms")
    print(f"  new cursor: median {statistics.median(first):6.0f} ms   p90 {pct(first, 0.9):6.0f} ms")
    if follow:
        print(f"  typing:     median {statistics.median(follow):6.0f} ms   p90 {pct(follow, 0.9):6.0f} ms")
    print(f"  server-side, new cursor: prompt {statistics.median(prompt_ms):.0f} ms, "
          f"generation {statistics.median(gen_ms):.0f} ms for {statistics.median(gen_n):.0f} tokens (medians)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
