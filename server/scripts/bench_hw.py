"""Run llama-bench for every installed backend and downloaded profile model.

    python scripts/bench_hw.py                    # default matrix, append/update results
    python scripts/bench_hw.py --matrix full      # every model on every backend
    python scripts/bench_hw.py --model qwen2.5-coder-0.5b-q8_0.gguf --backend cpu

Default matrix:
  * models whose profile backend is cpu  -> cpu
  * models whose profile backend is a GPU -> every installed GPU backend, plus cpu
GPU backends are run with -fa on and off (flash attention on old GPUs must be
measured). Results accumulate in bench/results/hw.json (keyed by model, backend,
ngl, fa), and bench/results/hw.md is regenerated from it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import detect_hw  # noqa: E402
from scripts.common import (BENCH_RESULTS_DIR, GPU_BACKENDS, backend_dir,  # noqa: E402
                            backend_tool, human_size, installed_backends, list_profiles,
                            load_profile, model_path, runtime_env)

RESULTS_JSON = BENCH_RESULTS_DIR / "hw.json"
RESULTS_MD = BENCH_RESULTS_DIR / "hw.md"

# Mirrors the starting server flags in PLAN.md §3.2.
PROMPT_TOKENS = 512
GEN_TOKENS = 128
BATCH, UBATCH = 512, 256


def profile_models() -> dict[str, dict]:
    """file -> model info with the list of profile:role entries that use it."""
    models: dict[str, dict] = {}
    for name in list_profiles():
        p = load_profile(name)
        for role, m in p["models"].items():
            e = models.setdefault(m["file"], {**m, "used_by": [], "gpu": False})
            e["used_by"].append(f"{name}:{role}" + (" (opt)" if m.get("optional") else ""))
            if m["backend"] in GPU_BACKENDS:
                e["gpu"] = True
    return models


def plan_runs(models: dict[str, dict], backends: list[str], matrix: str,
              only_models: set[str] | None, only_backends: set[str] | None) -> list[dict]:
    runs = []
    for file, m in models.items():
        if only_models and file not in only_models:
            continue
        if not model_path(m).is_file():
            continue
        if matrix == "full":
            targets = backends
        else:
            targets = [b for b in backends if b == "cpu" or (m["gpu"] and b in GPU_BACKENDS)]
        for b in targets:
            if only_backends and b not in only_backends:
                continue
            for fa in (("on", "off") if b in GPU_BACKENDS else ("on",)):
                runs.append({"file": file, "backend": b, "ngl": 99 if b in GPU_BACKENDS else 0, "fa": fa})
    return runs


def run_bench(run: dict, threads: int, reps: int) -> dict:
    exe = backend_tool(run["backend"], "llama-bench")
    path = model_path({"file": run["file"]})
    # Quantized V cache needs flash attention; with -fa off fall back to f16.
    cache = "q8_0" if run["fa"] == "on" else "f16"
    cmd = [str(exe), "-m", str(path), "-p", str(PROMPT_TOKENS), "-n", str(GEN_TOKENS),
           "-b", str(BATCH), "-ub", str(UBATCH), "-ngl", str(run["ngl"]), "-fa", run["fa"],
           "-ctk", cache, "-ctv", cache, "-t", str(threads), "-r", str(reps), "-o", "json"]
    if run["backend"] == "cpu":
        cmd += ["-dev", "none"]
    started = time.time()
    result = {**run, "threads": threads, "cache_type": cache, "cmd": " ".join(cmd[1:]),
              "date": time.strftime("%Y-%m-%d %H:%M"), "ok": False}
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800,
                           env=runtime_env(run["backend"]), encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        result["error"] = "timeout after 30 min"
        return result
    result["wall_s"] = round(time.time() - started, 1)
    try:
        rows = json.loads(p.stdout)
    except json.JSONDecodeError:
        rows = []
    for row in rows:
        kind = "pp" if row.get("n_prompt") and not row.get("n_gen") else "tg"
        result[f"{kind}_ts"] = round(row["avg_ts"], 2)
        result[f"{kind}_sd"] = round(row.get("stddev_ts", 0.0), 2)
        result["devices"] = row.get("devices") or row.get("backends") or row.get("gpu_info")
        result["build"] = row.get("build_number") or row.get("build_commit")
    if "pp_ts" in result and "tg_ts" in result:
        result["ok"] = True
    else:
        tail = [ln for ln in (p.stderr or "").splitlines() if ln.strip()][-6:]
        result["error"] = f"exit {p.returncode}: " + " | ".join(tail)
    return result


def key(r: dict) -> str:
    return f"{r['file']}|{r['backend']}|{r['ngl']}|{r['fa']}"


def load_results() -> dict[str, dict]:
    if RESULTS_JSON.is_file():
        data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        return {key(r): r for r in data.get("runs", [])}
    return {}


def backend_version(b: str) -> str:
    v = backend_dir(b) / "VERSION.json"
    if v.is_file():
        d = json.loads(v.read_text())
        return f"{d.get('tag')} ({d.get('source')})"
    return "?"


def render_md(results: dict[str, dict], hw: dict, models: dict[str, dict]) -> str:
    out = ["# M0 hardware benchmarks", "",
           "Generated by `scripts/bench_hw.py` from `hw.json`. Prompt processing (pp) and "
           f"generation (tg) speed in tokens/s: pp{PROMPT_TOKENS}, tg{GEN_TOKENS}, "
           f"`-b {BATCH} -ub {UBATCH}`, KV cache q8_0 with `-fa on` (f16 with `-fa off`).", "",
           "## Hardware", ""]
    h = hw
    out.append(f"- OS: {h['os']} ({h['arch']})")
    out.append(f"- CPU: {h['cpu_name']}, {h['physical_cores']} physical / {h['logical_cores']} "
               f"logical cores, AVX2: {h['avx2']}")
    out.append(f"- RAM: {h['ram_total_gb']:.1f} GB total, {h['ram_available_gb']:.1f} GB available at bench time")
    for g in h["gpus"]:
        out.append(f"- GPU: {g['name']}, {g['vram_mib']} MiB, compute {g['compute_cap']}, driver {g['driver']}")
    out.append(f"- Vulkan devices: {', '.join(h['vulkan_devices']) or 'none'}")
    out.append("")
    out.append("## Backends")
    out.append("")
    for b in installed_backends():
        out.append(f"- `{b}`: llama.cpp {backend_version(b)}")
    out += ["", "## Results", "",
            "| Model | Size | Used by | Backend | ngl | fa | threads | pp t/s | tg t/s | Date |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    failures = []
    order = {b: i for i, b in enumerate(("cpu", "cuda12", "vulkan"))}
    for r in sorted(results.values(), key=lambda r: (r["file"], order.get(r["backend"], 9), r["fa"] != "on")):
        m = models.get(r["file"], {})
        size = human_size(m["size"]) if m.get("size") else "?"
        used = ", ".join(m.get("used_by", [])) or "-"
        if r.get("ok"):
            out.append(f"| {r['file']} | {size} | {used} | {r['backend']} | {r['ngl']} | {r['fa']} | "
                       f"{r['threads']} | {r['pp_ts']} ± {r['pp_sd']} | {r['tg_ts']} ± {r['tg_sd']} | {r['date']} |")
        else:
            out.append(f"| {r['file']} | {size} | {used} | {r['backend']} | {r['ngl']} | {r['fa']} | "
                       f"{r['threads']} | failed | failed | {r['date']} |")
            failures.append(r)
    missing = [f for f, m in models.items() if not model_path(m).is_file()]
    if missing:
        out += ["", "Not benchmarked (model not downloaded): " + ", ".join(f"`{f}`" for f in missing)]
    if failures:
        out += ["", "## Failures", ""]
        for r in failures:
            out.append(f"- `{r['file']}` on `{r['backend']}` (fa {r['fa']}): {r.get('error', '?')}")
    notes = BENCH_RESULTS_DIR / "hw_notes.md"
    if notes.is_file():
        out += ["", notes.read_text(encoding="utf-8").strip()]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", choices=("default", "full"), default="default")
    ap.add_argument("--model", action="append", help="only this model file (repeatable)")
    ap.add_argument("--backend", action="append", help="only this backend (repeatable)")
    ap.add_argument("--reps", type=int, default=3, help="llama-bench repetitions (default 3)")
    ap.add_argument("--gpu-threads", type=int, default=2, help="-t for GPU backends (default 2)")
    ap.add_argument("--render-only", action="store_true", help="just regenerate hw.md from hw.json")
    args = ap.parse_args(argv)

    BENCH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hw = detect_hw.gather()
    models = profile_models()
    results = load_results()

    if not args.render_only:
        backends = installed_backends()
        if not backends:
            raise SystemExit("no llama.cpp backend installed; run scripts/fetch_llamacpp.py first")
        runs = plan_runs(models, backends, args.matrix,
                         set(args.model) if args.model else None,
                         set(args.backend) if args.backend else None)
        if not runs:
            print("Nothing to run: no downloaded profile models (see scripts/fetch_models.py).")
        for i, run in enumerate(runs, 1):
            threads = hw.physical_cores if run["backend"] == "cpu" else args.gpu_threads
            print(f"[{i}/{len(runs)}] {run['file']} on {run['backend']} (ngl {run['ngl']}, fa {run['fa']}) ...",
                  flush=True)
            r = run_bench(run, threads, args.reps)
            if r["ok"]:
                print(f"    pp{PROMPT_TOKENS} {r['pp_ts']} t/s, tg{GEN_TOKENS} {r['tg_ts']} t/s ({r['wall_s']} s)")
            else:
                print(f"    FAILED: {r.get('error')}")
            results[key(r)] = r
            RESULTS_JSON.write_text(json.dumps({"hardware": asdict(hw), "runs": list(results.values())},
                                               indent=2), encoding="utf-8")

    RESULTS_MD.write_text(render_md(results, asdict(hw), models), encoding="utf-8")
    print(f"wrote {RESULTS_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
