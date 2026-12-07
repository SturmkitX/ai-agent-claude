"""M6 sweep: run the bench for every config in a sweep file, several times, several at once.

    python bench/sweep.py fetch  bench/sweep/m6.yaml                 # models, sha256-verified
    python bench/sweep.py run    bench/sweep/m6.yaml --runs 3 --parallel 4
    python bench/sweep.py report bench/sweep/m6.yaml [--hw bench/results/hw.json]

`run` needs no llama-swap and no orchestrator. Each job (one config, one run) starts its own
llama-server on its worker's port, runs `bench/run.py` against it, and stops it. Workers run
side by side: a 4B takes ~3-5 GB of VRAM, so a 24 GB card fits 4-5 at once. Jobs go in run
order (run 1 of every config first), so a run cut short still covers every config.

`run` is resumable: a job whose results file is complete is skipped. Stop it at any time and
start it again. Results go to bench/results/sweep/<sweep name>/<config>/run<N>.json, with
the llama-server log and the bench's model-call log next to each one.

`report` writes report.md and summary.json there: the pass rate per config and per task, and
mean tokens per task. With --hw (a bench_hw.py result from the target machine), it adds an
estimated wall time per task there: prompt tokens / pp speed + generated tokens / tg speed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.common import (MODELS_DIR, DownloadError, backend_tool,  # noqa: E402
                            download, human_size, runtime_env)

RESULTS = ROOT / "bench" / "results" / "sweep"
HF = "https://huggingface.co"
BASE_PORT = 9100


@dataclass
class Config:
    name: str
    repo: str
    file: str
    args: list[str]
    env: dict[str, str] = field(default_factory=dict)

    @property
    def model_path(self) -> Path:
        return MODELS_DIR / self.file


def load_sweep(path: Path) -> tuple[dict, list[Config]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    defaults = data.get("defaults") or {}
    configs, seen = [], set()
    for c in data["configs"]:
        name = str(c["name"])
        if name in seen:
            raise SystemExit(f"config {name} appears twice")
        seen.add(name)
        repo, _, file = str(c["model"]).rpartition("/")
        if not repo or not file.endswith(".gguf"):
            raise SystemExit(f"{name}: model must be <hf repo>/<file>.gguf, got {c['model']}")
        args = shlex.split(str(c.get("args") or defaults.get("args") or ""))
        args += shlex.split(str(c.get("extra_args") or ""))
        env = {**{str(k): str(v) for k, v in (defaults.get("env") or {}).items()},
               **{str(k): str(v) for k, v in (c.get("env") or {}).items()}}
        configs.append(Config(name, repo, file, args, env))
    return data, configs


def sweep_dir(path: Path, out: str | None) -> Path:
    return Path(out).resolve() if out else RESULTS / Path(path).stem


def pick(configs: list[Config], only: list[str] | None) -> list[Config]:
    if not only:
        return configs
    unknown = set(only) - {c.name for c in configs}
    if unknown:
        raise SystemExit(f"unknown config(s): {', '.join(sorted(unknown))}")
    return [c for c in configs if c.name in only]


# --------------------------------------------------------------------------- fetch

def hf_files(repo: str) -> dict[str, dict]:
    """{file: {size, sha256}} from Hugging Face's public tree API."""
    import httpx
    r = httpx.get(f"{HF}/api/models/{repo}/tree/main", timeout=30, follow_redirects=True,
                  headers={"User-Agent": "smallagent-sweep/0.1"})
    r.raise_for_status()
    return {f["path"]: {"size": f.get("size"), "sha256": (f.get("lfs") or {}).get("oid")}
            for f in r.json() if f.get("type") == "file"}


def cmd_fetch(args) -> int:
    _, configs = load_sweep(args.sweep)
    configs = pick(configs, args.only)
    wanted: dict[str, Config] = {}
    for c in configs:
        wanted.setdefault(c.file, c)
    meta: dict[str, dict] = {}
    for repo in sorted({c.repo for c in wanted.values()}):
        meta[repo] = hf_files(repo)
    todo = []
    for file, c in wanted.items():
        info = meta[c.repo].get(file)
        if info is None:
            raise SystemExit(f"{c.repo} has no file {file}")
        p = c.model_path
        if p.is_file() and p.stat().st_size == info["size"]:
            print(f"  have {file} ({human_size(info['size'])})")
            continue
        todo.append((c, info))
    total = sum(i["size"] for _, i in todo)
    if not todo:
        print("all models present")
        return 0
    print(f"to download: {len(todo)} file(s), {human_size(total)}")
    if args.dry_run:
        for c, i in todo:
            print(f"  {c.repo}/{c.file} {human_size(i['size'])}")
        return 0
    failed = 0
    for c, info in todo:
        print(f"{c.repo}/{c.file}")
        try:
            download(f"{HF}/{c.repo}/resolve/main/{c.file}", c.model_path,
                     sha256=info["sha256"], size=info["size"])
        except DownloadError as e:
            print(f"  failed: {e}")
            failed += 1
    return 1 if failed else 0


# --------------------------------------------------------------------------- run

def find_server(arg: str | None) -> tuple[list[str], dict]:
    """The llama-server command (a list: --server may be a command line, e.g. for a test
    double) and its environment."""
    if arg:
        if os.name == "nt":      # posix mode would eat the backslashes of Windows paths
            parts = [a[1:-1] if len(a) > 1 and a[0] == a[-1] == '"' else a
                     for a in shlex.split(arg, posix=False)]
        else:
            parts = shlex.split(arg)
        return parts, dict(os.environ)
    for b in ("cuda12", "vulkan", "cpu"):
        p = backend_tool(b, "llama-server")
        if p.is_file():
            return [str(p)], runtime_env(b)
    raise SystemExit("no llama-server found: run scripts/cloud/setup.sh or "
                     "`agentctl fetch-runtime`, or pass --server PATH")


def wait_healthy(port: int, proc: subprocess.Popen, timeout_s: float) -> bool:
    import httpx
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(1)
    return False


def job_done(path: Path) -> bool:
    try:
        return bool(json.loads(path.read_text(encoding="utf-8")).get("complete"))
    except (OSError, ValueError):
        return False


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(5)


def run_job(cfg: Config, run: int, slot: int, out_dir: Path, server: list[str], server_env: dict,
            suite: str, tasks: list[str] | None, start_timeout: float) -> dict:
    port = BASE_PORT + slot
    d = out_dir / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    result_file = d / f"run{run}.json"
    work = ROOT / "runtime" / "sweep-work" / f"w{slot}"
    shutil.rmtree(work, ignore_errors=True)
    env = {**server_env, "LLAMA_ARG_CHAT_TEMPLATE_KWARGS": '{"enable_thinking":false}'}
    cmd = [*server, "-m", str(cfg.model_path), "--host", "127.0.0.1", "--port", str(port), *cfg.args]
    t0 = time.monotonic()
    with open(d / f"server-run{run}.log", "w", encoding="utf-8", errors="replace") as slog:
        slog.write(" ".join(cmd) + "\n\n")
        slog.flush()
        proc = subprocess.Popen(cmd, stdout=slog, stderr=subprocess.STDOUT, env=env,
                                stdin=subprocess.DEVNULL)
        try:
            if not wait_healthy(port, proc, start_timeout):
                return {"config": cfg.name, "run": run, "ok": False,
                        "error": f"llama-server did not start (see {d.name}/server-run{run}.log)"}
            bench_env = {**os.environ, **cfg.env, "SMALLAGENT_SWAP_URL": f"http://127.0.0.1:{port}",
                         "PYTHONIOENCODING": "utf-8"}
            bench_env.pop("SMALLAGENT_PROFILE", None)
            bcmd = [sys.executable, "-u", str(ROOT / "bench" / "run.py"), "--suite", suite,
                    "--out", str(result_file), "--work-dir", str(work),
                    "--log", str(d / f"calls-run{run}.log")]
            for t in tasks or []:
                bcmd += ["--task", t]
            with open(d / f"bench-run{run}.out", "w", encoding="utf-8", errors="replace") as bout:
                rc = subprocess.run(bcmd, stdout=bout, stderr=subprocess.STDOUT, env=bench_env,
                                    cwd=ROOT, stdin=subprocess.DEVNULL).returncode
        finally:
            stop(proc)
    shutil.rmtree(work, ignore_errors=True)
    if not job_done(result_file):
        return {"config": cfg.name, "run": run, "ok": False,
                "error": f"bench exited {rc} without complete results (see {d.name}/bench-run{run}.out)"}
    data = json.loads(result_file.read_text(encoding="utf-8"))
    passed = sum(r["pass"] for r in data["results"])
    return {"config": cfg.name, "run": run, "ok": True, "passed": passed,
            "tasks": len(data["results"]), "wall_s": time.monotonic() - t0}


def machine_info(server: list[str], env: dict) -> dict:
    info = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "platform": platform.platform(),
            "python": platform.python_version(), "server": " ".join(server)}
    try:
        info["llama_server_version"] = subprocess.run(
            [*server, "--version"], capture_output=True, text=True, timeout=30, env=env,
            stdin=subprocess.DEVNULL).stderr.strip()[-300:]
    except (OSError, subprocess.TimeoutExpired) as e:
        info["llama_server_version"] = f"unknown ({e})"
    try:
        info["gpus"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        info["gpus"] = []
    return info


def cmd_run(args) -> int:
    data, configs = load_sweep(args.sweep)
    configs = pick(configs, args.only)
    missing = [c.file for c in configs if not c.model_path.is_file()]
    if missing:
        raise SystemExit("missing models (run `sweep.py fetch` first): " + ", ".join(sorted(set(missing))))
    server, server_env = find_server(args.server)
    out_dir = sweep_dir(args.sweep, args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = machine_info(server, server_env)
    meta.update({"sweep": str(args.sweep), "runs": args.runs, "parallel": args.parallel,
                 "configs": [c.name for c in configs], "tasks": args.task or "all"})
    (out_dir / f"machine-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(meta, indent=1))
    print(f"llama-server: {meta['llama_server_version'].splitlines()[-1] if meta['llama_server_version'] else '?'}")
    print(f"GPU: {', '.join(meta['gpus']) or 'none found'}")

    jobs = [(c, r) for r in range(1, args.runs + 1) for c in configs]
    todo = [(c, r) for c, r in jobs if not job_done(out_dir / c.name / f"run{r}.json")]
    print(f"{len(jobs)} jobs ({len(configs)} configs x {args.runs} runs), {len(jobs) - len(todo)} already "
          f"done, {len(todo)} to run, {args.parallel} at a time -> {out_dir}", flush=True)
    if not todo:
        return 0
    q: queue.Queue = queue.Queue()
    for j in todo:
        q.put(j)
    lock = threading.Lock()
    done, failures, t0 = [0], [], time.monotonic()
    suite = data.get("suite", "m4")

    def worker(slot: int) -> None:
        while True:
            try:
                cfg, run = q.get_nowait()
            except queue.Empty:
                return
            r = run_job(cfg, run, slot, out_dir, server, server_env, suite, args.task, args.start_timeout)
            with lock:
                done[0] += 1
                elapsed = time.monotonic() - t0
                eta = elapsed / done[0] * (len(todo) - done[0])
                if r["ok"]:
                    msg = f"{r['passed']}/{r['tasks']} passed in {r['wall_s']:.0f} s"
                else:
                    failures.append(r)
                    msg = "FAILED: " + r["error"]
                print(f"[{done[0]}/{len(todo)}] {cfg.name} run {run}: {msg}  "
                      f"(elapsed {elapsed / 60:.0f} min, ~{eta / 60:.0f} min left)", flush=True)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.parallel)]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(1)
    except KeyboardInterrupt:
        print("\ninterrupted: finished jobs are kept; run the same command again to resume")
        return 130
    print(f"\ndone in {(time.monotonic() - t0) / 60:.0f} min; {len(failures)} job(s) failed")
    write_report(args.sweep, out_dir, configs, None)
    return 1 if failures else 0


# --------------------------------------------------------------------------- report

def load_runs(out_dir: Path, cfg: Config) -> list[dict]:
    runs = []
    for p in sorted((out_dir / cfg.name).glob("run*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("complete"):
            runs.append(d)
    return runs


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def summarize(cfg: Config, runs: list[dict]) -> dict:
    rows = [r for run in runs for r in run["results"]]
    per_task: dict[str, list[bool]] = {}
    for r in rows:
        per_task.setdefault(r["task"], []).append(bool(r["pass"]))
    return {
        "config": cfg.name, "model": f"{cfg.repo}/{cfg.file}", "runs": len(runs),
        "task_runs": len(rows), "passed": sum(r["pass"] for r in rows),
        "pass_rate": (sum(r["pass"] for r in rows) / len(rows)) if rows else None,
        "per_task": {t: f"{sum(v)}/{len(v)}" for t, v in sorted(per_task.items())},
        "mean_wall_s": round(_mean([r["wall_s"] for r in rows]), 1),
        "mean_prompt_tokens": round(_mean([r["prompt_tokens"] + r.get("plan_prompt_tokens", 0) for r in rows])),
        "mean_generated_tokens": round(_mean([r["generated_tokens"] + r.get("plan_generated_tokens", 0) for r in rows])),
        "mean_plan_generated_tokens": round(_mean([r.get("plan_generated_tokens", 0) for r in rows])),
        "escalated_tasks": sum(1 for r in rows if r.get("max_escalation")),
        "own_checks_failed_at_end": sum(1 for r in rows if r.get("verify_ok") is False),
        "fa": "off" if "off" in _flag(cfg.args, "-fa") else "on",
    }


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else ""


def estimates(s: dict, cfg: Config, hw: dict) -> list[tuple[str, float]]:
    """(backend, estimated seconds per task) on the machine hw.json was measured on, for the
    same model file and flash-attention setting. Ignores model loading and check runs."""
    out = []
    for r in hw.get("runs", []):
        if r.get("file") != cfg.file or not r.get("ok") or r.get("fa", "on") != s["fa"]:
            continue
        pp, tg = r.get("pp_ts") or 0, r.get("tg_ts") or 0
        if pp > 0 and tg > 0:
            out.append((r["backend"], s["mean_prompt_tokens"] / pp + s["mean_generated_tokens"] / tg))
    return sorted(out, key=lambda x: x[1])


def write_report(sweep: Path, out_dir: Path, configs: list[Config], hw_path: str | None) -> Path:
    hw = json.loads(Path(hw_path).read_text(encoding="utf-8")) if hw_path else None
    sums = [summarize(c, load_runs(out_dir, c)) for c in configs]
    lines = [f"# Sweep report: {Path(sweep).name}", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} from {out_dir}. Pass rate = passed task runs "
             "/ all task runs. Tokens are means per task, planning included. Wall time is on the "
             "machine that ran the sweep, so it says nothing about the target hardware.", "",
             "| Config | Runs | Pass rate | Escalated | Checks still failing | Prompt tok | Generated tok "
             "(plan) | Wall here |", "|---|---|---|---|---|---|---|---|"]
    for s in sums:
        rate = f"{100 * s['pass_rate']:.0f}% ({s['passed']}/{s['task_runs']})" if s["pass_rate"] is not None else "-"
        lines.append(f"| {s['config']} | {s['runs']} | {rate} | {s['escalated_tasks']} | "
                     f"{s['own_checks_failed_at_end']} | {s['mean_prompt_tokens']} | "
                     f"{s['mean_generated_tokens']} ({s['mean_plan_generated_tokens']}) | {s['mean_wall_s']:.0f} s |")
    tasks = sorted({t for s in sums for t in s["per_task"]})
    if tasks:
        lines += ["", "## Per task (passed / runs)", "",
                  "| Config | " + " | ".join(tasks) + " |", "|---|" + "---|" * len(tasks)]
        for s in sums:
            lines.append(f"| {s['config']} | " + " | ".join(s["per_task"].get(t, "-") for t in tasks) + " |")
    if hw:
        gpu = ", ".join(g.get("name", "?") for g in hw.get("hardware", {}).get("gpus", [])) or "no GPU"
        lines += ["", f"## Estimated wall time per task on {hw.get('hardware', {}).get('cpu_name', '?')} / {gpu}",
                  "", "prompt tokens / pp t/s + generated tokens / tg t/s, from that machine's llama-bench "
                  "(same file, same -fa). It leaves out model loading, checks and the orchestrator's own "
                  "time; check a config's estimate against a real run there before relying on it.", "",
                  "| Config | Estimates (fastest first) |", "|---|---|"]
        for s, c in zip(sums, configs):
            est = estimates(s, c, hw)
            lines.append(f"| {s['config']} | " + (", ".join(f"{b} {sec / 60:.1f} min" for b, sec in est)
                                                  or "not in hw.json") + " |")
            s["estimated_s"] = {b: round(sec) for b, sec in est}
    out = out_dir / "report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(sums, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return out


def cmd_report(args) -> int:
    _, configs = load_sweep(args.sweep)
    out_dir = sweep_dir(args.sweep, args.out)
    path = write_report(args.sweep, out_dir, pick(configs, args.only), args.hw)
    print(path.read_text(encoding="utf-8"))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "run", "report"):
        p = sub.add_parser(name)
        p.add_argument("sweep", type=Path, help="the sweep file, e.g. bench/sweep/m6.yaml")
        p.add_argument("--only", action="append", help="only this config (repeatable)")
        p.add_argument("--out", help="results folder (default: bench/results/sweep/<sweep name>)")
        if name == "fetch":
            p.add_argument("--dry-run", action="store_true")
        if name == "run":
            p.add_argument("--runs", type=int, default=3, help="repeats per config (default 3)")
            p.add_argument("--parallel", type=int, default=1, help="jobs at once (default 1)")
            p.add_argument("--task", action="append", help="only this bench task (repeatable)")
            p.add_argument("--server", help="llama-server binary (default: runtime/llama.cpp/<backend>)")
            p.add_argument("--start-timeout", type=float, default=600, help="seconds to wait for llama-server")
        if name == "report":
            p.add_argument("--hw", help="a bench_hw.py result (hw.json) from the target machine")
    args = ap.parse_args(argv)
    return {"fetch": cmd_fetch, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
