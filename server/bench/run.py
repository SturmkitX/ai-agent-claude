"""Bench runner (PLAN §9): run tasks through the smart pipeline against the live stack.

    python bench/run.py                          # every task in bench/tasks/m4.yaml
    python bench/run.py --task rename-symbol     # one task (repeatable)
    python bench/run.py --baseline               # run the checks on the untouched fixture:
                                                 # every task should FAIL (checks are honest)

Each task: copy the fixture repo to runtime/bench-work/<task>/, run the smart pipeline in
propose mode on it, write the proposed files into the copy, then run the fixture's tests and
the task's check script. Needs `agentctl up --profile <name> --detach` first.

Metrics per task: pass, wall time, prompt and generated tokens, subtasks done, edit retries,
model swaps (llama-swap loads during the task), how edits matched, whether the orchestrator's own
checks passed (M5) and the escalation level each subtask reached. The pipeline always runs in
propose mode here (SMALLAGENT_MODE is ignored), so the fixture copy is written only by this script. Results go to
bench/results/<suite>_bench.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orchestrator import pipeline  # noqa: E402
from orchestrator.config import Settings  # noqa: E402
from orchestrator.context.engine import Workspace  # noqa: E402
from orchestrator.context.ranker import parse_request  # noqa: E402
from orchestrator.llm import LlamaSwap  # noqa: E402

TASKS_DIR = ROOT / "bench" / "tasks"
WORK_DIR = ROOT / "runtime" / "bench-work"


def load_suite(name: str) -> dict:
    return yaml.safe_load((TASKS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def fresh_copy(suite: dict, task: str) -> Path:
    src = TASKS_DIR / suite["repo"]
    dest = WORK_DIR / task
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return dest


def run_cmd(cmd: str | list[str], cwd: Path, timeout: float = 120) -> tuple[bool, str]:
    args = cmd.split() if isinstance(cmd, str) else cmd
    if args and args[0] == "python":
        args = [sys.executable, *args[1:]]
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout} s"
    out = (p.stdout + p.stderr).strip()
    return p.returncode == 0, out[-1500:]


def check_task(suite: dict, task: dict, repo: Path) -> dict:
    tests_ok, tests_out = run_cmd(suite["test"], repo)
    check = TASKS_DIR / "checks" / task["check"]
    check_ok, check_out = run_cmd([sys.executable, str(check)], repo, timeout=60)
    return {"tests_ok": tests_ok, "check_ok": check_ok,
            "tests_out": "" if tests_ok else tests_out, "check_out": "" if check_ok else check_out}


async def swap_loads(llm: LlamaSwap) -> dict[str, str]:
    return await llm.running()


async def run_task(suite: dict, task: dict, settings: Settings, llm: LlamaSwap) -> dict:
    repo = fresh_copy(suite, task["name"])
    ws = Workspace(repo, WORK_DIR / "index" / task["name"])
    ws.refresh(force=True)
    request = task["request"]
    info = parse_request(request)
    before = await swap_loads(llm)
    t0 = time.monotonic()
    progress: list[str] = []
    result = None
    async for ev in pipeline.smart({"model": "smart"}, request, ws, info, llm, settings):
        if isinstance(ev, pipeline.Progress):
            line = f"[{time.monotonic() - t0:6.0f}s] {ev.text}"
            progress.append(line)
            print("   ", line, flush=True)
        elif isinstance(ev, pipeline.Result):
            result = ev
    wall = time.monotonic() - t0
    after = await swap_loads(llm)
    ws.close()

    files = result.files if result else {}
    for path, (_, new) in files.items():
        p = repo / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(new, encoding="utf-8", newline="")
    checks = check_task(suite, task, repo)

    prompt = gen = retries = 0
    hows: dict[str, int] = {}
    subtasks = []
    plan_prompt = sum(int(t.get("prompt_n") or 0) for t in (result.plan_timings if result else []))
    plan_gen = sum(int(t.get("predicted_n") or 0) for t in (result.plan_timings if result else []))
    for r in (result.results if result else []):
        for t in r.timings:
            prompt += int(t.get("prompt_n") or 0)
            # a stream we stopped early has no timings, only an estimate
            gen += int(t.get("predicted_n") or t.get("predicted_n_est") or 0)
        retries += max(0, r.attempts - 1)
        for a in r.applied:
            hows[a.how] = hows.get(a.how, 0) + 1
        subtasks.append({"id": r.subtask.id, "kind": r.subtask.kind, "files": r.subtask.files,
                         "goal": r.subtask.goal, "ok": r.ok, "attempts": r.attempts,
                         "error": r.error, "prompt_tokens_est": r.prompt_tokens,
                         "escalation": r.level})
    plan = result.plan.to_dict() if result and result.plan else None
    return {
        "task": task["name"], "kind": task.get("kind", ""),
        "pass": checks["tests_ok"] and checks["check_ok"], **checks,
        "wall_s": round(wall, 1), "prompt_tokens": prompt, "generated_tokens": gen,
        "plan_prompt_tokens": plan_prompt, "plan_generated_tokens": plan_gen,
        "subtasks_ok": sum(1 for s in subtasks if s["ok"]),
        "subtasks": subtasks, "plan": plan, "edit_retries": retries, "matches": hows,
        "files_changed": sorted(files),
        "swaps": sorted(m for m, st in after.items() if before.get(m) != st and st == "ready"),
        "verify_ok": (result.verify.ok if result and result.verify else None),
        "verify": (result.verify.summary() if result and result.verify else ""),
        "max_escalation": max((s["escalation"] for s in subtasks), default=0),
        "progress": progress,
    }


def baseline(suite: dict, tasks: list[dict]) -> int:
    bad = 0
    for task in tasks:
        repo = fresh_copy(suite, task["name"])
        c = check_task(suite, task, repo)
        state = "fails (good)" if not c["check_ok"] else "PASSES on the untouched fixture (bad check)"
        bad += c["check_ok"]
        print(f"{task['name']:24} tests {'ok' if c['tests_ok'] else 'FAIL'}; check {state}")
    return 1 if bad else 0


async def main_async(args) -> int:
    suite = load_suite(args.suite)
    tasks = [t for t in suite["tasks"] if not args.task or t["name"] in args.task]
    if not tasks:
        print("no such task")
        return 2
    if args.baseline:
        return baseline(suite, tasks)
    settings = Settings.load()
    settings.mode = "propose"          # this script writes the result into the copy itself
    settings.skills_dir = None         # the user's own skills must not change bench results
    llm = LlamaSwap(settings.swap_url, settings.timeout_s)
    if not await llm.running() and not await _reachable(llm):
        print(f"llama-swap is not reachable at {settings.swap_url}: run `agentctl up --profile <name> --detach`")
        return 2
    out_path = results_path(args.out or args.suite + "_bench")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        for task in tasks:
            print(f"== {task['name']}: {task['request']}", flush=True)
            r = await run_task(suite, task, settings, llm)
            results.append(r)
            print(f"   {'PASS' if r['pass'] else 'FAIL'} in {r['wall_s']} s; "
                  f"{r['subtasks_ok']}/{len(r['subtasks'])} subtasks; prompt {r['prompt_tokens']} tok, "
                  f"generated {r['generated_tokens']} tok; files {r['files_changed']}; "
                  f"own checks {r['verify'] or 'none'}; escalation {r['max_escalation']}", flush=True)
            if not r["pass"]:
                print("   " + (r["check_out"] or r["tests_out"]).replace("\n", "\n   ")[-800:])
            out_path.write_text(json.dumps({"profile": settings.profile, "settings": {
                "plan_thinking": settings.plan_thinking, "plan_thinking_budget": settings.plan_thinking_budget,
                "code_context_tokens": settings.code_context_tokens}, "complete": len(results) == len(tasks),
                "results": results}, indent=2), encoding="utf-8")
    finally:
        await llm.aclose()
    passed = sum(r["pass"] for r in results)
    print(f"\n{passed}/{len(results)} passed; wrote {out_path}")
    return 0


def results_path(out: str) -> Path:
    """`--out`: a bare name goes to bench/results/<name>.json; anything with a folder or a
    .json suffix is a path of its own (the sweep gives each run its own file)."""
    if "/" in out or "\\" in out or out.endswith(".json"):
        p = Path(out)
        return p if p.suffix == ".json" else p.with_suffix(".json")
    return ROOT / "bench" / "results" / f"{out}.json"


async def _reachable(llm: LlamaSwap) -> bool:
    try:
        r = await llm._client.get("/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="m4")
    ap.add_argument("--task", action="append", help="run only this task (repeatable)")
    ap.add_argument("--out", help="results file name in bench/results/, without .json "
                                  "(default: <suite>_bench)")
    ap.add_argument("--work-dir", help="where task copies and indexes go (default: runtime/bench-work); "
                                       "parallel runs need one each")
    ap.add_argument("--log", help="model-call log (default: runtime/logs/bench.log)")
    ap.add_argument("--baseline", action="store_true", help="check the untouched fixture: all should fail")
    args = ap.parse_args(argv)
    global WORK_DIR
    if args.work_dir:
        WORK_DIR = Path(args.work_dir).resolve()
    log_path = Path(args.log) if args.log else ROOT / "runtime" / "logs" / "bench.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(log_path, encoding="utf-8")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
