"""Start, stop and inspect the stack: llama-swap (:8080) and the orchestrator (:8700).

    agentctl up --profile gpu-4g            # foreground; Ctrl+C stops everything
    agentctl up --profile gpu-4g --detach   # background; logs in runtime/logs/
    agentctl up --profile gpu-4g --no-orchestrator
    agentctl up --profile gpu-4g -d --workspace ~/code/myproject   # the project to index and plan in
    agentctl status
    agentctl down
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import render_swap_config  # noqa: E402
from scripts.common import (IS_WINDOWS, ROOT, RUNTIME_DIR, load_profile, model_path,  # noqa: E402
                            profile_server_bin)
from scripts.fetch_llamaswap import swap_binary  # noqa: E402

PID_FILE = RUNTIME_DIR / "llama-swap.pid"
LOG_FILE = RUNTIME_DIR / "logs" / "llama-swap.log"
ORCH_PID_FILE = RUNTIME_DIR / "orchestrator.pid"
ORCH_LOG = RUNTIME_DIR / "logs" / "orchestrator.out.log"
ORCH_HOST, ORCH_PORT = "127.0.0.1", 8700
ORCH_URL = f"http://{ORCH_HOST}:{ORCH_PORT}"


def base_url() -> str:
    return "http://" + render_swap_config.listen_address()


def check_ready(profile_name: str, include_optional: bool) -> list[str]:
    """Problems that would stop the stack from starting."""
    problems = []
    if not swap_binary().is_file():
        problems.append("llama-swap is not installed: run `agentctl fetch-swap`")
    profile = load_profile(profile_name)
    for role, m in profile["models"].items():
        if m.get("optional") and not include_optional and not model_path(m).is_file():
            continue
        if not model_path(m).is_file():
            problems.append(f"{role}: model {m['file']} is missing: run "
                            f"`agentctl fetch-models --profile {profile_name}`")
        if not profile_server_bin(profile, m["backend"]).is_file():
            problems.append(f"{role}: no {m['backend']} llama-server: run "
                            f"`agentctl fetch-runtime --backend {m['backend']}`")
    return problems


def read_pid(pid_file: Path = PID_FILE) -> dict | None:
    if not pid_file.is_file():
        return None
    try:
        info = json.loads(pid_file.read_text())
    except json.JSONDecodeError:
        return None
    return info if info.get("pid") and pid_alive(info["pid"]) else None


def pid_alive(pid: int) -> bool:
    if IS_WINDOWS:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def get_json(path: str, timeout: float = 3.0):
    import httpx
    r = httpx.get(base_url() + path, timeout=timeout)
    r.raise_for_status()
    return r.json() if "json" in r.headers.get("content-type", "") else r.text


def wait_healthy(timeout_s: float, preload: list[str]) -> bool:
    """Wait for llama-swap, then for the preloaded models to be ready."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            get_json("/health")
            running = {m.get("model"): m.get("state") for m in get_json("/running").get("running", [])}
            if all(running.get(p) == "ready" for p in preload):
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def orchestrator_cmd() -> list[str]:
    return [sys.executable, "-m", "orchestrator.server", "--host", ORCH_HOST, "--port", str(ORCH_PORT)]


def orchestrator_env(profile: str, workspace: str | None = None) -> dict[str, str]:
    env = {**os.environ, "SMALLAGENT_PROFILE": profile,
           "SMALLAGENT_SWAP_URL": base_url(), "PYTHONUNBUFFERED": "1"}
    if workspace:
        env["SMALLAGENT_WORKSPACE"] = str(Path(workspace).expanduser().resolve())
    return env


def start_detached(cmd: list[str], log_path: Path, **kw) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("ab")
    kwargs: dict = {"stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL, **kw}
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def wait_orchestrator(timeout_s: float) -> bool:
    import httpx
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{ORCH_URL}/health", timeout=2).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    return False


def cmd_up(args) -> int:
    if (info := read_pid()) is not None:
        print(f"llama-swap is already running (pid {info['pid']}, profile {info['profile']}). "
              "Run `agentctl down` first.")
        return 1
    problems = check_ready(args.profile, args.include_optional)
    if args.workspace and not Path(args.workspace).expanduser().is_dir():
        problems.append(f"--workspace {args.workspace} is not a folder")
    if problems:
        print("Cannot start:\n" + "\n".join(f"  - {p}" for p in problems))
        return 1
    config = render_swap_config.render(args.profile, args.include_optional)
    path = render_swap_config.write(config, args.profile)
    preload = config.get("hooks", {}).get("on_startup", {}).get("preload", [])
    cmd = [str(swap_binary()), "-config", str(path), "-listen", render_swap_config.listen_address()]
    print(f"profile {args.profile}: models {', '.join(config['models'])}; llama-swap on {base_url()}")
    # Written first: the orchestrator reads the active profile from it.
    PID_FILE.write_text(json.dumps({"pid": None, "profile": args.profile}))

    if not args.detach:
        orch = None
        if not args.no_orchestrator:
            orch = subprocess.Popen(orchestrator_cmd(), cwd=ROOT, env=orchestrator_env(args.profile, args.workspace))
            print(f"orchestrator on {ORCH_URL}")
        try:
            return subprocess.call(cmd)
        except KeyboardInterrupt:
            return 0
        finally:
            if orch is not None:
                orch.terminate()
            PID_FILE.unlink(missing_ok=True)

    proc = start_detached(cmd, LOG_FILE)
    PID_FILE.write_text(json.dumps({"pid": proc.pid, "profile": args.profile}))
    print(f"started llama-swap (pid {proc.pid}), log: {LOG_FILE}")
    ok = True
    if not args.no_orchestrator:
        orch = start_detached(orchestrator_cmd(), ORCH_LOG, cwd=ROOT, env=orchestrator_env(args.profile, args.workspace))
        ORCH_PID_FILE.write_text(json.dumps({"pid": orch.pid, "profile": args.profile}))
        print(f"started orchestrator (pid {orch.pid}) on {ORCH_URL}, log: {ORCH_LOG}")
        if not wait_orchestrator(30):
            print(f"orchestrator not answering after 30 s; see {ORCH_LOG}")
            ok = False
    if wait_healthy(args.wait, preload):
        print("ready" + (f" (preloaded: {', '.join(preload)})" if preload else ""))
        return 0 if ok else 1
    print(f"llama-swap not ready after {args.wait} s; see {LOG_FILE}")
    return 1


def stop_pid(pid: int) -> None:
    if IS_WINDOWS:
        # /T also stops children (llama-swap's llama-server processes).
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        pass
    for _ in range(20):
        if not pid_alive(pid):
            break
        time.sleep(0.5)


def cmd_down(_args) -> int:
    for name, pid_file in (("orchestrator", ORCH_PID_FILE), ("llama-swap", PID_FILE)):
        info = read_pid(pid_file)
        if info is None:
            print(f"{name} is not running.")
        else:
            stop_pid(info["pid"])
            print(f"stopped {name} (pid {info['pid']})")
        pid_file.unlink(missing_ok=True)
    return 0


def process_memory_mb(image: str) -> list[tuple[int, float]]:
    """(pid, resident MB) for processes with this executable name."""
    out = []
    if IS_WINDOWS:
        text = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {image}.exe", "/FO", "CSV", "/NH"],
                              capture_output=True, text=True).stdout
        for row in csv.reader(io.StringIO(text)):
            if len(row) >= 5 and row[1].isdigit():
                kb = int("".join(c for c in row[4] if c.isdigit()) or 0)
                out.append((int(row[1]), kb / 1024))
    else:
        text = subprocess.run(["ps", "-C", image, "-o", "pid=,rss="], capture_output=True, text=True).stdout
        for line in text.split("\n"):
            parts = line.split()
            if len(parts) == 2:
                out.append((int(parts[0]), int(parts[1]) / 1024))
    return out


def gpu_memory_used_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def cmd_status(_args) -> int:
    info = read_pid()
    try:
        running = get_json("/running").get("running", [])
    except Exception:
        print("llama-swap: not reachable at " + base_url()
              + (f" (pid file says {info['pid']})" if info else ""))
        return 1
    print(f"llama-swap: {base_url()}" + (f" (pid {info['pid']}, profile {info['profile']})" if info else ""))
    for m in running:
        print(f"  {m.get('model')}: {m.get('state')}")
    if not running:
        print("  no models loaded")
    mem = process_memory_mb("llama-server")
    total = sum(mb for _, mb in mem)
    for pid, mb in mem:
        print(f"  llama-server pid {pid}: {mb:.0f} MB resident")
    print(f"  total llama-server RAM: {total:.0f} MB")
    vram = gpu_memory_used_mb()
    if vram is not None:
        print(f"  GPU memory in use (all processes): {vram} MB")

    orch = read_pid(ORCH_PID_FILE)
    try:
        import httpx
        ok = httpx.get(f"{ORCH_URL}/health", timeout=3).status_code == 200
    except Exception:
        ok = False
    line = f"orchestrator: {ORCH_URL} {'up' if ok else 'not reachable'}"
    if orch:
        mb = pid_memory_mb(orch["pid"])
        line += f" (pid {orch['pid']}" + (f", {mb:.0f} MB resident)" if mb is not None else ")")
    print(line)
    return 0


def pid_memory_mb(pid: int) -> float | None:
    """Resident memory (working set / RSS) of a process and its direct children, in MB.
    Children matter on Windows: a venv's python.exe is a launcher that runs the real
    interpreter as a child process."""
    if IS_WINDOWS:
        script = (f"Get-CimInstance Win32_Process | Where-Object {{ $_.ProcessId -eq {pid} "
                  f"-or $_.ParentProcessId -eq {pid} }} | Measure-Object WorkingSetSize -Sum "
                  "| ForEach-Object { $_.Sum }")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out) / 1024 ** 2 if out.isdigit() and int(out) else None
    text = subprocess.run(["ps", "-o", "rss=", "--pid", str(pid), "--ppid", str(pid)],
                          capture_output=True, text=True).stdout
    vals = [int(v) for v in text.split() if v.isdigit()]
    return sum(vals) / 1024 if vals else None


def main(argv: list[str] | None = None, command: str | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if command == "up":
        ap.add_argument("--profile", required=True)
        ap.add_argument("--detach", "-d", action="store_true")
        ap.add_argument("--include-optional", action="store_true")
        ap.add_argument("--no-orchestrator", action="store_true",
                        help="start only llama-swap (clients talk to the models directly)")
        ap.add_argument("--wait", type=float, default=180, help="seconds to wait for readiness (--detach)")
        ap.add_argument("--workspace", "-w", default=os.environ.get("SMALLAGENT_WORKSPACE"),
                        help="project folder the orchestrator indexes and plans in (default: "
                             "found from the paths Continue sends)")
    args = ap.parse_args(argv)
    return {"up": cmd_up, "down": cmd_down, "status": cmd_status}[command](args)
