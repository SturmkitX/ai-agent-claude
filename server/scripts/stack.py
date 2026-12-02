"""Start, stop and inspect the llama-swap stack.

    agentctl up --profile gpu-4g            # foreground; Ctrl+C stops everything
    agentctl up --profile gpu-4g --detach   # background; logs in runtime/logs/llama-swap.log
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
from scripts.common import (IS_WINDOWS, RUNTIME_DIR, load_profile, model_path,  # noqa: E402
                            profile_server_bin)
from scripts.fetch_llamaswap import swap_binary  # noqa: E402

PID_FILE = RUNTIME_DIR / "llama-swap.pid"
LOG_FILE = RUNTIME_DIR / "logs" / "llama-swap.log"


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


def read_pid() -> dict | None:
    if not PID_FILE.is_file():
        return None
    try:
        info = json.loads(PID_FILE.read_text())
    except json.JSONDecodeError:
        return None
    return info if pid_alive(info["pid"]) else None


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


def cmd_up(args) -> int:
    if (info := read_pid()) is not None:
        print(f"llama-swap is already running (pid {info['pid']}, profile {info['profile']}). "
              "Run `agentctl down` first.")
        return 1
    problems = check_ready(args.profile, args.include_optional)
    if problems:
        print("Cannot start:\n" + "\n".join(f"  - {p}" for p in problems))
        return 1
    config = render_swap_config.render(args.profile, args.include_optional)
    path = render_swap_config.write(config, args.profile)
    preload = config.get("hooks", {}).get("on_startup", {}).get("preload", [])
    cmd = [str(swap_binary()), "-config", str(path), "-listen", render_swap_config.listen_address()]
    print(f"profile {args.profile}: models {', '.join(config['models'])}; listening on {base_url()}")

    if not args.detach:
        try:
            return subprocess.call(cmd)
        except KeyboardInterrupt:
            return 0

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    log = LOG_FILE.open("ab")
    kwargs: dict = {"stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    PID_FILE.write_text(json.dumps({"pid": proc.pid, "profile": args.profile}))
    print(f"started llama-swap (pid {proc.pid}), log: {LOG_FILE}")
    if wait_healthy(args.wait, preload):
        print("ready" + (f" (preloaded: {', '.join(preload)})" if preload else ""))
        return 0
    print(f"not ready after {args.wait} s; see {LOG_FILE}")
    return 1


def cmd_down(_args) -> int:
    info = read_pid()
    if info is None:
        print("llama-swap is not running.")
        PID_FILE.unlink(missing_ok=True)
        return 0
    pid = info["pid"]
    if IS_WINDOWS:
        # /T also stops the llama-server children.
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass
        for _ in range(20):
            if not pid_alive(pid):
                break
            time.sleep(0.5)
    PID_FILE.unlink(missing_ok=True)
    print(f"stopped llama-swap (pid {pid})")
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
    return 0


def main(argv: list[str] | None = None, command: str | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if command == "up":
        ap.add_argument("--profile", required=True)
        ap.add_argument("--detach", "-d", action="store_true")
        ap.add_argument("--include-optional", action="store_true")
        ap.add_argument("--wait", type=float, default=180, help="seconds to wait for readiness (--detach)")
    args = ap.parse_args(argv)
    return {"up": cmd_up, "down": cmd_down, "status": cmd_status}[command](args)
