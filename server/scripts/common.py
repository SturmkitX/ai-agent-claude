"""Shared helpers for the smallagent scripts: paths, profiles, verified downloads."""

from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = ROOT / "profiles"
MODELS_DIR = ROOT / "models"
RUNTIME_DIR = ROOT / "runtime"
LLAMACPP_DIR = RUNTIME_DIR / "llama.cpp"
BENCH_RESULTS_DIR = ROOT / "bench" / "results"

# Downloads above this size need explicit confirmation (or --yes).
LARGE_FILE_BYTES = 500 * 1024 * 1024

BACKENDS = ("cpu", "cuda12", "vulkan")
GPU_BACKENDS = ("cuda12", "vulkan")

IS_WINDOWS = sys.platform == "win32"


# --------------------------------------------------------------------------- profiles

def list_profiles() -> list[str]:
    return sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))


def load_profile(name: str) -> dict[str, Any]:
    path = PROFILES_DIR / f"{name}.yaml"
    if not path.is_file():
        raise SystemExit(f"unknown profile {name!r}; available: {', '.join(list_profiles())}")
    with path.open(encoding="utf-8") as f:
        profile = yaml.safe_load(f)
    for role, model in profile.get("models", {}).items():
        for key in ("repo", "file", "sha256", "backend"):
            if key not in model:
                raise SystemExit(f"profile {name}: model {role!r} is missing {key!r}")
    return profile


def model_path(model: dict[str, Any]) -> Path:
    return MODELS_DIR / model["file"]


def model_url(model: dict[str, Any]) -> str:
    revision = model.get("revision", "main")
    return f"https://huggingface.co/{model['repo']}/resolve/{revision}/{model['file']}"


# --------------------------------------------------------------------------- binaries

def exe(path: Path) -> Path:
    """Add the platform's executable suffix."""
    if IS_WINDOWS and path.suffix.lower() != ".exe":
        return path.with_name(path.name + ".exe")
    return path


def backend_dir(backend: str) -> Path:
    return LLAMACPP_DIR / backend


def backend_tool(backend: str, tool: str) -> Path:
    """Path of a llama.cpp tool (llama-server, llama-bench, ...) for a backend."""
    return exe(backend_dir(backend) / tool)


def profile_server_bin(profile: dict[str, Any], backend: str) -> Path:
    rel = profile.get("llama_server_bin", {}).get(backend)
    if rel is None:
        raise SystemExit(f"profile {profile['name']} has no llama_server_bin for backend {backend!r}")
    return exe(ROOT / rel)


def installed_backends() -> list[str]:
    return [b for b in BACKENDS if backend_tool(b, "llama-server").is_file()]


def runtime_env(backend: str) -> dict[str, str]:
    """Environment for running a backend's binaries.

    The prebuilt Windows CUDA builds need the CUDA 12 runtime DLLs. If a CUDA 12
    toolkit is installed, its bin/ provides them, so the cudart bundle is optional.
    """
    env = dict(os.environ)
    if backend == "cuda12":
        cuda_bin = cuda12_toolkit_bin()
        if cuda_bin:
            env["PATH"] = str(cuda_bin) + os.pathsep + env.get("PATH", "")
    return env


def cuda12_toolkit_bin() -> Path | None:
    """bin/ of an installed CUDA 12.x toolkit that has the runtime + cuBLAS DLLs."""
    candidates = []
    for var in ("CUDA_PATH",) + tuple(k for k in os.environ if k.startswith("CUDA_PATH_V12")):
        if os.environ.get(var):
            candidates.append(Path(os.environ[var]))
    for root in candidates:
        if "v12" not in root.name and not root.name.startswith("12"):
            continue
        b = root / "bin"
        if IS_WINDOWS:
            if (b / "cudart64_12.dll").is_file() and (b / "cublas64_12.dll").is_file():
                return b
        elif b.is_dir():
            return b
    return None


# --------------------------------------------------------------------------- misc

def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GB"


def confirm(prompt: str, assume_yes: bool = False) -> bool:
    if assume_yes:
        print(f"{prompt} [y/N] y (--yes)")
        return True
    if not sys.stdin.isatty():
        print(f"{prompt} -> refusing: not a terminal (pass --yes to confirm)")
        return False
    answer = input(f"{prompt} [y/N] ").strip().lower()
    return answer in ("y", "yes")


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


class DownloadError(RuntimeError):
    pass


def download(url: str, dest: Path, *, sha256: str | None = None,
             size: int | None = None, quiet: bool = False) -> Path:
    """Stream url to dest, resuming a previous .partial file, then verify.

    The file only appears at dest once its size and sha256 (when given) match.
    """
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    if size is not None and offset > size:
        partial.unlink()
        offset = 0

    headers = {"User-Agent": "smallagent-fetch/0.1"}
    if offset and (size is None or offset < size):
        headers["Range"] = f"bytes={offset}-"

    if size is None or offset < size:
        with httpx.stream("GET", url, headers=headers, follow_redirects=True,
                          timeout=httpx.Timeout(30.0, read=120.0)) as r:
            if r.status_code == 416:  # already complete
                pass
            elif r.status_code not in (200, 206):
                raise DownloadError(f"GET {url} -> HTTP {r.status_code}")
            else:
                if r.status_code == 200:  # server ignored Range: start over
                    offset = 0
                total = size or (int(r.headers.get("content-length", 0)) + offset) or None
                mode = "ab" if offset else "wb"
                done, last = offset, 0.0
                with partial.open(mode) as f:
                    for block in r.iter_bytes(1024 * 1024):
                        f.write(block)
                        done += len(block)
                        now = time.monotonic()
                        if not quiet and now - last > 0.5:
                            last = now
                            pct = f"{100 * done / total:5.1f}%" if total else ""
                            print(f"\r  {dest.name}: {human_size(done)} {pct}   ",
                                  end="", flush=True)
                if not quiet:
                    print(f"\r  {dest.name}: {human_size(done)} done        ")

    actual_size = partial.stat().st_size
    if size is not None and actual_size != size:
        raise DownloadError(f"{dest.name}: size {actual_size} != expected {size} "
                            f"(partial file kept at {partial}, rerun to resume)")
    if sha256:
        if not quiet:
            print(f"  verifying sha256 of {dest.name} ...")
        digest = sha256_file(partial)
        if digest.lower() != sha256.lower():
            partial.unlink()
            raise DownloadError(f"{dest.name}: sha256 mismatch\n  expected {sha256}\n  got      {digest}")
    os.replace(partial, dest)
    return dest
