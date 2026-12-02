"""Fetch (or build) llama.cpp for one or more backends.

    python scripts/fetch_llamacpp.py --backend cpu --backend cuda12 --backend vulkan
    python scripts/fetch_llamacpp.py --backend cuda12 --tag b12930
    python scripts/fetch_llamacpp.py --backend cuda12 --build      # build from source

Binaries land in runtime/llama.cpp/<backend>/. Prebuilt assets come from the
ggml-org/llama.cpp GitHub releases and are checked against their published sha256.

CUDA must be 12.x: CUDA 13 dropped Maxwell, Pascal and Volta. On Windows the
CUDA build also needs the CUDA 12 runtime DLLs ("cudart" bundle, ~400 MB); it is
skipped automatically when an installed CUDA 12 toolkit already provides them.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (BACKENDS, IS_WINDOWS, LARGE_FILE_BYTES, RUNTIME_DIR,  # noqa: E402
                            DownloadError, backend_dir, backend_tool, confirm,
                            cuda12_toolkit_bin, download, human_size, runtime_env)

REPO = "ggml-org/llama.cpp"
API = f"https://api.github.com/repos/{REPO}"
DOWNLOADS_DIR = RUNTIME_DIR / "downloads"
TOOLS = ("llama-server", "llama-bench", "llama-cli")


def platform_key() -> str:
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    if IS_WINDOWS:
        return f"win-{arch}"
    if sys.platform == "darwin":
        return f"macos-{arch}"
    return f"linux-{arch}"


# Regexes for release asset names. CUDA minor versions are not pinned, only "12.x".
ASSET_PATTERNS: dict[str, dict[str, str]] = {
    "win-x64": {
        "cpu": r"^llama-b\d+-bin-win-cpu-x64\.zip$",
        "cuda12": r"^llama-b\d+-bin-win-cuda-(12\.\d+)-x64\.zip$",
        "cuda12-cudart": r"^cudart-llama-bin-win-cuda-(12\.\d+)-x64\.zip$",
        "vulkan": r"^llama-b\d+-bin-win-vulkan-x64\.zip$",
    },
    "win-arm64": {
        "cpu": r"^llama-b\d+-bin-win-cpu-arm64\.zip$",
        "vulkan": r"^llama-b\d+-bin-win-vulkan-arm64\.zip$",
    },
    "linux-x64": {
        "cpu": r"^llama-b\d+-bin-ubuntu-x64\.tar\.gz$",
        "cuda12": r"^llama-b\d+-bin-ubuntu-cuda-(12\.\d+)-x64\.tar\.gz$",
        "cuda12-cudart": r"^cudart-llama-b\d+-bin-ubuntu-cuda-(12\.\d+)-x64\.tar\.gz$",
        "vulkan": r"^llama-b\d+-bin-ubuntu-vulkan-x64\.tar\.gz$",
    },
    "linux-arm64": {
        "cpu": r"^llama-b\d+-bin-ubuntu-arm64\.tar\.gz$",
        "vulkan": r"^llama-b\d+-bin-ubuntu-vulkan-arm64\.tar\.gz$",
    },
    "macos-arm64": {"cpu": r"^llama-b\d+-bin-macos-arm64\.tar\.gz$"},
    "macos-x64": {"cpu": r"^llama-b\d+-bin-macos-x64\.tar\.gz$"},
}


def find_asset(assets: list[dict], pattern: str, cuda_minor: str | None = None) -> dict | None:
    for a in assets:
        m = re.match(pattern, a["name"])
        if m and (cuda_minor is None or not m.groups() or m.group(1) == cuda_minor):
            return a
    return None


def github_json(url: str):
    import httpx
    r = httpx.get(url, headers={"Accept": "application/vnd.github+json",
                                "User-Agent": "smallagent-fetch/0.1"},
                  timeout=30, follow_redirects=True)
    r.raise_for_status()
    return r.json()


def pick_release(tag: str | None, patterns: list[str]) -> dict:
    """The given tag, or the newest release that has every needed asset.
    (llama.cpp marks its builds as prereleases, so /releases/latest is not usable.)"""
    if tag:
        return github_json(f"{API}/releases/tags/{tag}")
    for rel in github_json(f"{API}/releases?per_page=20"):
        if rel.get("draft"):
            continue
        if all(find_asset(rel["assets"], p) for p in patterns):
            return rel
    raise SystemExit("no recent llama.cpp release has all the requested assets")


def extract(archive: Path, dest: Path) -> None:
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            if sys.version_info >= (3, 12):
                t.extractall(dest, filter="data")
            else:
                t.extractall(dest)


def flatten(dest: Path) -> None:
    """Move the directory that holds llama-server (and its libraries) up to dest."""
    name = "llama-server.exe" if IS_WINDOWS else "llama-server"
    hits = sorted(dest.rglob(name), key=lambda p: len(p.parts))
    if not hits or hits[0].parent == dest:
        return
    src = hits[0].parent
    for item in list(src.iterdir()):
        target = dest / item.name
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        shutil.move(str(item), str(target))


def smoke_test(backend: str) -> str:
    """Run `llama-server --version` and `--list-devices`, return a short summary."""
    exe = backend_tool(backend, "llama-server")
    env = runtime_env(backend)
    out = []
    for args in (["--version"], ["--list-devices"]):
        try:
            r = subprocess.run([str(exe), *args], capture_output=True, text=True,
                               timeout=60, env=env, encoding="utf-8", errors="replace")
            out.append((r.stdout + r.stderr).strip())
        except (OSError, subprocess.TimeoutExpired) as e:
            out.append(f"failed: {e}")
    return "\n".join(out)


# --------------------------------------------------------------------------- prebuilt

def fetch_prebuilt(backends: list[str], tag: str | None, cudart: str, assume_yes: bool) -> int:
    key = platform_key()
    patterns = ASSET_PATTERNS.get(key)
    if not patterns:
        raise SystemExit(f"no prebuilt llama.cpp assets known for {key}; use --build")
    missing = [b for b in backends if b not in patterns]
    if missing:
        raise SystemExit(f"no prebuilt {', '.join(missing)} build for {key}; use --build")

    rel = pick_release(tag, [patterns[b] for b in backends])
    print(f"llama.cpp release {rel['tag_name']} ({rel.get('published_at', '')[:10]})")

    plan: list[tuple[str, dict]] = []
    for b in backends:
        asset = find_asset(rel["assets"], patterns[b])
        if asset is None:
            raise SystemExit(f"release {rel['tag_name']} has no asset for {b} on {key}")
        plan.append((b, asset))
        if b == "cuda12" and "cuda12-cudart" in patterns:
            need = cudart == "yes" or (cudart == "auto" and IS_WINDOWS and cuda12_toolkit_bin() is None)
            if cudart == "auto" and IS_WINDOWS and not need:
                print(f"  cudart: skipped, using the installed CUDA 12 toolkit at {cuda12_toolkit_bin()}")
            if need:
                minor = re.match(patterns[b], asset["name"]).group(1)
                rt = find_asset(rel["assets"], patterns["cuda12-cudart"], minor)
                if rt is None:
                    raise SystemExit(f"no CUDA {minor} runtime bundle in {rel['tag_name']}")
                plan.append((b, rt))

    total = sum(a["size"] for _, a in plan)
    for b, a in plan:
        print(f"  [{b}] {a['name']}  {human_size(a['size'])}")
    print(f"  total: {human_size(total)}")
    if (any(a["size"] > LARGE_FILE_BYTES for _, a in plan) or total > LARGE_FILE_BYTES) \
            and not confirm(f"Download {human_size(total)}?", assume_yes):
        return 1

    for b in backends:
        dest = backend_dir(b)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        files = []
        for bb, a in plan:
            if bb != b:
                continue
            digest = (a.get("digest") or "").removeprefix("sha256:") or None
            if digest is None:
                print(f"  ! {a['name']}: release publishes no sha256; only the size is checked")
            archive = DOWNLOADS_DIR / a["name"]
            if archive.exists() and digest and archive.stat().st_size == a["size"]:
                print(f"  {a['name']}: already downloaded")
            else:
                try:
                    download(a["browser_download_url"], archive, sha256=digest, size=a["size"])
                except DownloadError as e:
                    print(f"  ! {e}")
                    return 1
            extract(archive, dest)
            files.append({"name": a["name"], "sha256": digest})
        flatten(dest)
        (dest / "VERSION.json").write_text(json.dumps(
            {"tag": rel["tag_name"], "source": "prebuilt", "assets": files}, indent=2))
        print(f"[{b}] installed to {dest}")
        print("  " + smoke_test(b).replace("\n", "\n  "))
    return 0


# --------------------------------------------------------------------------- build

def build_from_source(backends: list[str], tag: str | None, cuda_arch: str | None) -> int:
    for tool in ("git", "cmake"):
        if shutil.which(tool) is None:
            raise SystemExit(f"--build needs {tool} on PATH")
    src = RUNTIME_DIR / "src" / "llama.cpp"
    if not src.exists():
        subprocess.run(["git", "clone", "--depth", "1", *(["--branch", tag] if tag else []),
                        f"https://github.com/{REPO}.git", str(src)], check=True)
    elif tag:
        subprocess.run(["git", "-C", str(src), "fetch", "--depth", "1", "origin", "tag", tag], check=True)
        subprocess.run(["git", "-C", str(src), "checkout", tag], check=True)
    rev = subprocess.run(["git", "-C", str(src), "describe", "--tags", "--always"],
                         capture_output=True, text=True).stdout.strip()

    for b in backends:
        flags = ["-DLLAMA_CURL=OFF", "-DGGML_NATIVE=ON", "-DCMAKE_BUILD_TYPE=Release"]
        if b == "cuda12":
            arch = cuda_arch or detect_cuda_arch()
            flags += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
        elif b == "vulkan":
            flags += ["-DGGML_VULKAN=ON"]
        build = RUNTIME_DIR / "src" / f"build-{b}"
        print(f"[{b}] configuring: {' '.join(flags)}")
        subprocess.run(["cmake", "-S", str(src), "-B", str(build), *flags], check=True)
        subprocess.run(["cmake", "--build", str(build), "--config", "Release", "-j",
                        "--target", *TOOLS], check=True)
        dest = backend_dir(b)
        if dest.exists():
            shutil.rmtree(dest)
        bin_dirs = [build / "bin" / "Release", build / "bin"]
        bin_dir = next(d for d in bin_dirs if d.is_dir())
        shutil.copytree(bin_dir, dest)
        (dest / "VERSION.json").write_text(json.dumps(
            {"tag": rev, "source": "build", "cmake_flags": flags}, indent=2))
        print(f"[{b}] installed to {dest}")
        print("  " + smoke_test(b).replace("\n", "\n  "))
    return 0


def detect_cuda_arch() -> str:
    """CMAKE_CUDA_ARCHITECTURES for the local GPU, e.g. '50' for compute 5.0."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15).stdout
        caps = sorted({c.strip().replace(".", "") for c in out.splitlines() if c.strip()})
        if caps:
            return ";".join(caps)
    except OSError:
        pass
    return "50-virtual;61-virtual;70-virtual;75-virtual"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", action="append", choices=BACKENDS, required=True,
                    help="repeat for several backends")
    ap.add_argument("--tag", help="release tag, e.g. b12930 (default: newest with the assets)")
    ap.add_argument("--build", action="store_true", help="build from source instead of downloading")
    ap.add_argument("--cuda-arch", help="with --build: CMAKE_CUDA_ARCHITECTURES (default: local GPU)")
    ap.add_argument("--cudart", choices=("auto", "yes", "no"), default="auto",
                    help="download the CUDA runtime bundle (auto: only if no CUDA 12 toolkit is installed)")
    ap.add_argument("--yes", "-y", action="store_true", help="don't ask before large downloads")
    args = ap.parse_args(argv)
    backends = list(dict.fromkeys(args.backend))
    if args.build:
        return build_from_source(backends, args.tag, args.cuda_arch)
    return fetch_prebuilt(backends, args.tag, args.cudart, args.yes)


if __name__ == "__main__":
    raise SystemExit(main())
