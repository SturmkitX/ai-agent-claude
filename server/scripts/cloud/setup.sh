#!/usr/bin/env bash
# Set up a rented Linux GPU machine (e.g. a vast.ai 3090) for the M6 sweep.
#
#   tar xzf smallagent-sweep.tar.gz && cd smallagent && bash scripts/cloud/setup.sh
#
# Then:  bash scripts/cloud/run.sh            (or see bench/sweep/CLOUD.md)
#
# What it does, each step skipped when already done (safe to run again):
#   1. system packages (git, cmake, compilers) when apt-get is available
#   2. Python >= 3.11 in .venv (uv installs one if the system Python is older)
#   3. llama.cpp $LLAMA_TAG (default b12930, what the laptop results used) with CUDA:
#      the prebuilt Linux CUDA release if there is one, else built from source for this GPU
#   4. the sweep's models from Hugging Face, sha256-verified (~25 GB for bench/sweep/m6.yaml)
#   5. the fast tests and the bench baseline, so a broken setup shows up before the sweep
set -euo pipefail
cd "$(dirname "$0")/../.."

TAG="${LLAMA_TAG:-b12930}"
SWEEP="${SWEEP:-bench/sweep/m6.yaml}"
SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null; then SUDO="sudo"; fi

step() { printf '\n== %s\n' "$*"; }

step "system packages"
if command -v apt-get >/dev/null; then
  $SUDO apt-get update -qq
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake build-essential curl \
    python3-venv ca-certificates >/dev/null
else
  echo "no apt-get: make sure git, cmake, a C++ compiler and curl are installed"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader \
  || { echo "nvidia-smi failed: this needs an NVIDIA GPU machine"; exit 1; }

step "python"
if [ ! -x .venv/bin/python ]; then
  if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    python3 -m venv .venv
  else
    echo "system python is older than 3.11; installing Python 3.12 with uv"
    if ! command -v uv >/dev/null; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
    uv venv --python 3.12 .venv
    .venv/bin/python -m ensurepip -q 2>/dev/null || uv pip install --python .venv/bin/python pip
  fi
fi
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -e '.[dev]'
.venv/bin/python --version

step "llama.cpp $TAG (CUDA)"
if [ -x runtime/llama.cpp/cuda12/llama-server ]; then
  echo "already installed: $(cat runtime/llama.cpp/cuda12/VERSION.json 2>/dev/null | tr -d '\n' | head -c 200)"
elif .venv/bin/python scripts/fetch_llamacpp.py --backend cuda12 --tag "$TAG" --cudart yes --yes; then
  echo "prebuilt release installed"
else
  echo "no usable prebuilt Linux CUDA build; building from source (needs nvcc, ~10 min)"
  command -v nvcc >/dev/null || export PATH="/usr/local/cuda/bin:$PATH"
  command -v nvcc >/dev/null || { echo "nvcc not found: pick a CUDA *devel* image (e.g. nvidia/cuda:12.4.1-devel-ubuntu22.04)"; exit 1; }
  ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
  .venv/bin/python scripts/fetch_llamacpp.py --backend cuda12 --tag "$TAG" --build --cuda-arch "$ARCH"
fi
runtime/llama.cpp/cuda12/llama-server --list-devices || {
  echo "llama-server can't see the GPU; check the CUDA libraries (LD_LIBRARY_PATH)"; exit 1; }

step "models for $SWEEP"
.venv/bin/python bench/sweep.py fetch "$SWEEP"

step "sanity checks"
.venv/bin/python -m pytest -q -p no:cacheprovider
.venv/bin/python bench/run.py --baseline

step "ready"
echo "next: bash scripts/cloud/run.sh   (PARALLEL=4 RUNS=3 by default)"
