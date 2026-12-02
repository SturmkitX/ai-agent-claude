"""Detect CPU, RAM and GPU, and suggest a hardware profile.

    python scripts/detect_hw.py          # human-readable summary + suggestion
    python scripts/detect_hw.py --json   # machine-readable

The suggestion is only a default: any profile can be forced with --profile elsewhere.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import IS_WINDOWS, cuda12_toolkit_bin  # noqa: E402

GiB = 1024 ** 3

# Thresholds (see PLAN.md §3).
MIN_VRAM_MIB = 3.5 * 1024        # below this, use a CPU profile
MIN_CUDA12_CC = 5.0              # CUDA 12 supports Maxwell (5.0) and newer
CUDA13_MIN_CC = 7.5              # CUDA 13 dropped Maxwell, Pascal and Volta
RAM_8G_AVAILABLE_GB = 6.5        # cpu-8g peaks at ~5.5 GB; keep ~1 GB headroom
LOW_RAM_FIM_GB = 4.0             # gpu-4g: use the 0.5B FIM model at or below this
LINUX_LEGACY_DRIVER_MAX = 589    # 590+ driver branches dropped Pascal/Maxwell


@dataclass
class Gpu:
    name: str
    vram_mib: int
    compute_cap: float | None
    driver: str | None = None


@dataclass
class HwInfo:
    os: str
    arch: str
    cpu_name: str
    physical_cores: int
    logical_cores: int
    avx2: bool | None
    ram_total_gb: float
    ram_available_gb: float
    gpus: list[Gpu] = field(default_factory=list)
    vulkan_devices: list[str] = field(default_factory=list)
    cuda12_toolkit: str | None = None


@dataclass
class Suggestion:
    profile: str
    gpu_backend: str | None
    reasons: list[str]
    warnings: list[str]


# --------------------------------------------------------------------------- parsing

def parse_nvidia_smi(csv_text: str) -> list[Gpu]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version
    --format=csv,noheader,nounits` output."""
    gpus = []
    for line in csv_text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or parts[0].lower() == "name":
            continue
        try:
            vram = int(float(re.sub(r"[^\d.]", "", parts[1])))
        except ValueError:
            continue
        cc = None
        if len(parts) > 2:
            try:
                cc = float(parts[2])
            except ValueError:
                pass
        driver = parts[3] if len(parts) > 3 and parts[3] else None
        gpus.append(Gpu(name=parts[0], vram_mib=vram, compute_cap=cc, driver=driver))
    return gpus


def driver_major(driver: str | None) -> int | None:
    if not driver:
        return None
    m = re.match(r"(\d+)", driver)
    return int(m.group(1)) if m else None


# --------------------------------------------------------------------------- decision

def suggest_profile(hw: HwInfo) -> Suggestion:
    reasons: list[str] = []
    warnings: list[str] = []
    ram_tier = "8g" if hw.ram_available_gb >= RAM_8G_AVAILABLE_GB else "4g"
    reasons.append(f"{hw.ram_available_gb:.1f} GB RAM available -> {ram_tier} tier "
                   f"(8g needs >= {RAM_8G_AVAILABLE_GB} GB)")

    if hw.avx2 is False and hw.arch.lower() in ("x86_64", "amd64"):
        warnings.append("CPU has no AVX2: CPU inference will be slow; prefer the 2B fallback agent.")

    best = max(hw.gpus, key=lambda g: g.vram_mib, default=None)
    gpu_backend = None
    profile = f"cpu-{ram_tier}"

    if best is None:
        reasons.append("no NVIDIA GPU found -> CPU profile")
    elif best.vram_mib < MIN_VRAM_MIB:
        reasons.append(f"{best.name}: {best.vram_mib} MiB VRAM < {MIN_VRAM_MIB:.0f} MiB -> CPU profile")
    elif best.compute_cap is not None and best.compute_cap < MIN_CUDA12_CC:
        reasons.append(f"{best.name}: compute capability {best.compute_cap} is below CUDA 12's "
                       f"minimum {MIN_CUDA12_CC} -> CPU profile")
        if hw.vulkan_devices:
            warnings.append("A Vulkan device is available; gpu-4g with the vulkan backend may "
                            "still work. Benchmark it before switching.")
    else:
        profile = "gpu-4g"
        gpu_backend = "cuda12"
        reasons.append(f"{best.name}: {best.vram_mib} MiB VRAM, compute capability "
                       f"{best.compute_cap} -> gpu-4g")
        if best.compute_cap is not None and best.compute_cap < CUDA13_MIN_CC:
            reasons.append(f"compute capability {best.compute_cap} < {CUDA13_MIN_CC}: "
                           "must use a CUDA 12.x build (CUDA 13 dropped this GPU)")
        major = driver_major(best.driver)
        if (hw.os == "Linux" and major is not None and major > LINUX_LEGACY_DRIVER_MAX
                and best.compute_cap is not None and best.compute_cap < CUDA13_MIN_CC):
            warnings.append(f"Linux driver {best.driver} is from the 590+ branch, which dropped "
                            "Maxwell/Pascal. Install the 580 legacy branch, or use the vulkan backend.")
        if hw.ram_available_gb <= LOW_RAM_FIM_GB:
            warnings.append(f"only {hw.ram_available_gb:.1f} GB RAM available: swap gpu-4g's FIM "
                            "model for the 0.5B one (see profiles/cpu-4g.yaml).")
        if not hw.vulkan_devices:
            warnings.append("No Vulkan device found: the vulkan fallback backend will not be available.")

    return Suggestion(profile=profile, gpu_backend=gpu_backend, reasons=reasons, warnings=warnings)


# --------------------------------------------------------------------------- probing

def _run(cmd: list[str], timeout: float = 15) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def probe_gpus() -> list[Gpu]:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
                "--format=csv,noheader,nounits"])
    return parse_nvidia_smi(out) if out else []


def probe_vulkan() -> list[str]:
    out = _run(["vulkaninfo", "--summary"])
    if out:
        return sorted(set(m.strip() for m in re.findall(r"deviceName\s*=\s*(.+)", out)))
    return []


def probe_ram() -> tuple[float, float]:
    """(total_gb, available_gb)"""
    if IS_WINDOWS:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / GiB, stat.ullAvailPhys / GiB
    if sys.platform == "darwin":
        total = int(_run(["sysctl", "-n", "hw.memsize"]) or 0)
        vm = _run(["vm_stat"]) or ""
        page = int((re.search(r"page size of (\d+)", vm) or [0, 4096])[1])
        free = sum(int(n) for n in re.findall(
            r"Pages (?:free|inactive|speculative):\s+(\d+)", vm))
        return total / GiB, free * page / GiB
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0]) * 1024
    return info["MemTotal"] / GiB, info.get("MemAvailable", info.get("MemFree", 0)) / GiB


def probe_cpu() -> tuple[str, int, int, bool | None]:
    """(name, physical_cores, logical_cores, avx2)"""
    import os
    logical = os.cpu_count() or 1
    name, physical, avx2 = platform.processor() or "unknown", None, None

    if IS_WINDOWS:
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Processor | ForEach-Object "
                    "{ \"$($_.Name)|$($_.NumberOfCores)\" }"])
        if out:
            rows = [r.split("|") for r in out.strip().splitlines() if "|" in r]
            if rows:
                name = rows[0][0].strip()
                physical = sum(int(r[1]) for r in rows if r[1].strip().isdigit())
        PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
        avx2 = bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE))
    elif sys.platform == "darwin":
        name = (_run(["sysctl", "-n", "machdep.cpu.brand_string"]) or name).strip()
        physical = int((_run(["sysctl", "-n", "hw.physicalcpu"]) or "0").strip() or 0) or None
        feats = _run(["sysctl", "-n", "machdep.cpu.leaf7_features"])
        avx2 = ("AVX2" in feats) if feats is not None else None
    else:
        cores, flags = set(), ""
        phys_id = core_id = None
        with open("/proc/cpuinfo") as f:
            for line in f:
                key, _, val = line.partition(":")
                key, val = key.strip(), val.strip()
                if key == "model name":
                    name = val
                elif key == "flags" and not flags:
                    flags = val
                elif key == "physical id":
                    phys_id = val
                elif key == "core id":
                    core_id = val
                elif not key and phys_id is not None:
                    cores.add((phys_id, core_id))
                    phys_id = core_id = None
        if phys_id is not None:
            cores.add((phys_id, core_id))
        physical = len(cores) or None
        avx2 = "avx2" in flags.split() if flags else None

    return name, physical or max(1, logical // 2), logical, avx2


def gather() -> HwInfo:
    name, physical, logical, avx2 = probe_cpu()
    total, avail = probe_ram()
    toolkit = cuda12_toolkit_bin()
    return HwInfo(os=platform.system(), arch=platform.machine(), cpu_name=name,
                  physical_cores=physical, logical_cores=logical, avx2=avx2,
                  ram_total_gb=round(total, 2), ram_available_gb=round(avail, 2),
                  gpus=probe_gpus(), vulkan_devices=probe_vulkan(),
                  cuda12_toolkit=str(toolkit.parent) if toolkit else None)


def format_report(hw: HwInfo, s: Suggestion) -> str:
    lines = [
        f"OS:      {hw.os} ({hw.arch})",
        f"CPU:     {hw.cpu_name} - {hw.physical_cores} physical / {hw.logical_cores} logical cores, "
        f"AVX2: {'yes' if hw.avx2 else 'no' if hw.avx2 is False else 'n/a'}",
        f"RAM:     {hw.ram_available_gb:.1f} GB available of {hw.ram_total_gb:.1f} GB",
    ]
    if hw.gpus:
        for g in hw.gpus:
            lines.append(f"GPU:     {g.name}, {g.vram_mib} MiB, compute {g.compute_cap}, driver {g.driver}")
    else:
        lines.append("GPU:     no NVIDIA GPU detected")
    lines.append(f"Vulkan:  {', '.join(hw.vulkan_devices) or 'none'}")
    lines.append(f"CUDA 12 toolkit: {hw.cuda12_toolkit or 'not found'}")
    lines.append("")
    lines.append(f"Suggested profile: {s.profile}" + (f" (agent backend: {s.gpu_backend})" if s.gpu_backend else ""))
    lines += [f"  - {r}" for r in s.reasons]
    for w in s.warnings:
        lines.append(f"  ! {w}")
    lines.append("Override with --profile <name> if you want a different mode (e.g. force CPU).")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print JSON")
    args = ap.parse_args(argv)
    hw = gather()
    s = suggest_profile(hw)
    if args.json:
        print(json.dumps({"hardware": asdict(hw), "suggestion": asdict(s)}, indent=2))
    else:
        print(format_report(hw, s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
