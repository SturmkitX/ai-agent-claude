"""M0 unit tests: hardware detection logic, profiles, asset matching, verified downloads."""

import hashlib
import re

import pytest

from scripts import common, fetch_llamacpp, fetch_models
from scripts.detect_hw import Gpu, HwInfo, parse_nvidia_smi, suggest_profile


def hw(ram_avail=7.0, gpus=(), os="Windows", vulkan=("X",)):
    return HwInfo(os=os, arch="AMD64", cpu_name="cpu", physical_cores=4, logical_cores=8,
                  avx2=True, ram_total_gb=16, ram_available_gb=ram_avail,
                  gpus=list(gpus), vulkan_devices=list(vulkan))


# --------------------------------------------------------------------- nvidia-smi parsing

def test_parse_nvidia_smi_noheader():
    out = "NVIDIA GeForce GTX 950M, 4096, 5.0, 582.78\n"
    assert parse_nvidia_smi(out) == [Gpu("NVIDIA GeForce GTX 950M", 4096, 5.0, "582.78")]


def test_parse_nvidia_smi_with_header_and_units():
    out = ("name, memory.total [MiB], compute_cap\n"
           "NVIDIA GeForce GTX 1050 Ti, 4096 MiB, 6.1\n")
    assert parse_nvidia_smi(out) == [Gpu("NVIDIA GeForce GTX 1050 Ti", 4096, 6.1, None)]


def test_parse_nvidia_smi_garbage():
    assert parse_nvidia_smi("") == []
    assert parse_nvidia_smi("No devices were found") == []


# --------------------------------------------------------------------- profile suggestion

def test_no_gpu_ram_tiers():
    assert suggest_profile(hw(ram_avail=7.0)).profile == "cpu-8g"
    assert suggest_profile(hw(ram_avail=4.5)).profile == "cpu-4g"


def test_small_vram_goes_cpu():
    s = suggest_profile(hw(gpus=[Gpu("MX150", 2048, 6.1, "580.1")]))
    assert s.profile == "cpu-8g"


def test_4gb_maxwell_goes_gpu_cuda12():
    s = suggest_profile(hw(gpus=[Gpu("GTX 950M", 4096, 5.0, "582.78")]))
    assert s.profile == "gpu-4g" and s.gpu_backend == "cuda12"
    assert any("CUDA 12" in r for r in s.reasons)


def test_too_old_gpu_goes_cpu():
    s = suggest_profile(hw(gpus=[Gpu("GTX 780M", 4096, 3.0, "470")]))
    assert s.profile.startswith("cpu-")


def test_linux_590_driver_on_pascal_warns():
    s = suggest_profile(hw(os="Linux", gpus=[Gpu("GTX 1050", 4096, 6.1, "590.12")]))
    assert any("580 legacy" in w for w in s.warnings)
    s = suggest_profile(hw(os="Linux", gpus=[Gpu("GTX 1050", 4096, 6.1, "580.95")]))
    assert not any("580 legacy" in w for w in s.warnings)
    # Windows driver numbers are a different scheme: no warning.
    s = suggest_profile(hw(os="Windows", gpus=[Gpu("GTX 1050", 4096, 6.1, "591.00")]))
    assert not any("580 legacy" in w for w in s.warnings)


def test_gpu_low_ram_suggests_small_fim():
    s = suggest_profile(hw(ram_avail=3.5, gpus=[Gpu("GTX 1050", 4096, 6.1, "580")]))
    assert s.profile == "gpu-4g"
    assert any("0.5B" in w for w in s.warnings)


# --------------------------------------------------------------------- profiles

@pytest.mark.parametrize("name", common.list_profiles())
def test_profiles_are_complete(name):
    p = common.load_profile(name)
    assert p["name"] == name
    assert {"fim", "agent"} <= set(p["models"])
    for role, m in p["models"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", m["sha256"]), role
        assert m["size"] > 0
        assert m["backend"] in p["llama_server_bin"], f"{role}: no binary for {m['backend']}"
        assert "mmproj" not in m["file"].lower()  # vision projector is never loaded
    # every model fits the 4 GB on-disk limit
    assert all(m["size"] < 4 * 1024 ** 3 for m in p["models"].values())


def test_fim_models_are_base_not_instruct():
    for name in common.list_profiles():
        fim = common.load_profile(name)["models"]["fim"]
        assert "instruct" not in (fim["repo"] + fim["file"]).lower()


def test_collect_dedupes_shared_files():
    wanted = fetch_models.collect(common.list_profiles(), None, include_optional=True)
    fim05 = wanted["qwen2.5-coder-0.5b-q8_0.gguf"]
    assert sorted(fim05["used_by"]) == ["cpu-4g:fim", "gpu-4g:fim"]
    assert "Qwen3.5-2B-Q6_K.gguf" not in fetch_models.collect(["cpu-4g"], None, False)


# --------------------------------------------------------------------- llama.cpp assets

ASSETS = [{"name": n} for n in [
    "llama-b12930-bin-win-cpu-x64.zip",
    "llama-b12930-bin-win-cuda-12.4-x64.zip",
    "llama-b12930-bin-win-cuda-13.5-x64.zip",
    "cudart-llama-bin-win-cuda-12.4-x64.zip",
    "cudart-llama-bin-win-cuda-13.5-x64.zip",
    "llama-b12930-bin-win-vulkan-x64.zip",
    "llama-b12930-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "llama-b12930-bin-ubuntu-cuda-13.5-x64.tar.gz",
]]


def test_cuda_asset_is_always_12x():
    p = fetch_llamacpp.ASSET_PATTERNS["win-x64"]
    assert fetch_llamacpp.find_asset(ASSETS, p["cuda12"])["name"].endswith("cuda-12.4-x64.zip")
    rt = fetch_llamacpp.find_asset(ASSETS, p["cuda12-cudart"], "12.4")
    assert rt["name"] == "cudart-llama-bin-win-cuda-12.4-x64.zip"
    lp = fetch_llamacpp.ASSET_PATTERNS["linux-x64"]
    assert "cuda-12.8" in fetch_llamacpp.find_asset(ASSETS, lp["cuda12"])["name"]


# --------------------------------------------------------------------- downloads

class FakeStream:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.headers = data, status, {"content-length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_bytes(self, n):
        for i in range(0, len(self.data), n):
            yield self.data[i:i + n]


@pytest.fixture
def fake_httpx(monkeypatch):
    import httpx
    payload = {"data": b"hello model" * 1000}
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: FakeStream(payload["data"]))
    return payload


def test_download_verifies_hash(tmp_path, fake_httpx):
    data = fake_httpx["data"]
    dest = common.download("http://x/m.gguf", tmp_path / "m.gguf",
                           sha256=hashlib.sha256(data).hexdigest(), size=len(data), quiet=True)
    assert dest.read_bytes() == data
    assert not (tmp_path / "m.gguf.partial").exists()


def test_download_rejects_bad_hash(tmp_path, fake_httpx):
    with pytest.raises(common.DownloadError, match="sha256 mismatch"):
        common.download("http://x/m.gguf", tmp_path / "m.gguf", sha256="0" * 64,
                        size=len(fake_httpx["data"]), quiet=True)
    assert not (tmp_path / "m.gguf").exists()
    assert not (tmp_path / "m.gguf.partial").exists()


def test_download_rejects_bad_size(tmp_path, fake_httpx):
    with pytest.raises(common.DownloadError, match="size"):
        common.download("http://x/m.gguf", tmp_path / "m.gguf", size=len(fake_httpx["data"]) + 5,
                        quiet=True)
    assert not (tmp_path / "m.gguf").exists()


def test_confirm_refuses_without_tty(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert common.confirm("go?") is False
    assert common.confirm("go?", assume_yes=True) is True
