"""M1 tests: llama-swap config rendering (fast) and the live stack (slow, opt-in)."""

import shutil
import subprocess

import httpx
import pytest
import yaml

from scripts import common, render_swap_config as rsc
from scripts.fetch_llamaswap import parse_checksums, swap_binary


def render(profile):
    return rsc.render(profile, include_optional=True, physical_cores=4)


def test_fill_keeps_llama_swap_macros():
    assert rsc.fill("--port ${PORT} -c {ctx}", {"ctx": 8192}) == "--port ${PORT} -c 8192"
    with pytest.raises(SystemExit):
        rsc.fill("-c {missing}", {})


@pytest.mark.parametrize("name", common.list_profiles())
def test_render_profile(name):
    cfg = render(name)
    assert {"fim", "agent"} <= set(cfg["models"])
    assert cfg["hooks"]["on_startup"]["preload"] == ["fim"]
    groups = cfg["routing"]["router"]["settings"]["groups"]
    assert groups["fim"]["persistent"] is True and groups["fim"]["members"] == ["fim"]
    assert "agent" in groups["agents"]["members"]
    for mid, m in cfg["models"].items():
        assert "${PORT}" in m["cmd"]
        assert "{" not in m["cmd"].replace("${PORT}", "")       # every placeholder filled
        assert m["cmd"].startswith('"')                          # binary path quoted (spaces)
        assert "-cram" in m["cmd"]                               # never the 8 GB default


def test_gpu_models_load_without_mmap_cpu_models_keep_it():
    gpu = render("gpu-4g")["models"]
    assert "-ngl 99" in gpu["agent"]["cmd"] and "-lm none" in gpu["agent"]["cmd"]
    cpu = render("cpu-4g")["models"]
    assert "-lm none" not in cpu["agent"]["cmd"] and "-ngl 0" in cpu["agent"]["cmd"]


def test_agents_default_to_no_thinking_fim_untouched():
    cfg = render("cpu-8g")["models"]
    for mid in ("agent", "agent-fallback", "router"):
        assert any("enable_thinking" in e and "false" in e for e in cfg[mid]["env"])
    assert not any("enable_thinking" in e for e in cfg["fim"].get("env", []))


def test_threads_resolve_physical():
    cfg = render("cpu-4g")["models"]
    assert " -t 4 " in cfg["agent"]["cmd"]   # threads.agent: physical
    assert " -t 2 " in cfg["fim"]["cmd"]


def test_optional_models_skipped_when_absent(monkeypatch):
    monkeypatch.setattr(rsc, "model_path", lambda m: common.MODELS_DIR / "does-not-exist.gguf")
    cfg = rsc.render("cpu-8g", include_optional=False, physical_cores=4)
    assert set(cfg["models"]) == {"fim", "agent"}


def test_parse_checksums():
    text = "a" * 64 + "  llama-swap_278_windows_amd64.zip\n" + "b" * 64 + " *other.tar.gz\n"
    assert parse_checksums(text) == {"llama-swap_278_windows_amd64.zip": "a" * 64,
                                     "other.tar.gz": "b" * 64}


@pytest.mark.skipif(not swap_binary().is_file(), reason="llama-swap not installed")
@pytest.mark.parametrize("name", common.list_profiles())
def test_llama_swap_accepts_rendered_config(name, tmp_path):
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(render(name)), encoding="utf-8")
    r = subprocess.run([str(swap_binary()), "-config", str(path), "-validate"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "config is valid" in r.stdout + r.stderr


# ---------------------------------------------------------------- slow: needs `agentctl up`

BASE = "http://127.0.0.1:8080"


@pytest.mark.slow
def test_live_chat_no_thinking_by_default():
    d = httpx.post(f"{BASE}/v1/chat/completions", timeout=300, json={
        "model": "agent", "max_tokens": 40, "temperature": 0,
        "messages": [{"role": "user", "content": "Reply with the word ok."}]}).json()
    msg = d["choices"][0]["message"]
    assert msg["content"].strip() and not msg.get("reasoning_content")


@pytest.mark.slow
def test_live_fim_infill_and_continue_route():
    pre, suf = "def add(a, b):\n    return ", "\n"
    d = httpx.post(f"{BASE}/upstream/fim/infill", timeout=60, json={
        "input_prefix": pre, "input_suffix": suf, "n_predict": 8, "temperature": 0}).json()
    assert "a" in d["content"] and "b" in d["content"]
    # Continue's llama.cpp provider: <apiBase>completion with its own FIM prompt.
    prompt = f"<|fim_prefix|>{pre}<|fim_suffix|>{suf}<|fim_middle|>"
    d = httpx.post(f"{BASE}/upstream/fim/completion", timeout=60, json={
        "model": "fim", "prompt": prompt, "n_predict": 8, "temperature": 0}).json()
    assert "a" in d["content"] and "b" in d["content"]
