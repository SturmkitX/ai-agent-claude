"""Orchestrator settings: defaults, then SMALLAGENT_* environment variables, then the active
profile (the one `agentctl up` started) for the agent's context size."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
GRAMMARS_DIR = Path(__file__).resolve().parent / "grammars"
ACTIVE_PROFILE_FILE = ROOT / "runtime" / "llama-swap.pid"


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8700
    swap_url: str = "http://127.0.0.1:8080"
    agent_model: str = "agent"
    # Models that can answer the triage question, in order of preference. Triage uses the
    # first one that is already loaded, so it never forces a swap (PLAN §5.2 step 0).
    triage_models: tuple[str, ...] = ("router", "agent", "agent-fallback")
    ctx_tokens: int = 8192            # agent context window (from the profile when known)
    max_answer_tokens: int = 1024     # cap on a quick answer
    progress: bool = True             # stream progress lines into the chat
    timeout_s: float = 900            # long prompts are slow on CPU / old GPUs
    profile: str | None = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        env = os.environ
        s.host = env.get("SMALLAGENT_HOST", s.host)
        s.port = int(env.get("SMALLAGENT_PORT", s.port))
        s.swap_url = env.get("SMALLAGENT_SWAP_URL", s.swap_url).rstrip("/")
        s.max_answer_tokens = int(env.get("SMALLAGENT_MAX_ANSWER_TOKENS", s.max_answer_tokens))
        s.progress = env.get("SMALLAGENT_PROGRESS", "1") not in ("0", "false", "no")
        s.timeout_s = float(env.get("SMALLAGENT_TIMEOUT_S", s.timeout_s))
        s.profile = env.get("SMALLAGENT_PROFILE") or active_profile()
        if s.profile:
            ctx = profile_agent_ctx(s.profile)
            if ctx:
                s.ctx_tokens = ctx
        if "SMALLAGENT_CTX" in env:
            s.ctx_tokens = int(env["SMALLAGENT_CTX"])
        return s


def active_profile() -> str | None:
    try:
        return json.loads(ACTIVE_PROFILE_FILE.read_text())["profile"]
    except (OSError, ValueError, KeyError):
        return None


def profile_agent_ctx(name: str) -> int | None:
    try:
        from scripts.common import load_profile
        return int(load_profile(name)["models"]["agent"].get("ctx", 0)) or None
    except (SystemExit, Exception):
        return None


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def load_schema(name: str) -> dict:
    return json.loads((GRAMMARS_DIR / f"{name}.json").read_text(encoding="utf-8"))
