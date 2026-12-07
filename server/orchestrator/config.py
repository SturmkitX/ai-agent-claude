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
INDEX_DIR = ROOT / "runtime" / "index"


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
    # Context engine (M3)
    workspace: Path | None = None     # project root; else found from paths Continue sends
    index_dir: Path = INDEX_DIR
    code_context_tokens: int = 3000   # per subtask (profile `code_context_tokens`)
    quick_context_tokens: int = 1500  # for quick answers: every prompt token costs time
    # Planner and workers (M4)
    plan_thinking: bool = True        # PLAN: the planner reasons
    plan_thinking_budget: int = 384   # tokens of thinking; ~3.7 t/s on gpu-4g, so ~100 s
    plan_context_tokens: int = 1500
    plan_max_tokens: int = 1200       # thinking + the JSON plan
    edit_max_tokens: int = 1200
    plan_cache_s: float = 3600        # a `plan` result is reused by `smart` for this long
    # Verify, escalation, apply (M5)
    verify: bool = True               # run the project's checks on the proposed change
    fix_thinking_budget: int = 512    # L1 retry: reasoning on, with this many thinking tokens
    mode: str | None = None           # propose | apply; None: the project's .smallagent.yaml
    # Skills
    skills_dir: Path | None = None    # user skills; load() sets ~/.smallagent/skills
    skill_tokens: int = 600           # all skills in one prompt share this budget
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
            s.code_context_tokens = profile_value(s.profile, "code_context_tokens", s.code_context_tokens)
        if "SMALLAGENT_CTX" in env:
            s.ctx_tokens = int(env["SMALLAGENT_CTX"])
        if env.get("SMALLAGENT_WORKSPACE"):
            s.workspace = Path(env["SMALLAGENT_WORKSPACE"]).expanduser().resolve()
        if env.get("SMALLAGENT_INDEX_DIR"):
            s.index_dir = Path(env["SMALLAGENT_INDEX_DIR"])
        for key in ("code_context_tokens", "quick_context_tokens", "plan_thinking_budget",
                    "plan_context_tokens", "plan_max_tokens", "edit_max_tokens",
                    "fix_thinking_budget", "skill_tokens"):
            if f"SMALLAGENT_{key.upper()}" in env:
                setattr(s, key, int(env[f"SMALLAGENT_{key.upper()}"]))
        if "SMALLAGENT_PLAN_THINKING" in env:
            s.plan_thinking = env["SMALLAGENT_PLAN_THINKING"] not in ("0", "false", "no")
        if "SMALLAGENT_VERIFY" in env:
            s.verify = env["SMALLAGENT_VERIFY"] not in ("0", "false", "no")
        if env.get("SMALLAGENT_MODE") in ("propose", "apply"):
            s.mode = env["SMALLAGENT_MODE"]
        s.skills_dir = (Path(env["SMALLAGENT_SKILLS_DIR"]).expanduser() if env.get("SMALLAGENT_SKILLS_DIR")
                        else Path.home() / ".smallagent" / "skills")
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


def profile_value(name: str, key: str, default: int) -> int:
    try:
        from scripts.common import load_profile
        return int(load_profile(name).get(key, default))
    except (SystemExit, Exception):
        return default


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def load_schema(name: str) -> dict:
    return json.loads((GRAMMARS_DIR / f"{name}.json").read_text(encoding="utf-8"))
