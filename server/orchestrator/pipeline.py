"""Request pipeline. M2: triage and the quick route; smart and plan arrive in M4.

The pipeline yields events. server.py turns them into an OpenAI-style stream or a single response.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from orchestrator.config import Settings, load_prompt
from orchestrator.llm import SAMPLING_KEYS, LlamaSwap, LLMError
from orchestrator.messages import (clean_history, estimate_tokens, fit_budget,
                                   last_user_text, progress_line)
from orchestrator.triage import triage

log = logging.getLogger("smallagent")

MODES = ("smart", "quick", "plan")
SAFETY_TOKENS = 64          # chat-template overhead per request


@dataclass
class Progress:
    text: str


@dataclass
class Text:
    text: str


@dataclass
class Done:
    finish_reason: str = "stop"
    timings: dict[str, Any] = field(default_factory=dict)


Event = Progress | Text | Done


def resolve_mode(model: str | None) -> str:
    """'smart', 'quick' or 'plan' from the requested model name; anything else -> smart."""
    name = (model or "").lower()
    for prefix in ("smallagent-", "smallagent/", "smallagent "):
        name = name.removeprefix(prefix)
    return name if name in MODES else "smart"


def answer_budget(settings: Settings, requested: int | None) -> int:
    cap = min(settings.max_answer_tokens, settings.ctx_tokens // 2)
    return max(16, min(requested, cap)) if requested else cap


async def run(body: dict, llm: LlamaSwap, settings: Settings) -> AsyncIterator[Event]:
    t0 = time.monotonic()
    mode = resolve_mode(body.get("model"))
    messages = body.get("messages") or []
    request = last_user_text(messages)

    route, why = "quick", "quick model selected"
    if mode == "smart":
        d = await triage(request, llm, settings)
        route, why = d.route, f"{d.source}: {d.reason}"
    elif mode == "plan":
        route, why = "smart", "plan model selected"

    if route == "smart":
        # The plan -> subtasks -> verify pipeline is M4. Until then, answer directly.
        yield Progress(f"smart ({why}): the planning pipeline isn't built yet (M4), answering directly")
    else:
        yield Progress(f"quick ({why})")

    async for ev in quick(body, messages, llm, settings):
        yield ev
    log.info("request mode=%s route=%s why=%r wall=%.1fs", mode, route, why, time.monotonic() - t0)


async def quick(body: dict, messages: list[dict], llm: LlamaSwap,
                settings: Settings) -> AsyncIterator[Event]:
    """One direct call to the agent model. M3 will add auto-gathered context here."""
    system = load_prompt("quick")
    max_tokens = answer_budget(settings, body.get("max_completion_tokens") or body.get("max_tokens"))
    budget = settings.ctx_tokens - max_tokens - estimate_tokens(system) - SAFETY_TOKENS
    history = fit_budget(clean_history(messages), budget)
    if not history:
        yield Text("There's no message to answer.")
        yield Done()
        return

    sampling = {k: body.get(k) for k in SAMPLING_KEYS}
    timings: dict[str, Any] = {}
    finish = "stop"
    try:
        async for d in llm.stream_chat(settings.agent_model,
                                       [{"role": "system", "content": system}, *history],
                                       thinking=False, max_tokens=max_tokens, sampling=sampling):
            if d.content:
                yield Text(d.content)
            if d.timings:
                timings = d.timings
            if d.finish_reason:
                finish = d.finish_reason
    except LLMError as e:
        log.warning("agent call failed: %s", e)
        yield Text(f"\n\n**smallagent:** the model call failed: {e}\n"
                   "Is the stack running? Try `agentctl up --profile <name> --detach`.")
    if timings and settings.progress:
        yield Progress(format_timings(timings))
    yield Done(finish_reason=finish, timings=timings)


def format_timings(t: dict[str, Any]) -> str:
    parts = []
    if t.get("prompt_n"):
        parts.append(f"prompt {t['prompt_n']} tok @ {t.get('prompt_per_second', 0):.0f} t/s")
    if t.get("cache_n"):
        parts.append(f"{t['cache_n']} cached")
    if t.get("predicted_n"):
        parts.append(f"answer {t['predicted_n']} tok @ {t.get('predicted_per_second', 0):.1f} t/s")
    return "done · " + " · ".join(parts) if parts else "done"


def render_progress(ev: Progress) -> str:
    return progress_line(ev.text)
