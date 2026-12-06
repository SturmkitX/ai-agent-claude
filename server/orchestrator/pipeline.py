"""Request pipeline: triage, then quick (one call with gathered context) or smart (plan ->
subtasks -> merged diffs), or plan (the plan alone, for review).

The pipeline yields events. server.py turns them into an OpenAI-style stream or a single response.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from orchestrator.config import Settings, load_prompt
from orchestrator.context.engine import ContextEngine, Workspace
from orchestrator.context.ranker import ContextPack, RequestInfo
from orchestrator.edits import Overlay, diff_stats, unified_diff
from orchestrator.llm import SAMPLING_KEYS, LlamaSwap, LLMError
from orchestrator.messages import (clean_history, estimate_tokens, fit_budget,
                                   last_user_text, progress_line)
from orchestrator.planner import Plan, PlanError, make_plan, topo_order
from orchestrator.triage import _OVERRIDE_RE, request_text, triage
from orchestrator.worker import SubtaskResult, run_subtask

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


@dataclass
class Result:
    """The outcome of a smart run, for callers other than the chat (the bench, M5's apply)."""
    files: dict[str, tuple[str | None, str]]       # path -> (original, proposed)
    plan: Plan | None
    results: list[SubtaskResult]


Event = Progress | Text | Done | Result


class PlanCache:
    """Plans from the `plan` model, reused when `smart` gets the same request (PLAN §5.1)."""

    def __init__(self, ttl_s: float):
        self.ttl_s = ttl_s
        self._items: dict[str, tuple[float, Plan]] = {}

    @staticmethod
    def key(root: str, request: str) -> str:
        norm = " ".join(request.split()).lower()
        return hashlib.sha1(f"{root.lower()}\0{norm}".encode()).hexdigest()

    def get(self, key: str) -> Plan | None:
        item = self._items.get(key)
        if item and time.monotonic() - item[0] < self.ttl_s:
            return item[1]
        self._items.pop(key, None)
        return None

    def put(self, key: str, plan: Plan) -> None:
        self._items = {k: v for k, v in self._items.items() if time.monotonic() - v[0] < self.ttl_s}
        self._items[key] = (time.monotonic(), plan)


_plan_cache: PlanCache | None = None


def plan_cache(settings: Settings) -> PlanCache:
    global _plan_cache
    if _plan_cache is None:
        _plan_cache = PlanCache(settings.plan_cache_s)
    return _plan_cache


def resolve_mode(model: str | None) -> str:
    """'smart', 'quick' or 'plan' from the requested model name; anything else -> smart."""
    name = (model or "").lower()
    for prefix in ("smallagent-", "smallagent/", "smallagent "):
        name = name.removeprefix(prefix)
    return name if name in MODES else "smart"


def answer_budget(settings: Settings, requested: int | None) -> int:
    cap = min(settings.max_answer_tokens, settings.ctx_tokens // 2)
    return max(16, min(requested, cap)) if requested else cap


async def run(body: dict, llm: LlamaSwap, settings: Settings,
              engine: ContextEngine | None = None) -> AsyncIterator[Event]:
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

    ws, info = (engine.workspace_for(request) if engine else (None, None))
    if route == "smart" and ws is None:
        yield Progress(f"smart ({why}): no workspace is known, so nothing can be planned; "
                       "answering directly. Start the stack with `agentctl up --workspace DIR`.")
        route = "quick"
    else:
        yield Progress(f"{route} ({why})")

    if route == "smart":
        async for ev in smart(body, request, ws, info, llm, settings, plan_only=(mode == "plan")):
            yield ev
    else:
        async for ev in quick(body, messages, llm, settings, ws, info):
            yield ev
    log.info("request mode=%s route=%s why=%r wall=%.1fs", mode, route, why, time.monotonic() - t0)


# --------------------------------------------------------------------------- quick

async def gather_context(ws: Workspace | None, info: RequestInfo | None,
                         budget: int) -> ContextPack | None:
    if ws is None or info is None or budget < 100:
        return None
    try:
        return await asyncio.to_thread(ws.gather, info, budget)
    except Exception as e:            # context is a bonus; never fail the answer over it
        log.warning("context gathering failed: %s", e, exc_info=True)
        return None


def with_context(history: list[dict], pack: ContextPack | None) -> list[dict]:
    """Put the context in front of the last user message: the instruction stays last."""
    if not pack or not pack.items or not history:
        return history
    last = dict(history[-1])
    last["content"] = ("Context from the repository (found automatically; it may be incomplete):\n\n"
                       + pack.render() + "\n\n---\n\n" + last["content"])
    return [*history[:-1], last]


async def quick(body: dict, messages: list[dict], llm: LlamaSwap, settings: Settings,
                ws: Workspace | None = None, info: RequestInfo | None = None) -> AsyncIterator[Event]:
    """One direct call to the agent model, with context gathered from the project."""
    system = load_prompt("quick")
    max_tokens = answer_budget(settings, body.get("max_completion_tokens") or body.get("max_tokens"))
    budget = settings.ctx_tokens - max_tokens - estimate_tokens(system) - SAFETY_TOKENS
    cleaned = clean_history(messages)
    if not cleaned:
        yield Text("There's no message to answer.")
        yield Done()
        return

    # The user's own message comes first; context gets what is left, up to its own budget.
    own = estimate_tokens(cleaned[-1]["content"])
    pack = await gather_context(ws, info, min(settings.quick_context_tokens, budget - own))
    if pack is not None and settings.progress:
        yield Progress(pack.summary())
    ctx_tokens = pack.tokens if pack else 0
    history = with_context(fit_budget(cleaned, budget - ctx_tokens), pack)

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


# --------------------------------------------------------------------------- smart / plan

async def smart(body: dict, request: str, ws: Workspace, info: RequestInfo, llm: LlamaSwap,
                settings: Settings, plan_only: bool = False) -> AsyncIterator[Event]:
    t0 = time.monotonic()
    instruction = _OVERRIDE_RE.sub("", request_text(request)).strip() or request
    overlay = Overlay(ws.root)
    await asyncio.to_thread(ws.refresh)
    cache = plan_cache(settings)
    key = PlanCache.key(str(ws.root), instruction)
    plan = None if plan_only else cache.get(key)
    if plan is not None:
        yield Progress(f"using the plan from the earlier `plan` request: {len(plan.subtasks)} subtasks")
    else:
        yield Progress("planning" + (" (reasoning on)" if settings.plan_thinking else "") + " …")
        try:
            pr = await make_plan(request, ws, info, llm, settings, overlay)
        except PlanError as e:
            yield Text(f"**smallagent:** couldn't make a usable plan: {e}\n\n"
                       "Try a narrower request, name the files involved, or use the quick model.")
            yield Done()
            return
        plan = pr.plan
        t = _sum_timings(pr.timings)
        yield Progress(f"plan: {len(plan.subtasks)} subtasks in {time.monotonic() - t0:.0f} s"
                       + (f" ({pr.attempts} attempts)" if pr.attempts > 1 else "")
                       + (f" · prompt {t['prompt_n']} tok, output {t['predicted_n']} tok" if t else ""))
        for note in plan.notes:
            log.info("plan note: %s", note)

    if plan_only:
        cache.put(key, plan)
        yield Text(plan.render() + "\n\nNothing was changed. Send the same request to "
                   "`smart` to carry out this plan.\n")
        yield Result({}, plan, [])
        yield Done()
        return

    results: list[SubtaskResult] = []
    failed: set[str] = set()
    for st in topo_order(plan):
        files = ", ".join(st.files) or "-"
        if failed & set(st.depends_on):
            failed.add(st.id)
            yield Progress(f"✗ {st.id} skipped: it depends on {', '.join(sorted(failed & set(st.depends_on)))}")
            continue
        yield Progress(f"{st.id} {st.kind} {files} …")
        ts = time.monotonic()
        res = await run_subtask(st, ws, overlay, results, llm, settings, instruction)
        results.append(res)
        took = time.monotonic() - ts
        if res.ok:
            how = ", ".join(sorted({a.how for a in res.applied})) if res.applied else ""
            retry = " after a retry" if res.attempts > 1 else ""
            yield Progress(f"✓ {st.id} {st.kind} {files} ({took:.0f} s{', ' + how if how else ''}{retry})"
                           + (f"; left out a later {res.dropped[:160]}" if res.dropped else "")
                           + "".join(f"; {n}" for n in res.notes))
        else:
            failed.add(st.id)
            yield Progress(f"✗ {st.id} {st.kind} {files}: {res.error[:200]}")

    changed = overlay.changed()
    for r in results:
        if r.text:
            yield Text(f"**{r.subtask.id}:** {r.text}\n\n")
    for path, (old, new) in changed.items():
        yield Text(f"```diff\n{unified_diff(path, old, new)}```\n\n")
    yield Text(report(plan, results, changed, time.monotonic() - t0))
    yield Result(changed, plan, results)
    yield Done()


def report(plan: Plan, results: list[SubtaskResult], changed: dict, wall: float) -> str:
    """The closing summary. A template, not a model call: on small machines every model call
    costs tens of seconds (PLAN §5.2 step 5 allows this for the 4 GB profile)."""
    ok = sum(1 for r in results if r.ok)
    lines = [f"**{ok}/{len(plan.subtasks)} subtasks done** in {wall:.0f} s: {plan.summary}"]
    if changed:
        stats = []
        for path, (old, new) in changed.items():
            a, r = diff_stats(old, new)
            stats.append(f"`{path}` (+{a} -{r}{', new' if old is None else ''})")
        lines.append("Proposed changes: " + ", ".join(stats) + ". Nothing was written to disk.")
    failed = [r for r in results if not r.ok]
    for r in failed:
        lines.append(f"- {r.subtask.id} failed: {r.error[:300]}")
    for r in results:
        if r.ok and r.dropped:
            lines.append(f"- {r.subtask.id}: left out a later edit that didn't apply ({r.dropped[:200]}); "
                         "check that the change is complete")
        for n in r.notes if r.ok else []:
            lines.append(f"- {r.subtask.id}: {n}")
    skipped = len(plan.subtasks) - len(results)
    if skipped:
        lines.append(f"- {skipped} subtask(s) skipped because a dependency failed")
    return "\n".join(lines) + "\n"


def _sum_timings(timings: list[dict]) -> dict[str, int]:
    out = {"prompt_n": 0, "predicted_n": 0}
    for t in timings:
        out["prompt_n"] += int(t.get("prompt_n") or 0)
        out["predicted_n"] += int(t.get("predicted_n") or 0)
    return out if any(out.values()) else {}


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
