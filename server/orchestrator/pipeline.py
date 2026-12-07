"""Request pipeline: triage, then quick (one call with gathered context) or smart (plan ->
subtasks -> verify -> merged diffs, written to disk in apply mode), or plan (the plan alone, for
review). `/undo` in the chat reverts the last apply.

Skills (skills.py) chosen for the request are added to the quick, plan and subtask prompts.

The pipeline yields events. server.py turns them into an OpenAI-style stream or a single response.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from orchestrator import skills as sk
from orchestrator.checkpoint import ApplyError, Checkpoint, apply_changes, undo
from orchestrator.config import Settings, load_prompt
from orchestrator.context.engine import ContextEngine, Workspace
from orchestrator.context.ranker import ContextPack, RequestInfo
from orchestrator.edits import Overlay, diff_stats, unified_diff
from orchestrator.llm import SAMPLING_KEYS, LlamaSwap, LLMError
from orchestrator.messages import (clean_history, estimate_tokens, fit_budget,
                                   last_user_text, progress_line)
from orchestrator.planner import Plan, PlanError, make_plan, topo_order
from orchestrator.project import load_project
from orchestrator.triage import _OVERRIDE_RE, request_text, triage
from orchestrator.verify import (VerifyResult, Verifier, affected_tests, attribute, build_checks,
                                 is_test_file, trim_output)
from orchestrator.worker import FIX_LEVELS, SubtaskResult, fix_subtask, run_subtask

log = logging.getLogger("smallagent")

MODES = ("smart", "quick", "plan")
SAFETY_TOKENS = 64          # chat-template overhead per request
_UNDO_RE = re.compile(r"^\s*[!/]undo\s*$", re.IGNORECASE)
REPORT_OUTPUT_LINES = 15    # of a failing check's output, in the closing report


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
    verify: VerifyResult | None = None             # the last check run, if any ran
    checkpoint: Checkpoint | None = None           # set when apply mode wrote the files
    skills: list[str] = field(default_factory=list)
    plan_timings: list[dict[str, Any]] = field(default_factory=list)   # empty for a cached plan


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
    ws, info = (engine.workspace_for(request) if engine else (None, None))

    if _UNDO_RE.match(request):
        yield Text(undo_text(ws))
        yield Done()
        return

    skills = sk.load_skills(ws.root if ws else None, settings.skills_dir)
    route, why = "quick", "quick model selected"
    if mode == "smart":
        d = await triage(sk.strip_invocations(skills, request) or request, llm, settings)
        route, why = d.route, f"{d.source}: {d.reason}"
    elif mode == "plan":
        route, why = "smart", "plan model selected"

    if route == "smart" and ws is None:
        yield Progress(f"smart ({why}): no workspace is known, so nothing can be planned; "
                       "answering directly. Start the stack with `agentctl up --workspace DIR`.")
        route = "quick"
    else:
        yield Progress(f"{route} ({why})")

    if route == "smart":
        async for ev in smart(body, request, ws, info, llm, settings, plan_only=(mode == "plan"),
                              skills=skills):
            yield ev
    else:
        async for ev in quick(body, messages, llm, settings, ws, info, skills=skills):
            yield ev
    log.info("request mode=%s route=%s why=%r wall=%.1fs", mode, route, why, time.monotonic() - t0)


def undo_text(ws: Workspace | None) -> str:
    """`/undo` in the chat: revert the last apply in this workspace."""
    if ws is None:
        return ("**smallagent:** no workspace is known, so there is nothing to undo. "
                "Use `agentctl undo --workspace DIR`.\n")
    try:
        r = undo(ws.root)
    except ApplyError as e:
        return f"**smallagent:** couldn't undo: {e}\n"
    parts = []
    if r.restored:
        parts.append("restored " + ", ".join(f"`{p}`" for p in r.restored))
    if r.deleted:
        parts.append("deleted the new file(s) " + ", ".join(f"`{p}`" for p in r.deleted))
    return f"Undid checkpoint `{r.checkpoint.id}` ({r.checkpoint.label or 'no label'}): {'; '.join(parts)}.\n"


def skill_section(selected: list[sk.Skill], budget: int, used: list[str] | None = None) -> str:
    """The prompt section for the chosen skills; records the names used in `used`."""
    if not selected:
        return ""
    st = sk.render(selected, budget)
    if st.left_out:
        log.info("skills left out (over the %d-token budget): %s", budget, ", ".join(st.left_out))
    if used is not None:
        used.extend(n for n in st.used if n not in used)
    return st.text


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


def with_context(history: list[dict], pack: ContextPack | None, skills: str = "") -> list[dict]:
    """Put the context (and skills) in front of the last user message: the instruction stays last."""
    if not history or not (skills or (pack and pack.items)):
        return history
    last = dict(history[-1])
    front = []
    if pack and pack.items:
        front.append("Context from the repository (found automatically; it may be incomplete):\n\n"
                     + pack.render())
    if skills:
        front.append(skills)
    last["content"] = "\n\n".join(front) + "\n\n---\n\n" + last["content"]
    return [*history[:-1], last]


async def quick(body: dict, messages: list[dict], llm: LlamaSwap, settings: Settings,
                ws: Workspace | None = None, info: RequestInfo | None = None,
                skills: list[sk.Skill] = ()) -> AsyncIterator[Event]:
    """One direct call to the agent model, with context gathered from the project."""
    system = load_prompt("quick")
    max_tokens = answer_budget(settings, body.get("max_completion_tokens") or body.get("max_tokens"))
    budget = settings.ctx_tokens - max_tokens - estimate_tokens(system) - SAFETY_TOKENS
    cleaned = clean_history(messages)
    if not cleaned:
        yield Text("There's no message to answer.")
        yield Done()
        return

    request = cleaned[-1]["content"]
    used: list[str] = []
    skill_text = skill_section(sk.select(list(skills), "quick", request, info.paths if info else []),
                               settings.skill_tokens, used)
    if skill_text:
        cleaned[-1] = {**cleaned[-1], "content": sk.strip_invocations(list(skills), request) or request}
        if settings.progress:
            yield Progress("skills: " + ", ".join(used))
    # The user's own message comes first; context gets what is left, up to its own budget.
    own = estimate_tokens(cleaned[-1]["content"]) + estimate_tokens(skill_text)
    pack = await gather_context(ws, info, min(settings.quick_context_tokens, budget - own))
    if pack is not None and settings.progress:
        yield Progress(pack.summary())
    ctx_tokens = (pack.tokens if pack else 0) + estimate_tokens(skill_text)
    history = with_context(fit_budget(cleaned, budget - ctx_tokens), pack, skill_text)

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
                settings: Settings, plan_only: bool = False,
                skills: list[sk.Skill] = ()) -> AsyncIterator[Event]:
    t0 = time.monotonic()
    skills = list(skills)
    pinned = sk.invoked(skills, request)                # named with /name: used everywhere
    instruction = _OVERRIDE_RE.sub("", request_text(request)).strip() or request
    instruction = sk.strip_invocations(skills, instruction) or instruction
    plan_request = sk.strip_invocations(skills, request) or request
    config = load_project(ws.root)
    mode = settings.mode or config.mode
    overlay = Overlay(ws.root)
    await asyncio.to_thread(ws.refresh)
    used_skills: list[str] = []
    plan_skills = skill_section(sk.select(skills, "plan", instruction, info.paths, pinned),
                                settings.skill_tokens, used_skills)
    if used_skills:
        yield Progress("skills: " + ", ".join(used_skills))
    cache = plan_cache(settings)
    key = PlanCache.key(str(ws.root), instruction)
    plan = None if plan_only else cache.get(key)
    plan_timings: list[dict[str, Any]] = []
    if plan is not None:
        yield Progress(f"using the plan from the earlier `plan` request: {len(plan.subtasks)} subtasks")
    else:
        yield Progress("planning" + (" (reasoning on)" if settings.plan_thinking else "") + " …")
        try:
            pr = await make_plan(plan_request, ws, info, llm, settings, overlay, plan_skills)
        except PlanError as e:
            yield Text(f"**smallagent:** couldn't make a usable plan: {e}\n\n"
                       "Try a narrower request, name the files involved, or use the quick model.")
            yield Result({}, None, [], skills=used_skills, plan_timings=e.timings)
            yield Done()
            return
        plan, plan_timings = pr.plan, pr.timings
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
        yield Result({}, plan, [], skills=used_skills, plan_timings=plan_timings)
        yield Done()
        return

    results: list[SubtaskResult] = []
    failed: set[str] = set()
    st_skills: dict[str, str] = {}                      # subtask id -> its skills section
    active: list[sk.Skill] = [s for s in skills if s.name in used_skills]
    for st in topo_order(plan):
        files = ", ".join(st.files) or "-"
        if failed & set(st.depends_on):
            failed.add(st.id)
            yield Progress(f"✗ {st.id} skipped: it depends on {', '.join(sorted(failed & set(st.depends_on)))}")
            continue
        chosen = sk.select(skills, "edit", st.goal, st.files, pinned)
        st_skills[st.id] = skill_section(chosen, settings.skill_tokens, used_skills)
        active += [s for s in chosen if s not in active]
        yield Progress(f"{st.id} {st.kind} {files} …")
        ts = time.monotonic()
        res = await run_subtask(st, ws, overlay, results, llm, settings, instruction, st_skills[st.id])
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

    verification: VerifyResult | None = None
    notes: list[str] = []
    if settings.verify and overlay.changed():
        state: dict[str, Any] = {}
        async for ev in verify_and_fix(ws, config, overlay, results, active, llm, settings,
                                       instruction, st_skills, state):
            yield ev
        verification, notes = state.get("result"), state.get("notes", [])

    changed = overlay.changed()
    checkpoint, apply_note = None, ""
    if mode == "apply" and changed:
        checkpoint, apply_note = await asyncio.to_thread(
            write_changes, ws, changed, results, plan, verification, instruction)
        if checkpoint is not None:
            yield Progress(f"✓ wrote {len(changed)} file(s); checkpoint {checkpoint.id}")
    for r in results:
        if r.text:
            yield Text(f"**{r.subtask.id}:** {r.text}\n\n")
    for path, (old, new) in changed.items():
        yield Text(f"```diff\n{unified_diff(path, old, new)}```\n\n")
    yield Text(report(plan, results, changed, time.monotonic() - t0, verification, notes,
                      checkpoint, apply_note, used_skills))
    yield Result(changed, plan, results, verification, checkpoint, used_skills, plan_timings)
    yield Done()


async def verify_and_fix(ws: Workspace, config, overlay: Overlay, results: list[SubtaskResult],
                         active: list[sk.Skill], llm: LlamaSwap, settings: Settings,
                         instruction: str, st_skills: dict[str, str],
                         state: dict[str, Any]) -> AsyncIterator[Event]:
    """Run the checks on the whole change; on a failure, send it to the subtask it most likely
    belongs to (L0, then L1), and check again. Stops when the checks pass or no subtask that
    could be blamed has an escalation level left (L3: report). Sets state["result"], ["notes"]."""
    owners = {r.subtask.id: r.subtask.files for r in results if r.ok and r.subtask.kind != "explain"}
    by_id = {r.subtask.id: r for r in results if r.subtask.id in owners}
    order = [r.subtask.id for r in results if r.subtask.id in owners]
    plan_checks = {sid: by_id[sid].subtask.check for sid in order}
    extra = [(s.name, c) for s in active for c in s.checks]
    test_files = [f for f in ws.index.files() if is_test_file(f)]
    verifier = Verifier(config)
    notes: list[str] = []
    state["notes"] = notes
    try:
        while True:
            changed = overlay.changed()
            paths = sorted(changed)
            tests = affected_tests(paths, test_files, ws.index.imports_of)
            checks, skipped = build_checks(config, paths, tests, plan_checks, extra)
            notes += [n for n in skipped if n not in notes]
            if not checks:
                if "result" not in state:
                    yield Progress("no checks to run: add `commands` to .smallagent.yaml to "
                                   "verify changes (changed Python files were syntax-checked)")
                break
            yield Progress("checking: " + ", ".join(c.name for c in checks) + " …")
            vr = await asyncio.to_thread(verifier.run, checks, {p: new for p, (_, new) in changed.items()})
            state["result"] = vr
            notes += [d for d in vr.dropped if d not in notes]
            if vr.ok:
                yield Progress(f"✓ checks passed: {vr.summary()}" if vr.results
                               else "no usable checks: each one fails without the change too")
                break
            failure = vr.failures[0]
            output = trim_output(failure.output)
            first = next((ln for ln in reversed(output.splitlines()) if ln.strip()), "")
            yield Progress(f"✗ {failure.check.name} failed ({failure.seconds:.0f} s): {first[:160]}")
            fixed = False
            for sid in attribute(failure, owners, order):
                res = by_id[sid]
                if res.level >= len(FIX_LEVELS):
                    continue
                yield Progress(f"retrying {sid} with the failure ({FIX_LEVELS[res.level]}) …")
                ts = time.monotonic()
                ok, err = await fix_subtask(res, f"$ {failure.check.display()}\n{output}", ws, overlay,
                                            results, llm, settings, instruction, st_skills.get(sid, ""))
                if ok:
                    yield Progress(f"✓ {sid} fixed ({time.monotonic() - ts:.0f} s); checking again")
                    fixed = True
                    break
                yield Progress(f"✗ {sid} {err[:200]}")
            if not fixed:
                yield Progress("✗ checks still fail and no retries are left; reporting")
                break
    finally:
        await asyncio.to_thread(verifier.close)


def write_changes(ws: Workspace, changed: dict, results: list[SubtaskResult], plan: Plan,
                  verification: VerifyResult | None, label: str) -> tuple[Checkpoint | None, str]:
    """Apply mode: write the files, unless the result is partial or failed its checks (then the
    diffs are shown and nothing is written). Returns (checkpoint, a note for the report)."""
    if verification is not None and not verification.ok:
        return None, "Apply mode: nothing was written, because the checks failed."
    if any(not r.ok for r in results) or len(results) < len(plan.subtasks):
        return None, "Apply mode: nothing was written, because some subtasks failed or were skipped."
    try:
        cp = apply_changes(ws.root, changed, label=label)
    except ApplyError as e:
        return None, f"Apply mode: {e}"
    ws.refresh(force=True)
    return cp, ""


def report(plan: Plan, results: list[SubtaskResult], changed: dict, wall: float,
           verification: VerifyResult | None = None, notes: list[str] = (),
           checkpoint: Checkpoint | None = None, apply_note: str = "",
           skills: list[str] = ()) -> str:
    """The closing summary. A template, not a model call: on small machines every model call
    costs tens of seconds (PLAN §5.2 step 5 allows this for the 4 GB profile)."""
    ok = sum(1 for r in results if r.ok)
    lines = [f"**{ok}/{len(plan.subtasks)} subtasks done** in {wall:.0f} s: {plan.summary}"]
    if changed:
        stats = []
        for path, (old, new) in changed.items():
            a, r = diff_stats(old, new)
            stats.append(f"`{path}` (+{a} -{r}{', new' if old is None else ''})")
        if checkpoint is not None:
            lines.append("Written to disk: " + ", ".join(stats) + f". Checkpoint `{checkpoint.id}`: "
                         "send `/undo` or run `agentctl undo` to revert.")
        else:
            lines.append("Proposed changes: " + ", ".join(stats) + ". Nothing was written to disk.")
    if verification is not None and verification.results:
        if verification.ok:
            lines.append("Checks passed: " + verification.summary() + ".")
        else:
            f = verification.failures[0]
            out = trim_output(f.output, REPORT_OUTPUT_LINES)
            lines.append(f"**Checks failed** after the retries: `{f.check.display()}`\n```\n{out}\n```")
    if apply_note:
        lines.append(apply_note)
    failed = [r for r in results if not r.ok]
    for r in failed:
        lines.append(f"- {r.subtask.id} failed: {r.error[:300]}")
    for r in results:
        if r.level:
            lines.append(f"- {r.subtask.id}: {r.level} fix attempt(s) after failed checks "
                         f"(reached {FIX_LEVELS[r.level - 1].split(',')[0]})")
        if r.ok and r.dropped:
            lines.append(f"- {r.subtask.id}: left out a later edit that didn't apply ({r.dropped[:200]}); "
                         "check that the change is complete")
        for n in r.notes if r.ok else []:
            lines.append(f"- {r.subtask.id}: {n}")
    skipped = len(plan.subtasks) - len(results)
    if skipped:
        lines.append(f"- {skipped} subtask(s) skipped because a dependency failed")
    for n in notes:
        lines.append(f"- {n}")
    if skills:
        lines.append("- skills used: " + ", ".join(skills))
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
