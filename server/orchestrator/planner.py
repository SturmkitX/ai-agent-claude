"""Step 2: plan a request as subtasks (PLAN §5.2).

One call to the agent with reasoning on (with a token budget) and the output constrained by
grammars/plan.json, so the plan always parses. The orchestrator then checks it: paths exist
(unless kind=create), dependencies name real subtasks and have no cycles, and symbols resolve
(unresolved ones are only noted: new names are legitimate, and symbols just steer context). A plan that fails the checks is sent
back once with the problems listed; a second failure is reported to the user.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from orchestrator.config import Settings, load_prompt, load_schema
from orchestrator.context.engine import Workspace
from orchestrator.context.ranker import RequestInfo
from orchestrator.edits import Overlay, normalize_path
from orchestrator.llm import LlamaSwap, LLMError
from orchestrator.messages import estimate_tokens

log = logging.getLogger("smallagent")

MAX_SUBTASKS = 6
MAX_FILES = 2
KINDS = ("edit", "create", "test", "explain")
MAX_LISTED_FILES = 60


class PlanError(Exception):
    def __init__(self, message: str, timings: list[dict] | None = None):
        super().__init__(message)
        self.timings = timings or []      # the model calls spent before planning gave up


@dataclass
class Subtask:
    id: str
    kind: str
    goal: str
    files: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    check: str = ""


@dataclass
class Plan:
    summary: str
    subtasks: list[Subtask]
    notes: list[str] = field(default_factory=list)     # what validation changed

    def to_dict(self) -> dict:
        return {"summary": self.summary, "subtasks": [asdict(s) for s in self.subtasks]}

    def render(self) -> str:
        lines = [f"**Plan:** {self.summary}", ""]
        for s in self.subtasks:
            files = ", ".join(f"`{f}`" for f in s.files) or "no files"
            deps = f" (after {', '.join(s.depends_on)})" if s.depends_on else ""
            lines.append(f"{s.id}. **{s.kind}** {files}{deps}: {s.goal}")
            if s.check:
                lines.append(f"    check: {s.check}")
        return "\n".join(lines)


@dataclass
class PlanResult:
    plan: Plan
    attempts: int
    timings: list[dict[str, Any]]
    reasoning_chars: int = 0


def parse_plan(text: str) -> Plan:
    """A Plan from the model's JSON. Raises PlanError if the shape is wrong."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise PlanError(f"the plan is not valid JSON ({e.msg} at {e.pos}); "
                        "was the output cut off by max_tokens?") from e
    if not isinstance(data, dict) or not isinstance(data.get("subtasks"), list):
        raise PlanError("the plan has no subtasks list")
    subtasks = []
    for raw in data["subtasks"]:
        if not isinstance(raw, dict):
            raise PlanError("a subtask is not an object")
        try:
            subtasks.append(Subtask(
                id=str(raw["id"]), kind=str(raw["kind"]), goal=str(raw["goal"]).strip(),
                files=[normalize_path(str(f)) for f in raw.get("files") or []],
                symbols=[str(s).strip().removesuffix("()") for s in raw.get("symbols") or [] if str(s).strip()],
                depends_on=[str(d) for d in raw.get("depends_on") or []],
                check=str(raw.get("check") or "").strip()))
        except KeyError as e:
            raise PlanError(f"a subtask is missing {e}") from e
    return Plan(summary=str(data.get("summary", "")).strip(), subtasks=subtasks)


def topo_order(plan: Plan) -> list[Subtask]:
    """Subtasks in dependency order, stable otherwise. Raises PlanError on a cycle."""
    by_id = {s.id: s for s in plan.subtasks}
    order, state = [], {}

    def visit(s: Subtask, chain: list[str]) -> None:
        if state.get(s.id) == "done":
            return
        if state.get(s.id) == "visiting":
            raise PlanError("dependency cycle: " + " -> ".join([*chain, s.id]))
        state[s.id] = "visiting"
        for d in s.depends_on:
            if d in by_id:
                visit(by_id[d], [*chain, s.id])
        state[s.id] = "done"
        order.append(s)

    for s in plan.subtasks:
        visit(s, [])
    return order


def validate(plan: Plan, ws: Workspace, overlay: Overlay | None = None) -> list[str]:
    """Problems that need a re-plan. Fixes what it safely can in place (path spelling,
    unresolved symbols, self-dependencies) and records those fixes in plan.notes."""
    problems: list[str] = []
    ix = ws.index
    if not plan.subtasks:
        return ["the plan has no subtasks"]
    if len(plan.subtasks) > MAX_SUBTASKS:
        problems.append(f"{len(plan.subtasks)} subtasks; the limit is {MAX_SUBTASKS}: plan more coarsely")
    ids = [s.id for s in plan.subtasks]
    if len(set(ids)) != len(ids):
        problems.append("subtask ids repeat: " + ", ".join(ids))
    creates = {f for s in plan.subtasks if s.kind == "create" for f in s.files}
    for s in plan.subtasks:
        if s.kind not in KINDS:
            problems.append(f"{s.id}: unknown kind {s.kind!r}")
        if len(s.files) > MAX_FILES:
            problems.append(f"{s.id} touches {len(s.files)} files; the limit is {MAX_FILES}: split it")
        if s.kind in ("edit", "create", "test") and not s.files:
            problems.append(f"{s.id} ({s.kind}) names no file")
        fixed = []
        for f in s.files:
            exists = ix.has_file(f) or (overlay is not None and overlay.exists(f))
            if exists:
                fixed.append(f)
                continue
            resolved = ix.resolve_path(f)
            if resolved:
                plan.notes.append(f"{s.id}: path {f} -> {resolved}")
                fixed.append(resolved)
            elif s.kind in ("create", "test") or f in creates:
                fixed.append(f)                    # a new file
            else:
                problems.append(f"{s.id}: file {f} does not exist (kind {s.kind}); "
                                "use a listed path, or kind create for a new file")
                fixed.append(f)
        s.files = list(dict.fromkeys(fixed))
        if s.id in s.depends_on:
            s.depends_on.remove(s.id)
            plan.notes.append(f"{s.id}: removed dependency on itself")
        for d in list(s.depends_on):
            if d not in ids:
                s.depends_on.remove(d)
                plan.notes.append(f"{s.id}: removed dependency on missing {d}")
        unresolved = [n for n in s.symbols if not ix.definitions(n, limit=1)]
        if unresolved and s.kind not in ("create",):
            # New names (a function being added, a renamed symbol) are legitimate and only
            # steer context, so they are noted rather than sent back for a re-plan.
            plan.notes.append(f"{s.id}: new or unknown symbols {', '.join(unresolved)}")
    try:
        topo_order(plan)
    except PlanError as e:
        problems.append(str(e))
    return problems


def file_list(ws: Workspace, info: RequestInfo, pack_paths: list[str]) -> list[str]:
    """Paths the planner may use, most relevant first: the context's files, files that use
    the named symbols, then (in small projects) every source file."""
    ix = ws.index
    out = list(pack_paths)
    for n in info.names:
        for d in ix.definitions(n, limit=4):
            out.append(d.path)
        for p, _, _ in ix.references(n.rsplit(".", 1)[-1], limit=10):
            out.append(p)
    for raw in info.paths:
        p = ix.resolve_path(raw)
        if p:
            out.insert(0, p)
    files = ix.files()
    code = [f for f in files if (ix.file_info(f) or ("", 0))[0] not in ("", "text", "markdown", "rst", "json")]
    if len(code) <= MAX_LISTED_FILES:
        out.extend(code)
    return list(dict.fromkeys(out))[:MAX_LISTED_FILES]


def build_messages(request: str, context: str, files: list[str], feedback: str = "",
                   skills: str = "") -> list[dict]:
    parts = []
    if context:
        parts.append("Repository context:\n\n" + context)
    if files:
        parts.append("Files in the repository (most relevant first):\n" + "\n".join(files))
    if skills:
        parts.append(skills)
    parts.append("Request:\n" + request.strip())
    if feedback:
        parts.append(feedback)
    parts.append("Write the plan as JSON.")
    return [{"role": "system", "content": load_prompt("plan")},
            {"role": "user", "content": "\n\n".join(parts)}]


async def make_plan(request: str, ws: Workspace, info: RequestInfo, llm: LlamaSwap,
                    settings: Settings, overlay: Overlay | None = None, skills: str = "") -> PlanResult:
    pack = ws.gather(info, settings.plan_context_tokens)
    files = file_list(ws, info, pack.paths())
    context = pack.render()
    schema = load_schema("plan")
    timings: list[dict] = []
    feedback = ""
    reasoning = 0
    for attempt in (1, 2):
        messages = build_messages(request, context, files, feedback, skills)
        log.info("plan attempt %d: ~%d prompt tokens", attempt,
                 sum(estimate_tokens(m["content"]) for m in messages))
        thinking = settings.plan_thinking
        sampling = ({"temperature": 0.6, "top_p": 0.95, "top_k": 20} if thinking
                    else {"temperature": 0.3, "top_p": 0.8, "top_k": 20})
        try:
            r = await llm.chat(settings.agent_model, messages, thinking=thinking,
                               max_tokens=settings.plan_max_tokens, json_schema=schema,
                               sampling=sampling,
                               extra={"thinking_budget_tokens": settings.plan_thinking_budget}
                               if thinking else None)
        except LLMError as e:
            raise PlanError(f"the planning call failed: {e}", timings) from e
        timings.append(r.timings)
        reasoning += len(r.reasoning)
        log.info("plan attempt %d: finish=%s timings=%s reasoning=%d chars\n%s", attempt,
                 r.finish_reason, {k: r.timings.get(k) for k in ("prompt_n", "predicted_n")},
                 len(r.reasoning), r.content)
        try:
            plan = parse_plan(r.content)
        except PlanError as e:
            log.info("plan attempt %d unparseable: %s", attempt, e)
            if r.finish_reason == "length" and thinking:
                # Thinking used up max_tokens: try again without it (the grammar still applies).
                settings = _replace(settings, plan_thinking=False)
            feedback = f"Your previous answer was rejected: {e}"
            continue
        problems = validate(plan, ws, overlay)
        if not problems:
            return PlanResult(plan, attempt, timings, reasoning)
        feedback = ("Your previous plan was rejected:\n" + "\n".join(f"- {p}" for p in problems)
                    + "\nFix these problems.")
        log.info("plan rejected: %s", problems)
    raise PlanError(feedback.replace("Your previous plan was rejected", "The plan was rejected twice")
                    .replace("\nFix these problems.", ""), timings)


def _replace(settings: Settings, **kw) -> Settings:
    from dataclasses import replace
    return replace(settings, **kw)
