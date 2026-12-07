"""Step 3: carry out one subtask with the agent model, reasoning off (PLAN §5.2).

A subtask's prompt holds only: its goal, the target code (the whole file if small, else the
regions around its symbols and goal terms), a little extra context from the ranker (other files,
skeletons and signatures), and a short summary of each earlier subtask's change. Never another
subtask's transcript, and never the conversation.

Edits come back as SEARCH/REPLACE blocks constrained by grammars/edits.gbnf, which only allows
the subtask's own files. If they don't apply, the error and the actual lines go back to the
model once. Changed Python files must parse (the syntax gate), or that is an apply error too.

When a check fails later (verify.py), `fix_subtask` sends the failure to the same subtask, with
the subtask's own context rebuilt from the current files: L0 with reasoning off, then L1 with
reasoning on (PLAN §5.2 step 4). The retry prompt never holds another subtask's transcript, nor
this subtask's earlier attempts: its change is already in the files it is shown.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from orchestrator.config import GRAMMARS_DIR, Settings, load_prompt
from orchestrator.context.engine import Workspace
from orchestrator.context.index_fts import make_chunks, split_identifier
from orchestrator.context.ranker import Ranker, parse_request
from orchestrator.context.symbols_treesitter import extract, language_of
from orchestrator.edits import (REPLACE, Applied, EditError, Overlay, apply_blocks, check_imports,
                                diff_stats, parse_blocks, unified_diff)
from orchestrator.llm import LlamaSwap, LLMError
from orchestrator.messages import estimate_tokens
from orchestrator.planner import Subtask
from orchestrator.verify import syntax_errors

log = logging.getLogger("smallagent")

EDIT_SAMPLING = {"temperature": 0.2, "top_p": 0.8, "top_k": 20}
EXPLAIN_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
TARGET_SHARE = 0.7          # of the code budget, for the files being changed
REGION_PAD = 3              # lines around a target region
SUMMARY_DIFF_LINES = 14


@dataclass
class SubtaskResult:
    subtask: Subtask
    ok: bool
    applied: list[Applied] = field(default_factory=list)
    error: str = ""
    text: str = ""                 # the answer of an explain subtask
    attempts: int = 0
    timings: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""              # what later subtasks see of this one
    dropped: str = ""              # a later block that didn't apply and was left out
    notes: list[str] = field(default_factory=list)   # repairs made to the model's edit
    prompt_tokens: int = 0
    level: int = 0                 # escalation steps used after checks failed (0, 1 = L0, 2 = L1)


# --------------------------------------------------------------------------- target code

def _terms(st: Subtask) -> set[str]:
    words = set()
    for s in st.symbols:
        words.update(split_identifier(s.rsplit(".", 1)[-1]))
    for w in st.goal.replace("`", " ").split():
        w = w.strip(".,:;()'\"")
        if len(w) > 3:
            words.update(split_identifier(w))
    return {w for w in words if len(w) > 2}


def target_view(path: str, content: str | None, st: Subtask, budget: int) -> tuple[str, int]:
    """(text, tokens): the file whole if it fits, else its most relevant regions."""
    lang = language_of(path)
    if content is None:
        return f"{path} (new file, does not exist yet)", 12
    if estimate_tokens(content) + 12 <= budget:
        return f"{path}\n```{lang}\n{content.rstrip()}\n```", estimate_tokens(content) + 12

    lines = content.splitlines()
    syms = None
    try:
        syms = extract(lang, content.encode("utf-8")) if lang else None
    except Exception:
        syms = None
    chunks = make_chunks(len(lines), syms.defs if syms else [], lines)
    wanted = {s.rsplit(".", 1)[-1] for s in st.symbols}
    terms = _terms(st)
    scored = []
    for start, end, symbol, _ in chunks:
        text = "\n".join(lines[start - 1:end])
        low = text.lower()
        score = 0.0
        if symbol and symbol.rsplit(".", 1)[-1] in wanted:
            score += 10
        score += sum(3 for w in wanted if w and w in text)
        score += sum(1 for t in terms if t in low)
        if score:
            scored.append((score, start, end))
    if not scored:                                  # nothing matched: show the top of the file
        scored = [(1, 1, min(len(lines), 60))]
    regions: list[tuple[int, int]] = []
    used = 12
    for _, start, end in sorted(scored, key=lambda x: -x[0]):
        s, e = max(1, start - REGION_PAD), min(len(lines), end + REGION_PAD)
        cost = estimate_tokens("\n".join(lines[s - 1:e])) + 8
        if used + cost > budget:
            continue
        regions.append((s, e))
        used += cost
    if not regions:
        # Even the best region is too big: show it unpadded, cut to the budget.
        _, s, e = max(scored, key=lambda x: x[0])
        while e > s and estimate_tokens("\n".join(lines[s - 1:e])) + 20 > budget:
            e -= 1
        regions.append((s, e))
        used += estimate_tokens("\n".join(lines[s - 1:e])) + 20
    regions.sort()
    merged: list[list[int]] = []
    for s, e in regions:
        if merged and s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    parts = [f"{path} ({len(lines)} lines; only the relevant parts are shown)"]
    for s, e in merged:
        parts.append(f"lines {s}-{e}:\n```{lang}\n" + "\n".join(lines[s - 1:e]) + "\n```")
    return "\n".join(parts), used


def change_summary(st: Subtask, overlay: Overlay, paths: list[str]) -> str:
    """One subtask's change as later subtasks see it: the goal and a trimmed diff."""
    out = [f"{st.id} ({st.kind}, done): {st.goal}"]
    for p in paths:
        old, new = overlay.originals.get(p), overlay.files.get(p)
        if new is None:
            continue
        add, rem = diff_stats(old, new)
        diff = unified_diff(p, old, new, context=1).splitlines()[2:]
        if len(diff) > SUMMARY_DIFF_LINES:
            diff = diff[:SUMMARY_DIFF_LINES] + [f"... ({len(diff) - SUMMARY_DIFF_LINES} more diff lines)"]
        out.append(f"changed {p} (+{add} -{rem}):\n```diff\n" + "\n".join(diff) + "\n```")
    return "\n".join(out)


def edit_grammar(paths: list[str]) -> str:
    text = (GRAMMARS_DIR / "edits.gbnf").read_text(encoding="utf-8")
    rules = "\n".join(line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    literals = " | ".join('"' + p.replace("\\", "\\\\").replace('"', '\\"') + '"' for p in paths)
    return rules.replace("{paths}", literals or '"unknown"')


def build_messages(st: Subtask, ws: Workspace, overlay: Overlay, prior: list[SubtaskResult],
                   settings: Settings, system: str, request: str = "", skills: str = "",
                   feedback: str = "") -> list[dict]:
    budget = settings.code_context_tokens
    target_budget = int(budget * TARGET_SHARE)
    per_file = target_budget // max(1, len(st.files))
    targets, used = [], 0
    for p in st.files:
        text, tokens = target_view(p, overlay.read(p), st, per_file)
        targets.append(text)
        used += tokens

    # Extra context: definitions, skeletons and usages from other files, from the ranker.
    extra = ""
    left = budget - used
    if left > 150:
        query = st.goal + " " + " ".join(f"`{s}`" for s in st.symbols)
        pack = Ranker(ws.index, min(left, int(budget * 0.4))).rank(parse_request(query), set(st.files))
        extra = pack.render()

    deps = set(st.depends_on)
    earlier = [r for r in prior if r.ok and r.summary and r.subtask.id != st.id]
    history = [r.summary if r.subtask.id in deps else r.summary.split("\n", 1)[0] for r in earlier]

    parts = []
    if extra:
        parts.append("Related code from other files:\n\n" + extra)
    if history:
        parts.append("Earlier subtasks of this request:\n" + "\n".join(history))
    parts.append(("Files to change:\n\n" if st.kind != "explain" else "Code:\n\n") + "\n\n".join(targets))
    if skills:
        parts.append(skills)
    if request:
        # The planner's goal paraphrases the request and can lose exact names, formats and
        # examples (seen in the M4 bench). The request is short and from the user, so each
        # subtask gets it verbatim, as a reference.
        parts.append("The user's whole request, for reference only (other subtasks do the other "
                     "parts; keep its names and formats):\n" + trim_request(request))
    if feedback:
        parts.append(feedback)
    task = f"Task {st.id} ({st.kind}): {st.goal}"
    if st.symbols:
        task += f"\nSymbols: {', '.join(st.symbols)}"
    if st.kind == "explain":
        task += "\nAnswer briefly."
    else:
        task += (f"\nFiles you may change: {', '.join(st.files)}"
                 "\nDo only this task. Write the SEARCH/REPLACE blocks.")
    parts.append(task)
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


# --------------------------------------------------------------------------- running

def trim_request(request: str, max_tokens: int = 300) -> str:
    text = request.strip()
    max_chars = int(max_tokens * 3.2)
    return text if len(text) <= max_chars else text[:max_chars] + " [...]"


def apply_output(out: "EditOutput", st: Subtask, overlay: Overlay,
                 max_tokens: int) -> tuple[list[Applied], list[str]]:
    """Apply a generated edit to the overlay and run the gates (imports, syntax). Returns
    (applied, notes about repairs); raises EditError with the overlay unchanged."""
    if out.error is not None:
        raise out.error
    if not out.blocks:
        raise EditError(f"the output was cut off at {max_tokens} tokens before a complete "
                        "edit block" if out.finish == "length" else "no edit blocks in the output")
    snap = overlay.snapshot()
    applied = apply_blocks(overlay, out.blocks, allowed=set(st.files))
    paths = sorted({a.path for a in applied})
    bad, removed = check_imports(overlay, paths)
    errors = [] if bad else syntax_errors({p: overlay.read(p) or "" for p in paths})
    if bad or errors:
        overlay.restore(snap)
        raise EditError(bad or ("the changed code does not parse: " + "; ".join(errors)))
    notes = [f"removed an import of {b.name}, which {b.module_file} does not define" for b in removed]
    return applied, notes


async def run_subtask(st: Subtask, ws: Workspace, overlay: Overlay, prior: list[SubtaskResult],
                      llm: LlamaSwap, settings: Settings, request: str = "",
                      skills: str = "") -> SubtaskResult:
    if st.kind == "explain":
        return await _explain(st, ws, overlay, prior, llm, settings, request, skills)
    res = SubtaskResult(st, ok=False)
    messages = build_messages(st, ws, overlay, prior, settings, load_prompt("edit"), request, skills)
    res.prompt_tokens = sum(estimate_tokens(m["content"]) for m in messages)
    grammar = edit_grammar(st.files)
    max_tokens = edit_token_cap(st, overlay, settings)
    for attempt in (1, 2):
        res.attempts = attempt
        try:
            out = await generate_edits(llm, settings, messages, grammar, max_tokens, overlay, set(st.files))
        except LLMError as e:
            res.error = f"model call failed: {e}"
            return res
        res.timings.append(out.timings)
        log.info("%s attempt %d: finish=%s stopped=%s timings=%s\n%s", st.id, attempt, out.finish,
                 out.stopped, out.timings, out.text)
        try:
            res.applied, res.notes = apply_output(out, st, overlay, max_tokens)
        except EditError as e:
            res.error = str(e)
            log.info("%s attempt %d failed: %s", st.id, attempt, e)
            messages = [*messages, {"role": "assistant", "content": out.text},
                        {"role": "user", "content": "That edit could not be applied: " + e.for_model()
                         + "\nWrite all the blocks for this task again, with SEARCH copied exactly "
                           "from the current file."}]
            continue
        if not any(a.how not in ("already", "noop") for a in res.applied):
            res.error = "the edit changed nothing"
            messages = [*messages, {"role": "assistant", "content": out.text},
                        {"role": "user", "content": "Those blocks change nothing. Write the blocks "
                                                    "that make the change the task asks for."}]
            continue
        res.ok, res.error, res.dropped = True, "", out.dropped
        res.summary = change_summary(st, overlay, sorted({a.path for a in res.applied}))
        return res
    return res


FIX_LEVELS = ("L0, reasoning off", "L1, reasoning on")


async def fix_subtask(res: SubtaskResult, failure: str, ws: Workspace, overlay: Overlay,
                      prior: list[SubtaskResult], llm: LlamaSwap, settings: Settings,
                      request: str = "", skills: str = "") -> tuple[bool, str]:
    """One escalation step for a subtask whose change failed a check: L0 (reasoning off) on the
    first call, L1 (reasoning on) on the second. The prompt is the subtask's own context,
    rebuilt from the current files (which already hold its change), plus the failure output.
    Returns (whether a fix was applied, what went wrong otherwise); `res` is updated in place.
    The overlay is left unchanged when no fix applies."""
    st = res.subtask
    if res.level >= len(FIX_LEVELS):
        return False, "no escalation level left"
    level = res.level
    res.level += 1
    thinking = level == 1
    feedback = (f"Your change for task {st.id} is already in the files above, but a check failed:\n"
                f"```\n{failure.strip()}\n```\nFix the cause of this failure in the files you may "
                "change. Write only the SEARCH/REPLACE blocks for the fix.")
    messages = build_messages(st, ws, overlay, prior, settings, load_prompt("edit"), request,
                              skills, feedback)
    max_tokens = edit_token_cap(st, overlay, settings)
    try:
        # L1 has no grammar: whether llama-server applies a GBNF grammar only after thinking
        # (as it does for a JSON schema) is unverified, and the applier checks the paths anyway.
        out = await generate_edits(llm, settings, messages, None if thinking else edit_grammar(st.files),
                                   max_tokens, overlay, set(st.files), thinking=thinking,
                                   thinking_budget=settings.fix_thinking_budget)
    except LLMError as e:
        return False, f"model call failed: {e}"
    res.timings.append(out.timings)
    res.attempts += 1
    log.info("%s fix %s: finish=%s stopped=%s timings=%s\n%s", st.id, FIX_LEVELS[level], out.finish,
             out.stopped, out.timings, out.text)
    try:
        applied, notes = apply_output(out, st, overlay, max_tokens)
    except EditError as e:
        return False, f"the fix could not be applied: {e}"
    if not any(a.how not in ("already", "noop") for a in applied):
        return False, "the fix changed nothing"
    res.applied += applied
    res.notes += notes
    res.summary = change_summary(st, overlay, sorted({a.path for a in res.applied}))
    return True, ""


@dataclass
class EditOutput:
    text: str                       # what the model wrote (up to where we stopped it)
    blocks: list                    # complete blocks worth applying
    finish: str | None
    stopped: str = ""               # why generation was cut short by us, if it was
    error: EditError | None = None  # the first block that failed to apply
    dropped: str = ""               # a failing block after good ones, which was left out
    timings: dict[str, Any] = field(default_factory=dict)


def edit_token_cap(st: Subtask, overlay: Overlay, settings: Settings) -> int:
    """Enough tokens to rewrite every target region twice over, at most edit_max_tokens. A
    model that loops then wastes less time."""
    target = sum(estimate_tokens(overlay.read(p) or "") for p in st.files)
    target = min(target, int(settings.code_context_tokens * TARGET_SHARE))
    return max(256, min(settings.edit_max_tokens, 200 + 2 * target))


async def generate_edits(llm: LlamaSwap, settings: Settings, messages: list[dict], grammar: str | None,
                         max_tokens: int, overlay: Overlay, allowed: set[str], thinking: bool = False,
                         thinking_budget: int = 0) -> EditOutput:
    """Stream the edit, checking each block as it completes against a scratch copy of the
    overlay. Stop as soon as a block fails, or changes nothing because its change is already
    made: small models tend to restate their edits instead of stopping, and every token costs
    ~0.3 s on old GPUs. Closing the stream makes llama-server stop generating."""
    scratch = Overlay(overlay.root, dict(overlay.files), dict(overlay.originals))
    text, finish, timings = "", None, {}
    good: list = []
    seen = 0
    out = EditOutput("", [], None)
    stream = llm.stream_chat(settings.agent_model, messages, thinking=thinking,
                             max_tokens=max_tokens + (thinking_budget if thinking else 0),
                             grammar=grammar, sampling=EDIT_SAMPLING,
                             extra={"thinking_budget_tokens": thinking_budget} if thinking else None)
    try:
        async for d in stream:
            text += d.content
            if d.timings:
                timings = d.timings
            if d.finish_reason:
                finish = d.finish_reason
            complete = text.count(REPLACE + "\n") + (1 if text.rstrip().endswith(REPLACE) and finish else 0)
            if complete <= seen:
                continue
            try:
                blocks = parse_blocks(text[: text.rfind(REPLACE) + len(REPLACE)])
            except EditError as e:
                # A malformed block after good ones is the model rambling on: keep the good ones.
                out.error = None if good else e
                out.stopped = "unparseable block"
                break
            for b in blocks[seen:]:
                try:
                    applied = apply_blocks(scratch, [b], allowed=allowed)
                except EditError as e:
                    if good:
                        # Seen live: after the real change the model drifts into other
                        # subtasks' work or restates edits. Keep what applied, say what was
                        # dropped (M5's checks catch a change that was really needed).
                        out.dropped = f"block {len(good) + 1}: {e}"
                        out.stopped = "a later block failed; kept the earlier ones"
                    else:
                        out.error, out.stopped = e, "a block failed"
                    break
                if applied[0].how in ("already", "noop") and good:
                    out.stopped = f"block {len(good) + 1} repeats an earlier change"
                    break
                good.append(b)
            seen = len(blocks)
            if out.stopped:
                break
    finally:
        await stream.aclose()
    out.text, out.blocks, out.finish = text, good, finish
    out.timings = timings or {"predicted_n_est": estimate_tokens(text), "stopped_early": True}
    return out


async def _explain(st: Subtask, ws: Workspace, overlay: Overlay, prior: list[SubtaskResult],
                   llm: LlamaSwap, settings: Settings, request: str = "", skills: str = "") -> SubtaskResult:
    res = SubtaskResult(st, ok=False, attempts=1)
    messages = build_messages(st, ws, overlay, prior, settings, load_prompt("quick"), request, skills)
    res.prompt_tokens = sum(estimate_tokens(m["content"]) for m in messages)
    try:
        r = await llm.chat(settings.agent_model, messages, thinking=False,
                           max_tokens=settings.max_answer_tokens, sampling=EXPLAIN_SAMPLING)
    except LLMError as e:
        res.error = f"model call failed: {e}"
        return res
    res.timings.append(r.timings)
    res.ok, res.text = True, r.content.strip()
    res.summary = f"{st.id} (explain, done): {st.goal}"
    return res
