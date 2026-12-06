"""Step 0: decide quick (answer directly) or smart (plan -> subtasks -> verify).

Rules first. Only when they can't decide, one tiny schema-constrained call goes to whichever
chat model is already loaded (PLAN §5.2 step 0).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from orchestrator.config import Settings, load_prompt, load_schema
from orchestrator.llm import LlamaSwap, LLMError

Route = Literal["quick", "smart"]


@dataclass
class Decision:
    route: Route
    source: str        # override | rules | model | fallback
    reason: str


_FENCE_RE = re.compile(r"```.*?(```|$)", re.DOTALL)
_OVERRIDE_RE = re.compile(r"^\s*[!/](quick|smart)\b", re.IGNORECASE)

QUESTION_START = re.compile(
    r"^\s*(what|why|how|where|when|which|who|whose|is|are|was|does|do|did|can|could|should|"
    r"would|will|explain|describe|summari[sz]e|tell me|show me|walk me through|compare|"
    r"what's|how's|why's)\b", re.IGNORECASE)
EXPLAIN_WORDS = re.compile(
    r"\b(explain|what does|what is|what are|how does|how do|why does|why is|meaning of|"
    r"difference between|overview|summari[sz]e|understand)\b", re.IGNORECASE)
EDIT_WORDS = re.compile(
    r"\b(add|implement|refactor|fix|rename|change|update|modify|create|write|remove|delete|"
    r"replace|convert|migrate|extract|move|optimi[sz]e|rewrite|introduce|split|merge|"
    r"generate|make (it|this|the)|port|upgrade|support)\b", re.IGNORECASE)
PATH_RE = re.compile(r"(?<![\w/])[\w.-]+(?:/[\w.-]+)*\.(?:py|ts|tsx|js|jsx|go|rs|java|c|cc|cpp|h|"
                     r"hpp|cs|rb|php|kt|swift|sql|yaml|yml|json|toml|md|sh)\b")


def request_text(text: str) -> str:
    """The request without pasted code, which would trip the keyword rules."""
    return _FENCE_RE.sub(" ", text).strip()


def rule_route(text: str) -> Decision | None:
    if m := _OVERRIDE_RE.match(text):
        return Decision(m.group(1).lower(), "override", f"!{m.group(1).lower()} prefix")
    req = request_text(text)
    if not req:
        return None
    question = bool(QUESTION_START.match(req)) or req.rstrip().endswith("?")
    explain = bool(EXPLAIN_WORDS.search(req))
    edits = [m.group(0).lower() for m in EDIT_WORDS.finditer(req)]
    files = set(PATH_RE.findall(req))

    if explain and not edits:
        return Decision("quick", "rules", "asks for an explanation")
    if question and not edits:
        return Decision("quick", "rules", "a question")
    if edits and not question:
        why = f"edit verb '{edits[0]}'"
        if len(files) >= 2:
            why += f", {len(files)} files"
        return Decision("smart", "rules", why)
    if len(files) >= 2 and not question:
        return Decision("smart", "rules", f"{len(files)} files")
    return None   # both signals, or neither: ask a model


def pick_triage_model(running: dict[str, str], settings: Settings) -> str:
    for mid in settings.triage_models:
        if running.get(mid) == "ready":
            return mid
    # Nothing chat-capable is loaded; the agent is needed for the answer anyway.
    return settings.agent_model


async def triage(text: str, llm: LlamaSwap, settings: Settings) -> Decision:
    decision = rule_route(text)
    if decision is not None:
        return decision
    model = pick_triage_model(await llm.running(), settings)
    try:
        result = await llm.chat(
            model,
            [{"role": "system", "content": load_prompt("triage")},
             {"role": "user", "content": request_text(text)[:2000] or text[:2000]}],
            thinking=False, max_tokens=16, json_schema=load_schema("route"),
            sampling={"temperature": 0})
        route = json.loads(result.content)["route"]
        if route in ("quick", "smart"):
            return Decision(route, "model", f"classified by {model}")
    except (LLMError, ValueError, KeyError, TypeError) as e:
        return Decision("quick", "fallback", f"triage call failed: {str(e)[:80]}")
    return Decision("quick", "fallback", "unexpected triage output")
