"""Chat message helpers: text extraction, progress lines, and fitting a token budget."""

from __future__ import annotations

import math
import re
from typing import Any

# Progress lines are streamed into the chat as markdown quotes with this marker. Clients send
# them back in the history of later turns; strip_progress removes them before any model sees them.
PROGRESS_MARK = "> ⏵ "          # "> ⏵ "
_PROGRESS_RE = re.compile(r"^> ⏵ [^\n]*\n*", re.MULTILINE)

CHARS_PER_TOKEN = 3.2                # conservative for code; real counts come from llama-server


def progress_line(text: str) -> str:
    return f"{PROGRESS_MARK}{text}\n\n"


def strip_progress(text: str) -> str:
    return _PROGRESS_RE.sub("", text)


def text_of(content: Any) -> str:
    """Message content as plain text (OpenAI content may be a string or a list of parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content
                         if isinstance(p, dict) and p.get("type") == "text")
    return str(content)


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN) + 4


def last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return text_of(m.get("content"))
    return ""


def clean_history(messages: list[dict]) -> list[dict]:
    """User and assistant turns as plain text, without system messages, tool traffic or our
    own progress lines."""
    out = []
    for m in messages:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        text = text_of(m.get("content"))
        if role == "assistant":
            text = strip_progress(text).strip()
        if text:
            out.append({"role": role, "content": text})
    return out


def truncate_middle(text: str, max_tokens: int) -> str:
    """Cut the middle out of an over-long message. The end is kept whole, because the
    instruction usually comes last and small models attend most to recent tokens."""
    max_chars = int(max(0, max_tokens - 16) * CHARS_PER_TOKEN)
    if len(text) <= max_chars:
        return text
    head = max_chars // 4
    tail = max_chars - head
    return text[:head] + "\n\n[... trimmed to fit the context window ...]\n\n" + text[-tail:]


def fit_budget(history: list[dict], budget_tokens: int) -> list[dict]:
    """The newest turns that fit in budget_tokens. The last user message is always kept,
    trimmed in the middle if it alone is too long."""
    if not history:
        return []
    last = dict(history[-1])
    if estimate_tokens(last["content"]) > budget_tokens:
        last["content"] = truncate_middle(last["content"], budget_tokens)
    kept = [last]
    used = estimate_tokens(last["content"])
    for m in reversed(history[:-1]):
        cost = estimate_tokens(m["content"])
        if used + cost > budget_tokens:
            break
        kept.append(m)
        used += cost
    kept.reverse()
    # A chat template expects the conversation to start with a user turn.
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    return kept
