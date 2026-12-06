"""Client for llama-swap's OpenAI-compatible API.

Every call states whether the model may think (`enable_thinking`), and can constrain the output
with a JSON schema (`response_format`) or a GBNF grammar (`grammar`), as PLAN §5 requires.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx


class LLMError(RuntimeError):
    """llama-swap or llama-server failed, or is unreachable."""


@dataclass
class Delta:
    content: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    timings: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResult:
    content: str
    reasoning: str
    finish_reason: str | None
    timings: dict[str, Any]


# Sampling fields passed through from a client request when present.
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                 "frequency_penalty", "repeat_penalty", "seed", "stop")


class LlamaSwap:
    def __init__(self, base_url: str, timeout_s: float = 900,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url
        self._client = httpx.AsyncClient(
            base_url=base_url, transport=transport,
            timeout=httpx.Timeout(timeout_s, connect=5.0))

    async def aclose(self) -> None:
        await self._client.aclose()

    async def running(self) -> dict[str, str]:
        """{model id: state} for the models llama-swap has loaded; {} if unreachable."""
        try:
            r = await self._client.get("/running", timeout=3.0)
            r.raise_for_status()
            return {m.get("model"): m.get("state") for m in r.json().get("running", [])}
        except (httpx.HTTPError, ValueError):
            return {}

    @staticmethod
    def build_body(model: str, messages: list[dict], *, thinking: bool = False,
                   max_tokens: int | None = None, json_schema: dict | None = None,
                   grammar: str | None = None, sampling: dict | None = None,
                   stream: bool = False, extra: dict | None = None) -> dict:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        if max_tokens:
            body["max_tokens"] = max_tokens
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "output", "schema": json_schema}}
        if grammar is not None:
            body["grammar"] = grammar
        for k, v in (sampling or {}).items():
            if k in SAMPLING_KEYS and v is not None:
                body[k] = v
        for k, v in (extra or {}).items():       # llama-server fields, e.g. thinking_budget_tokens
            if v is not None:
                body[k] = v
        return body

    async def chat(self, model: str, messages: list[dict], **kw) -> ChatResult:
        body = self.build_body(model, messages, stream=False, **kw)
        try:
            r = await self._client.post("/v1/chat/completions", json=body)
        except httpx.HTTPError as e:
            raise LLMError(f"llama-swap unreachable at {self.base_url}: {e}") from e
        if r.status_code != 200:
            raise LLMError(f"{model}: HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})
        return ChatResult(content=msg.get("content") or "",
                          reasoning=msg.get("reasoning_content") or "",
                          finish_reason=choice.get("finish_reason"),
                          timings=data.get("timings", {}))

    async def stream_chat(self, model: str, messages: list[dict], **kw) -> AsyncIterator[Delta]:
        body = self.build_body(model, messages, stream=True, **kw)
        try:
            async with self._client.stream("POST", "/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    text = (await r.aread()).decode("utf-8", "replace")
                    raise LLMError(f"{model}: HTTP {r.status_code}: {text[:300]}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if "error" in data:
                        raise LLMError(f"{model}: {data['error']}")
                    choices = data.get("choices") or [{}]
                    d = choices[0].get("delta") or {}
                    yield Delta(content=d.get("content") or "",
                                reasoning=d.get("reasoning_content") or "",
                                finish_reason=choices[0].get("finish_reason"),
                                timings=data.get("timings") or {})
        except httpx.HTTPError as e:
            raise LLMError(f"llama-swap unreachable at {self.base_url}: {e}") from e
