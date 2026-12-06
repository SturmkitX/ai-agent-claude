"""M2 tests: orchestrator API, triage rules, message handling. A fake llama-swap stands in for
the models, so these are fast. Live checks are marked slow."""

import json

import httpx
import pytest
from starlette.testclient import TestClient

from orchestrator import messages as M
from orchestrator import pipeline
from orchestrator.config import Settings
from orchestrator.llm import LlamaSwap
from orchestrator.server import create_app
from orchestrator.triage import rule_route


# ------------------------------------------------------------------ fake llama-swap

class FakeSwap:
    def __init__(self, loaded=("fim", "agent"), route="smart", answer=("Hel", "lo", "!"), fail=False):
        self.loaded, self.route, self.answer, self.fail = loaded, route, answer, fail
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/running":
            return httpx.Response(200, json={"running": [{"model": m, "state": "ready"} for m in self.loaded]})
        if self.fail:
            return httpx.Response(503, text="model failed to load")
        body = json.loads(request.content)
        self.requests.append(body)
        if "response_format" in body:   # triage call
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"route": self.route})},
                                                          "finish_reason": "stop"}]})
        if body.get("stream"):
            chunks = [{"choices": [{"delta": {"content": t}, "finish_reason": None}]} for t in self.answer]
            chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}],
                           "timings": {"prompt_n": 120, "prompt_per_second": 48.0,
                                       "predicted_n": 3, "predicted_per_second": 6.5}})
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "".join(self.answer)},
                                                      "finish_reason": "stop"}]})


def make_client(fake: FakeSwap, **settings) -> TestClient:
    s = Settings(**settings)
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    return TestClient(create_app(s, llm))


def read_stream(client: TestClient, body: dict) -> tuple[str, list[dict]]:
    chunks = []
    with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks.append(json.loads(line[6:]))
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    return text, chunks


# ------------------------------------------------------------------ API

def test_models_lists_three_virtual_models():
    with make_client(FakeSwap()) as c:
        ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
    assert ids == ["smart", "quick", "plan"]


def test_quick_stream_has_progress_answer_and_timings():
    fake = FakeSwap()
    with make_client(fake) as c:
        text, chunks = read_stream(c, {"model": "quick", "messages": [
            {"role": "user", "content": "What does fit_budget do?"}]})
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert text.startswith(M.PROGRESS_MARK + "quick")
    assert "Hello!" in text
    assert "prompt 120 tok @ 48 t/s" in text
    assert "Hello!\n\n" + M.PROGRESS_MARK + "done" in text   # never glued to the answer
    # quick: one agent call, thinking off, our system prompt first
    (req,) = fake.requests
    assert req["model"] == "agent" and req["chat_template_kwargs"] == {"enable_thinking": False}
    assert req["messages"][0]["role"] == "system"


def test_non_stream_response():
    with make_client(FakeSwap(), progress=False) as c:
        r = c.post("/v1/chat/completions", json={"model": "quick",
                                                 "messages": [{"role": "user", "content": "hi?"}]})
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["content"] == "Hello!"   # no progress when disabled


def test_smart_uses_rules_without_model_call():
    fake = FakeSwap()
    with make_client(fake) as c:
        text, _ = read_stream(c, {"model": "smart", "messages": [
            {"role": "user", "content": "Explain how the ranker works"}]})
    assert "quick (rules: asks for an explanation)" in text
    assert all("response_format" not in r for r in fake.requests)


def test_smart_ambiguous_asks_loaded_model():
    fake = FakeSwap(route="smart")
    with make_client(fake) as c:
        text, _ = read_stream(c, {"model": "smart", "messages": [
            {"role": "user", "content": "How do I fix the failing login test?"}]})
    triage_calls = [r for r in fake.requests if "response_format" in r]
    assert len(triage_calls) == 1 and triage_calls[0]["model"] == "agent"
    assert triage_calls[0]["max_tokens"] <= 16
    assert "smart (model: classified by agent)" in text and "no workspace is known" in text


def test_triage_prefers_loaded_router():
    fake = FakeSwap(loaded=("fim", "router"))
    with make_client(fake) as c:
        read_stream(c, {"model": "smart", "messages": [{"role": "user", "content": "the login flow"}]})
    assert [r for r in fake.requests if "response_format" in r][0]["model"] == "router"


def test_upstream_failure_is_reported_in_chat():
    with make_client(FakeSwap(fail=True)) as c:
        text, chunks = read_stream(c, {"model": "quick", "messages": [{"role": "user", "content": "hi"}]})
    assert "the model call failed" in text and "HTTP 503" in text
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_progress_from_history_never_reaches_model():
    fake = FakeSwap()
    history = [
        {"role": "user", "content": "What is x?"},
        {"role": "assistant", "content": M.progress_line("quick (rules: a question)") + "x is 1."
                                         + "\n\n" + M.progress_line("done · prompt 9 tok")},
        {"role": "user", "content": "And y?"},
    ]
    with make_client(fake) as c:
        read_stream(c, {"model": "quick", "messages": history})
    sent = fake.requests[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[2]["content"] == "x is 1."


def test_client_sampling_and_max_tokens_pass_through_capped():
    fake = FakeSwap()
    with make_client(fake, max_answer_tokens=512) as c:
        read_stream(c, {"model": "quick", "temperature": 0.2, "top_p": 0.9, "max_tokens": 4000,
                        "tools": [{"type": "function"}],
                        "messages": [{"role": "user", "content": "hi"}]})
    req = fake.requests[0]
    assert req["temperature"] == 0.2 and req["top_p"] == 0.9
    assert req["max_tokens"] == 512
    assert "tools" not in req


def test_bad_requests():
    with make_client(FakeSwap()) as c:
        assert c.post("/v1/chat/completions", content=b"{nope").status_code == 400
        assert c.post("/v1/chat/completions", json={"model": "quick"}).status_code == 400


def test_resolve_mode():
    assert pipeline.resolve_mode("quick") == "quick"
    assert pipeline.resolve_mode("smallagent-plan") == "plan"
    assert pipeline.resolve_mode("gpt-4o") == "smart"
    assert pipeline.resolve_mode(None) == "smart"


# ------------------------------------------------------------------ triage rules

@pytest.mark.parametrize("text,route", [
    ("What does the planner do?", "quick"),
    ("explain this function", "quick"),
    ("why is the test slow", "quick"),
    ("Add a --verbose flag to agentctl", "smart"),
    ("Refactor render() to use a dataclass", "smart"),
    ("rename Settings to Config in config.py and server.py", "smart"),
    ("!smart what is this", "smart"),
    ("/quick add a flag", "quick"),
])
def test_rule_route(text, route):
    d = rule_route(text)
    assert d is not None and d.route == route


@pytest.mark.parametrize("text", [
    "How do I fix the failing login test?",     # question + edit verb
    "the login flow",                           # neither
])
def test_rule_route_ambiguous(text):
    assert rule_route(text) is None


def test_rules_ignore_pasted_code():
    text = "What does this do?\n```python\ndef add(a, b):\n    # fix: rename and refactor\n```"
    assert rule_route(text).route == "quick"


# ------------------------------------------------------------------ messages

def test_text_of_parts():
    assert M.text_of([{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}]) == "a\nb"
    assert M.text_of(None) == ""


def test_clean_history_drops_system_and_tools():
    out = M.clean_history([
        {"role": "system", "content": "long client prompt"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [{}]},
        {"role": "tool", "content": "result"},
        {"role": "assistant", "content": "a"},
    ])
    assert out == [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]


def test_fit_budget_keeps_newest_and_starts_with_user():
    hist = [{"role": "user", "content": "u" * 3000}, {"role": "assistant", "content": "a" * 3000},
            {"role": "user", "content": "u2" * 10}, {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "last"}]
    out = M.fit_budget(hist, budget_tokens=200)
    assert out[-1]["content"] == "last" and out[0]["role"] == "user"
    assert all(m["content"] != "u" * 3000 for m in out)


def test_fit_budget_trims_middle_of_huge_last_message():
    text = "HEAD" + "x" * 50_000 + "INSTRUCTION AT THE END"
    (m,) = M.fit_budget([{"role": "user", "content": text}], budget_tokens=500)
    assert m["content"].endswith("INSTRUCTION AT THE END") and m["content"].startswith("HEAD")
    assert M.estimate_tokens(m["content"]) <= 520


# ------------------------------------------------------------------ slow: live stack

@pytest.mark.slow
def test_live_orchestrator_quick_stream():
    with httpx.stream("POST", "http://127.0.0.1:8700/v1/chat/completions", timeout=600, json={
            "model": "quick", "stream": True, "max_tokens": 40,
            "messages": [{"role": "user", "content": "Reply with the word ok."}]}) as r:
        text = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                       for l in r.iter_lines() if l.startswith("data: {"))
    assert M.PROGRESS_MARK in text and "ok" in M.strip_progress(text).lower()
