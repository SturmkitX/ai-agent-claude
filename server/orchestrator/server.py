"""OpenAI-compatible API for Continue: GET /v1/models, POST /v1/chat/completions (streaming).

    python -m orchestrator.server                 # 127.0.0.1:8700
    python -m orchestrator.server --port 8701

Progress (route, timings) is streamed as chat text, because that is what Continue displays.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from orchestrator import pipeline
from orchestrator.config import ROOT, Settings
from orchestrator.context.engine import ContextEngine
from orchestrator.llm import LlamaSwap

log = logging.getLogger("smallagent")


def create_app(settings: Settings | None = None, llm: LlamaSwap | None = None,
               engine: ContextEngine | None = None) -> Starlette:
    settings = settings or Settings.load()

    @asynccontextmanager
    async def lifespan(app):
        app.state.settings = settings
        app.state.llm = llm or LlamaSwap(settings.swap_url, settings.timeout_s)
        app.state.engine = engine or ContextEngine(settings.index_dir, settings.workspace)
        task = None
        if settings.workspace is not None:
            # Index the workspace in the background, so the first request doesn't wait for it.
            ws = app.state.engine.workspace(settings.workspace)
            task = asyncio.create_task(asyncio.to_thread(ws.refresh, True))
        yield
        if task is not None and not task.done():
            await asyncio.gather(task, return_exceptions=True)
        await app.state.llm.aclose()
        app.state.engine.close()

    return Starlette(lifespan=lifespan, routes=[
        Route("/health", health),
        Route("/v1/models", models),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
    ])


async def health(request: Request) -> JSONResponse:
    running = await request.app.state.llm.running()
    settings = request.app.state.settings
    return JSONResponse({"status": "ok", "llama_swap": bool(running) or None,
                         "loaded": running, "profile": settings.profile,
                         "workspace": str(settings.workspace) if settings.workspace else None})


MODEL_INFO = {
    "smart": "triage, then plan -> subtasks -> checks -> diffs (written only in apply mode; /undo reverts)",
    "quick": "one direct call to the agent model, with context from the project",
    "plan": "returns a plan to review without running it; send the same request to smart to run it",
}


async def models(request: Request) -> JSONResponse:
    now = int(time.time())
    return JSONResponse({"object": "list", "data": [
        {"id": mid, "object": "model", "created": now, "owned_by": "smallagent", "description": desc}
        for mid, desc in MODEL_INFO.items()]})


async def chat_completions(request: Request):
    try:
        body = await request.json()
    except ValueError:
        return JSONResponse({"error": {"message": "invalid JSON body"}}, status_code=400)
    if not isinstance(body.get("messages"), list):
        return JSONResponse({"error": {"message": "'messages' must be a list"}}, status_code=400)

    settings: Settings = request.app.state.settings
    events = pipeline.run(body, request.app.state.llm, settings, request.app.state.engine)
    model = pipeline.resolve_mode(body.get("model"))
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    if body.get("stream"):
        return StreamingResponse(sse(events, cid, model, settings.progress),
                                 media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    return JSONResponse(await collect(events, cid, model, settings.progress))


def chunk(cid: str, model: str, delta: dict, finish: str | None = None) -> str:
    data = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
            "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def render(events: AsyncIterator[pipeline.Event],
                 show_progress: bool) -> AsyncIterator[tuple[str, str | None]]:
    """(text to send, finish reason or None). A progress line after answer text starts on a
    new paragraph, so it never sticks to the end of a code block."""
    tail = "\n\n"            # what the text sent so far ends with
    async for ev in events:
        if isinstance(ev, pipeline.Progress):
            if not show_progress:
                continue
            sep = "" if tail.endswith("\n\n") else ("\n" if tail.endswith("\n") else "\n\n")
            text = sep + pipeline.render_progress(ev)
        elif isinstance(ev, pipeline.Text):
            text = ev.text
        elif isinstance(ev, pipeline.Done):
            yield "", ev.finish_reason or "stop"
            continue
        else:
            continue
        if text:
            tail = (tail + text)[-2:]
            yield text, None


async def sse(events: AsyncIterator[pipeline.Event], cid: str, model: str,
              show_progress: bool) -> AsyncIterator[str]:
    yield chunk(cid, model, {"role": "assistant", "content": ""})
    finish = "stop"
    async for text, done in render(events, show_progress):
        if done:
            finish = done
        elif text:
            yield chunk(cid, model, {"content": text})
    yield chunk(cid, model, {}, finish)
    yield "data: [DONE]\n\n"


async def collect(events: AsyncIterator[pipeline.Event], cid: str, model: str,
                  show_progress: bool) -> dict:
    parts, finish = [], "stop"
    async for text, done in render(events, show_progress):
        if done:
            finish = done
        else:
            parts.append(text)
    return {"id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": "".join(parts)}}]}


def setup_logging() -> None:
    logs = ROOT / "runtime" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(logs / "orchestrator.log", encoding="utf-8"),
                  logging.StreamHandler()])
    logging.getLogger("httpx").setLevel(logging.WARNING)   # one line per upstream call is noise


def main(argv: list[str] | None = None) -> int:
    import uvicorn
    settings = Settings.load()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=settings.host)
    ap.add_argument("--port", type=int, default=settings.port)
    args = ap.parse_args(argv)
    setup_logging()
    log.info("orchestrator on http://%s:%d -> %s (profile %s, ctx %d, workspace %s)",
             args.host, args.port, settings.swap_url, settings.profile, settings.ctx_tokens,
             settings.workspace)
    uvicorn.run(create_app(settings), host=args.host, port=args.port,
                log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
