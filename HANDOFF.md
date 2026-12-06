# Handoff: smallagent, after M2 (2026-12-06)

You are picking up a build that follows [architecture/PLAN.md](architecture/PLAN.md). Read the
plan first; it is the spec, and its milestones' "done when" criteria are the definition of done.
**`server/` is the project root.** Everything below is relative to it unless it says otherwise.
[server/README.md](server/README.md) has the user-facing commands and setup.

## Status

| Milestone | State | Evidence |
|---|---|---|
| M0 hardware + runtime | done | `bench/results/hw.md`, `hw_notes.md` |
| M1 existing tools (llama-swap, Continue, FIM) | done, except the in-editor checks | `bench/results/m1.md` |
| M2 orchestrator skeleton | done, except the in-editor check | `bench/results/m2.md` |
| M3 context engine | **next** | — |

Not verified, because they need the user in VS Code: chat and autocomplete in Continue,
Continue against llama.vscode for autocomplete, and peak memory with VS Code open. The configs
are ready (`configs/continue.config.yaml`, `configs/llama-vscode.settings.json`). Ask the user
for these results rather than assuming them.

## The machine (development and target hardware)

- Windows 10, i7-4720HQ (4 cores / 8 threads, AVX2), 16 GB RAM (~7 GB usually free).
- GTX 950M: **DDR3, 4 GB, compute 5.0**, driver 582.78; CUDA 12.9 toolkit installed (its
  `bin/` is on PATH and provides the CUDA runtime DLLs).
- Python 3.13 in `server/.venv`, set up with `pip install -e .[dev]`. Dependencies: httpx,
  pyyaml, starlette, uvicorn, pytest.
- Installed (git-ignored): `runtime/llama.cpp/{cpu,cuda12,vulkan}` (llama.cpp **b12930**),
  `runtime/llama-swap/` (**v278**), and 7 models in `models/` (~12 GB, sha256-verified).
- The active profile is **`gpu-4g`** (FIM 0.5B and agent 4B UD-Q4_K_XL, both on CUDA).

## Working with the user

- They ask to be **asked before any download over 500 MB** (also in PLAN.md).
- They asked **not to run slow tests**. That means no long benchmarks (`bench_hw.py --matrix
  full` took about an hour) and no `pytest --run-slow` unless they ask. Short live smoke checks (a
  few requests, about a minute) have been fine. Always `agentctl down` afterwards.
- They committed the work themselves (`initial skeleton`, on branch `master`). Don't commit
  unless asked.
- Results notes go in `bench/results/mN.md`. Each one records deviations from the plan with the
  measurement behind them. Keep doing that.

## Commands

```sh
cd server
scripts/agentctl up --profile gpu-4g --detach   # llama-swap :8080 (FIM preloaded) + orchestrator :8700
scripts/agentctl status                         # models, RAM (working sets), VRAM, orchestrator RSS
scripts/agentctl down
.venv/Scripts/python -m pytest -q               # 57 fast tests, ~2 s; no models needed
.venv/Scripts/python bench/fim_latency.py       # FIM latency through the running stack
```

Other `agentctl` commands: `detect`, `fetch-runtime`, `fetch-models`, `fetch-swap`, `render`,
`bench-hw`, `serve`. Logs are in `runtime/logs/`: `llama-swap.log`, `orchestrator.log` and
`orchestrator.out.log`.

## Code map

- `profiles/*.yaml`: hardware profiles (`cpu-4g`, `cpu-8g`, `gpu-4g`). Model repo, file, size,
  sha256, backend, ngl, ctx. Model details live **only** here.
- `configs/llama-swap.template.yaml` + `scripts/render_swap_config.py` → `runtime/llama-swap.yaml`.
  Model IDs are fixed for every profile: `fim`, `agent`, `agent-fallback`, `router`.
- `scripts/`: `agentctl.py` (dispatcher), `stack.py` (up/down/status), `detect_hw.py`,
  `fetch_llamacpp.py`, `fetch_llamaswap.py`, `fetch_models.py`, `bench_hw.py`, `common.py`.
- `orchestrator/`
  - `server.py`: Starlette app; `/v1/models`, `/v1/chat/completions` (SSE and JSON), `/health`.
  - `pipeline.py`: `run()` yields events (`Progress`, `Text`, `Done`). M2 has triage + `quick()`.
    **M3 plugs in here**: `quick()` has the comment "M3 will add auto-gathered context here".
  - `triage.py`: regex rules → otherwise one `json_schema` call to an already-loaded model.
  - `llm.py`: `LlamaSwap` client; `chat()` / `stream_chat()` with `thinking=`, `json_schema=`,
    `grammar=` and `sampling=`.
  - `messages.py`: progress marker (`> ⏵ `), history cleaning, token estimate, budget fitting.
  - `config.py`: `Settings` (SMALLAGENT_* env vars, ctx from the active profile).
  - `prompts/` (`quick.md`, `triage.md`), `grammars/route.json`.
- `tests/`: `test_m0.py`, `test_m1.py`, `test_m2.py`. `conftest.py` adds the `slow` marker
  (skipped unless `--run-slow`). M2 tests use a fake llama-swap through `httpx.MockTransport`;
  reuse that pattern.

## Decisions that differ from PLAN.md (with evidence)

1. **gpu-4g FIM is 0.5B Q8_0 on CUDA**, not 1.5B on the CPU. The 1.5B on the CPU took 5–19 s per
   completion, against ~0.6 s for the 0.5B on CUDA. Both models fit: 3780/4096 MiB VRAM. (m1.md)
2. **Qwen3.5 thinks by default.** Agent models get `LLAMA_ARG_CHAT_TEMPLATE_KWARGS=
   {"enable_thinking":false}` from llama-swap's `env`. Requests turn thinking on per call with
   `chat_template_kwargs` (`llm.py` always sends it explicitly).
3. **`-lm none` for fully GPU-offloaded models.** With mmap the 4B kept a 3.3 GB working set; now
   it's 1.0 GB. CPU models keep mmap. (`--no-mmap` no longer exists in b12930.)
4. **`-cram` is set per role** (the default is an 8 GB host prompt cache) and **`-ctxcp 4`**
   (Qwen3.5 reuses prompts through recurrent-state checkpoints).
5. On this GPU, the quant barely changes speed (no `dp4a`, DDR3), so VRAM decides. Keep
   UD-Q4_K_XL (Q4_K_M if headroom is needed). Avoid IQ quants: their prompt processing is slower.
   Q5_K_M doesn't fit next to FIM. The `gpu-4g-q5` profile was dropped.
6. **CUDA is barely faster than the CPU here.** Prompt processing is about 1.7× faster (45 vs
   27 t/s) and generation is slower (3.6 vs 6.2 t/s, from llama-bench). **Prompt tokens are the
   bottleneck: a 2.7K-token prompt waits ~55 s.** Keep every context small (PLAN §10 risk,
   confirmed).
7. **Continue edit/apply go to the agent directly**, not through the orchestrator, because
   progress lines would land in files. PLAN §6 says `[chat, edit]`; revisit in M4.
8. llama-swap groups go under `routing.router.settings.groups` (top-level `groups` is legacy).

## Gotchas (each one cost time)

- **The Bash tool runs backtick spans even inside quoted heredocs (`<<'EOF'`)** in this
  environment. Twice, a heredoc with markdown in it ran `bench/results/*.md` as shell commands.
  Edit files with the Edit/Write tools; never pipe markdown through heredocs.
- The Windows console is cp1252: set `PYTHONIOENCODING=utf-8` when printing orchestrator output
  (`⏵`).
- A venv's `python.exe` is a launcher with the real interpreter as a child. Memory checks must
  include children (`stack.pid_memory_mb` does).
- On Windows, a CUDA process's private bytes include WDDM's backing for VRAM. Use the working
  set as RAM in use.
- Paths contain a space (`C:\Users\Bogdan Rogoz\...`): quote them in llama-swap `cmd` lines (the
  renderer does).
- llama.cpp release tags are all marked prerelease, so `/releases/latest` is useless
  (`fetch_llamacpp.py` handles this).
- `render_swap_config.fill()` substitutes `{name}` but leaves llama-swap's `${PORT}` alone. Don't
  switch to `str.format`.
- pytest uses `--basetemp=.pytest_tmp` (the sandbox blocks the default temp dir). Starlette's
  TestClient prints a deprecation warning about httpx; it is harmless.
- Before writing new llama.cpp or llama-swap flags, check them against `--help`. Several changed
  between the plan and b12930.

## Next: M3, the context engine (PLAN §5.2 step 1, §7)

Build `orchestrator/context/`:
- `index_fts.py`: SQLite FTS5 index of code chunks, incremental on file mtime, respecting the
  `ignore:` list in `.smallagent.yaml`.
- `symbols_treesitter.py`: definitions, references and imports. Check the current name of the
  tree-sitter language pack on PyPI before adding it, and keep the orchestrator's memory under
  150 MB (it is 44 MB now).
- `skeleton.py`: signatures and docstrings only. Unit tests for its output are part of M3's
  done-when.
- `ranker.py`: candidates scored with per-item token estimates, under a budget
  (`code_context_tokens: 3000` in profiles).

Then call it from `pipeline.quick()`, using the request's identifiers and paths, plus the
active file and selection that Continue sends in the messages. M3 is done when, on a 50K-line
repo, indexing takes < 60 s on the CPU, a query takes < 200 ms, and skeleton unit tests exist.
**Ask the user which repo to use for the 50K-line test.**

Questions still open from PLAN §10, for the user:
- Which tree-sitter languages come first? (Python is certain; the user's other code includes C
  and Terraform under `tests/`.)
- Should Continue's own agent mode be a baseline?
- In practice, Windows is the first OS.
