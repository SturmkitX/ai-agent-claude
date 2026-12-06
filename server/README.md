# smallagent server

A local coding agent for VS Code built on small models. The full design is in
[../architecture/PLAN.md](../architecture/PLAN.md). This folder is the project root.

Status: **M2 (orchestrator skeleton)**. Results: [bench/results/hw.md](bench/results/hw.md) (M0),
[bench/results/m1.md](bench/results/m1.md) (M1), [bench/results/m2.md](bench/results/m2.md) (M2).
For a new working session, start with [../HANDOFF.md](../HANDOFF.md).

## Setup

```sh
python -m venv .venv
.venv/Scripts/python -m pip install -e .[dev]     # Linux/macOS: .venv/bin/python
```

`scripts/agentctl` (or `scripts\agentctl.cmd` on Windows) runs every command below with the
project's `.venv`. You can also call `python scripts/<name>.py` directly.

## M0 workflow

```sh
agentctl detect                                   # hardware summary + suggested profile
agentctl fetch-runtime --backend cpu --backend cuda12 --backend vulkan
agentctl fetch-models --profile gpu-4g            # asks before downloading, verifies sha256
agentctl bench-hw                                 # llama-bench -> bench/results/hw.md
```

- **detect** reads `nvidia-smi`, RAM and CPU. No NVIDIA GPU, or less than 3.5 GB VRAM → CPU
  profile; the RAM tier (4g/8g) comes from *available* RAM. It warns about CUDA 13 on
  Maxwell/Pascal/Volta and about Linux 590+ drivers on those GPUs.
- **fetch-runtime** downloads prebuilt llama.cpp releases into `runtime/llama.cpp/<backend>/`
  and checks the sha256 that GitHub publishes. CUDA is always a 12.x build (CUDA 13 dropped
  compute capability < 7.5). On Windows, the ~400 MB CUDA runtime bundle is skipped when an
  installed CUDA 12 toolkit already provides the DLLs (`--cudart yes|no` to override).
  `--build` builds from source instead (needs git, cmake and a compiler; CUDA builds target the
  local GPU's compute capability).
- **fetch-models** reads filenames, sizes and hashes only from `profiles/*.yaml`. Use
  `--dry-run` to see what's missing, `--include-optional` for the 2B fallback and 0.8B router,
  and `--verify` to re-hash files on disk. Partial downloads resume.
- **bench-hw** runs `llama-bench` (pp512 / tg128, `-b 512 -ub 256`, q8_0 KV cache) for each
  installed backend and downloaded profile model. GPU backends run with `-fa on` and `-fa off`.
  Results accumulate in `bench/results/hw.json`; `hw.md` is regenerated from it, and
  `bench/results/hw_notes.md` (hand-written observations) is appended to it.

## M1: run the models behind llama-swap

```sh
agentctl fetch-swap                               # llama-swap binary, checksum-verified
agentctl up --profile gpu-4g --detach             # renders runtime/llama-swap.yaml, starts it, waits for FIM
agentctl status                                   # loaded models, RAM (working set), VRAM
agentctl down
python bench/fim_latency.py                       # FIM latency through the stack
```

One endpoint, `http://127.0.0.1:8080`, with the same model IDs in every profile:

| ID | What | Loaded |
|---|---|---|
| `fim` | Qwen2.5-Coder base, for autocomplete | always (persistent group, preloaded) |
| `agent` | Qwen3.5-4B, for chat (thinking off unless a request asks) | on first use |
| `agent-fallback`, `router` | optional 2B / 0.8B models | on first use; they swap with `agent` |

- OpenAI API: `http://127.0.0.1:8080/v1` (`model: agent`).
- FIM, straight to the FIM server: `http://127.0.0.1:8080/upstream/fim/` (`/infill`, `/completion`).
- The config comes from [configs/llama-swap.template.yaml](configs/llama-swap.template.yaml) plus a
  profile. `agentctl render --profile X` writes it without starting anything. Change the template
  or the profile, never the generated file.

### VS Code: Continue (chat + autocomplete)

1. Install the **Continue** extension.
2. Copy [configs/continue.config.yaml](configs/continue.config.yaml) to
   `%USERPROFILE%\.continue\config.yaml` (Windows) or `~/.continue/config.yaml`. Back up the
   existing file first if you have one.
3. Start the stack: `scripts\agentctl.cmd up --profile gpu-4g --detach`.
4. In the Continue sidebar, pick **Qwen3.5 4B (local)** to chat. The first message loads the
   agent (~10–20 s).
5. Autocomplete: make sure tab autocomplete is enabled (Continue status-bar item), and that
   VS Code's `editor.inlineSuggest.enabled` is `true`. In Continue's settings, set *Multiline
   autocompletions* to `auto`, and turn off codebase indexing if your version has the switch.
6. If nothing appears, check that requests reach `127.0.0.1:8080/upstream/fim/completion`, in
   Continue's console or in `runtime/logs/llama-swap.log`.

### VS Code: llama.vscode (alternative autocomplete)

1. Install **llama.vscode** (ggml-org). Don't select an "env" or a model with a start command in
   its menu, because that makes it launch its own servers.
2. Merge [configs/llama-vscode.settings.json](configs/llama-vscode.settings.json) into your
   VS Code `settings.json`. It points `llama-vscode.endpoint` at
   `http://127.0.0.1:8080/upstream/fim`. The extension calls `/infill` and sends extra context
   chunks that llama-server caches.
3. Turn off Continue's autocomplete while you compare, so the two don't compete for the FIM
   server.
4. Compare: llama.vscode shows its timing in the status bar. For Continue, watch latency in the
   llama-swap log or its UI at `http://127.0.0.1:8080/ui`. Keep whichever is faster with
   acceptable suggestions. The PLAN target is < 500 ms median on `gpu-4g` and < 1 s on CPU
   profiles.

## M2: the orchestrator

`agentctl up` now also starts the orchestrator on `http://127.0.0.1:8700`. Use `--no-orchestrator`
to skip it, or `agentctl serve` to run only the orchestrator in the foreground. It is an
OpenAI-compatible endpoint with three virtual models:

| Model | What it does now (M2) |
|---|---|
| `smart` | Triage: rules first, then, if unsure, one schema-constrained call to an already-loaded model. A `quick` route answers directly. A `smart` route says the planner arrives in M4, then answers directly. |
| `quick` | One call to the agent: our short system prompt plus the conversation, fitted to the context window. Thinking is off. |
| `plan` | Placeholder until M4; answers directly. |

- Progress is streamed as chat text, as lines starting with `> ⏵ `: the route at the start, and
  token counts and speeds at the end. Those lines are stripped from history before any model
  sees them. Set `SMALLAGENT_PROGRESS=0` to hide them.
- To force a route, start the message with `!quick` or `!smart`.
- Client system prompts, tool definitions and tool messages are dropped: the orchestrator uses its
  own prompts (`orchestrator/prompts/`, under 300 tokens).
- Settings come from `SMALLAGENT_*` environment variables (see `orchestrator/config.py`). The
  context size is read from the active profile.
- Logs: `runtime/logs/orchestrator.log`.
- Continue: [configs/continue.config.yaml](configs/continue.config.yaml) now lists
  `smallagent smart / quick / plan` for chat. Edit/apply stay on the direct agent model, because
  Continue writes those responses into files and progress lines must not end up in your code.

## Layout

```
profiles/      hardware profiles: models (repo, file, size, sha256), backends, threads
configs/       llama-swap template, Continue config, llama.vscode settings
scripts/       agentctl, detect_hw, fetch_llamacpp, fetch_llamaswap, fetch_models, bench_hw,
               render_swap_config, stack, common
orchestrator/  server (API + streaming), pipeline, triage, llm (llama-swap client), messages,
               config; prompts/ and grammars/
bench/results/ benchmark output
runtime/       downloaded llama.cpp builds (git-ignored)
models/        downloaded GGUF files (git-ignored)
tests/         pytest unit tests
```

## Tests

```sh
.venv/Scripts/python -m pytest              # fast unit tests
.venv/Scripts/python -m pytest --run-slow   # also the live-stack tests (needs `agentctl up` first)
```
