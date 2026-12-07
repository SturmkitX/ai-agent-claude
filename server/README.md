# smallagent server

A local coding agent for VS Code built on small models. The full design is in
[../architecture/PLAN.md](../architecture/PLAN.md). This folder is the project root.

Status: **M4 (planner, workers, edits in propose mode)**. Results:
[bench/results/hw.md](bench/results/hw.md) (M0), [bench/results/m1.md](bench/results/m1.md) (M1),
[bench/results/m2.md](bench/results/m2.md) (M2), [bench/results/m3.md](bench/results/m3.md) (M3),
[bench/results/m4.md](bench/results/m4.md) (M4).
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

| Model | What it does |
|---|---|
| `smart` | Triage: rules first, then, if unsure, one schema-constrained call to an already-loaded model. A `quick` route answers directly; a `smart` route plans and proposes diffs (M4, below). |
| `quick` | One call to the agent: our short system prompt, context gathered from the project (M3), and the conversation, fitted to the context window. Thinking is off. |
| `plan` | Returns the plan for review without running it. Sending the same request to `smart` within an hour reuses that plan. |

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

## M3: the context engine

```sh
agentctl up --profile gpu-4g --detach --workspace C:/code/myproject   # the project to index
python bench/context_bench.py                                          # index + query timings
```

- The orchestrator indexes the workspace into `runtime/index/<name>-<hash>.sqlite` when it
  starts, then refreshes incrementally (only changed files, at most every 5 s). Without
  `--workspace` it uses the nearest `.smallagent.yaml` or `.git` above an absolute path that
  Continue sends in a code block.
- Skipped: the project's `ignore:` list in `.smallagent.yaml`, the usual folders (`.git`,
  `node_modules`, `.venv`, `dist`, `build`, caches...), binaries, and files over 512 KB.
- `quick` answers get up to 1,500 tokens of context (`SMALLAGENT_QUICK_CONTEXT_TOKENS`): the
  definitions of symbols you name, the files you name (or their skeletons, signatures only),
  where named symbols are used, and full-text search hits. A progress line shows what was added.
- Python has tree-sitter symbols and skeletons; other languages get full-text search only.

## M4: planning, subtasks and proposed diffs

A `smart` request that triage routes to the planner:

1. **Plan** (reasoning on, `thinking_budget_tokens` 384, output constrained by
   `orchestrator/grammars/plan.json`): at most 6 subtasks, each touching at most 2 files.
   The orchestrator checks the plan (paths exist unless `create`, no dependency cycles) and
   sends it back once with the problems; a second failure is reported in the chat.
2. **Subtasks** in dependency order, reasoning off. Each sees only its goal, its target code
   (whole file if small, else the regions around its symbols), some related code from the
   ranker, a short diff summary of earlier subtasks, and the user's request as a reference
   (so exact names and formats survive the planner's paraphrase). Edits are SEARCH/REPLACE blocks
   constrained by `grammars/edits.gbnf` to the subtask's own files.
3. **Apply** to an in-memory overlay: exact match, then whitespace-tolerant, then fuzzy (at least
   90% similar, at one place only; for 1-2 line searches the identifiers must match). A failing
   edit is retried once with the error and the actual lines. Generation stops early when the
   model starts restating changes it already made. New imports of names a project module
   doesn't define are removed if unused (and reported), else sent back to the model.
4. **Report**: one fenced `diff` per changed file and a short summary. In propose mode
   nothing is written to disk (for checks, apply and undo, see M5 below).

```sh
python bench/run.py --baseline     # sanity: every check fails on the untouched fixture
python bench/run.py                # the M4 tasks against the live stack (~10 min each on gpu-4g)
python bench/run.py --task rename-symbol
```

Tasks are in `bench/tasks/m4.yaml`, on the fixture project `bench/tasks/repos/invoicer`, with
checks in `bench/tasks/checks/`. Results: `bench/results/m4_bench.json`; per-call model output in
`runtime/logs/bench.log`.

Planner and worker settings (`SMALLAGENT_*`): `PLAN_THINKING` (1/0), `PLAN_THINKING_BUDGET`,
`PLAN_CONTEXT_TOKENS`, `PLAN_MAX_TOKENS`, `CODE_CONTEXT_TOKENS` (default from the profile),
`EDIT_MAX_TOKENS`.

## M5: checks, escalation, apply and undo

After the subtasks, a `smart` run checks its own change:

1. **Syntax gate** (after every subtask, in process): changed Python files must parse. A change
   that doesn't is an apply error, retried like a SEARCH miss.
2. **Checks** (once, on the whole change): the project's `lint`, `typecheck` and `test`
   commands from `.smallagent.yaml` (`format` is skipped: it rewrites files), the planner's
   per-subtask `check` when it is a plain command using a program the project's commands
   already use, and the `checks:` of active skills. They run in a scratch copy of the project
   (without `.git`, `.venv` and other ignored folders), each with its `timeouts_s` (default 120 s).
   `{files}` expands to the changed files and `{tests}` to the affected tests (changed test
   files, and test files that import a changed module). Commands run without a shell (no pipes
   or `;`), and `python` means the project's `.venv`/`venv` interpreter if there is one.
   A command that already fails on the untouched project is dropped, with a note.
3. **Escalation** on a failed check: the failure (first ~40 relevant lines) goes back to the
   subtask whose files the output names (the latest one otherwise): **L0** reasoning off, then
   **L1** reasoning on (`SMALLAGENT_FIX_THINKING_BUDGET`, 512). Each retry sees only that
   subtask's own context, rebuilt from the current files, never another subtask's transcript.
   When no retry is left, the report shows the failing command and its output (**L3**).
4. **Apply mode** (`mode: apply` in `.smallagent.yaml`, or `SMALLAGENT_MODE=apply`): when every
   subtask succeeded and the checks passed, the files are written, keeping each file's line
   endings (CRLF stays CRLF). A checkpoint with the original bytes is saved first in
   `.smallagent/checkpoints/` (git-ignored by its own `.gitignore`). If a file changed on disk
   during the run, nothing is written. In propose mode (the default) nothing is ever written.

```sh
scripts/agentctl undo -w PATH            # revert the last apply (refuses if you edited the files since)
scripts/agentctl undo -w PATH --list     # checkpoints, newest first
scripts/agentctl undo -w PATH --id 2026  # a specific checkpoint (an id prefix is enough); --force to override
```

Sending `/undo` in the chat does the same for the workspace the orchestrator serves.
`SMALLAGENT_VERIFY=0` turns the checks off (the syntax gate stays).

## Skills

A skill is reusable instructions in a `SKILL.md` with YAML front matter. Project skills live in
`<project>/.smallagent/skills/<name>/SKILL.md` (commit them), user skills in
`~/.smallagent/skills/<name>/SKILL.md` (`SMALLAGENT_SKILLS_DIR` moves them). A project skill
overrides a user skill with the same name.

```markdown
---
name: pytest-style
description: How tests are written here
triggers: [test, pytest]               # words in the request (or "re:<regex>")
paths: ["tests/*.py"]                  # globs for the files in play
stages: [plan, edit]                   # quick, plan, edit (default: all three)
checks: ["python -m pytest -q {tests}"] # extra checks while the skill is active
---
- Use plain `assert`; one behaviour per test, named test_<function>_<case>.
```

Skills are picked by rules, never by a model call: named in the request (`/pytest-style add
tests for calc_tax`), by a trigger word, or by a path glob matching a file the request or
subtask touches. A planner skill is matched against the request, a subtask skill against the
subtask's goal and files. Chosen skills share `SMALLAGENT_SKILL_TOKENS` (600) per prompt.
A skill that doesn't fit is left out whole, and the log says so. Skill text goes into the user
message, before the instruction, so system prompts stay the same and cacheable. A progress
line and the report name the skills used. `scripts/agentctl skills -w PATH` lists what would
be used.

## M6: the sweep (pass rate per model, quant and setting)

`bench/sweep.py` runs the bench for every config in `bench/sweep/m6.yaml` (the 4B quant grid,
2B, plan reasoning off, `-fa off`), several times and several at once. Each job starts its own
llama-server, so no llama-swap or orchestrator is needed. Pass rates don't depend on the
hardware, so a rented GPU can measure them. `report --hw bench/results/hw.json` turns the
token counts into estimated wall times on this laptop.

```sh
scripts/agentctl bundle                                   # pack for a rented machine
python bench/sweep.py fetch  bench/sweep/m6.yaml           # models, sha256 from Hugging Face
python bench/sweep.py run    bench/sweep/m6.yaml --runs 3 --parallel 4
python bench/sweep.py report bench/sweep/m6.yaml --hw bench/results/hw.json
```

Step by step for vast.ai or similar: [bench/sweep/CLOUD.md](bench/sweep/CLOUD.md)
(`scripts/cloud/setup.sh`, then `scripts/cloud/run.sh`).

## Layout

```
profiles/      hardware profiles: models (repo, file, size, sha256), backends, threads
configs/       llama-swap template, Continue config, llama.vscode settings
scripts/       agentctl, detect_hw, fetch_llamacpp, fetch_llamaswap, fetch_models, bench_hw,
               render_swap_config, stack, project_cmds (undo, skills), common
orchestrator/  server (API + streaming), pipeline, triage, llm (llama-swap client), messages,
               config, project (.smallagent.yaml), planner, worker, edits, verify, checkpoint,
               skills; prompts/, grammars/
orchestrator/context/  index_fts, symbols_treesitter, skeleton, ranker, engine
bench/         run.py (task bench), context_bench.py, fim_latency.py; tasks/; results/
runtime/       downloaded llama.cpp builds (git-ignored)
models/        downloaded GGUF files (git-ignored)
tests/         pytest unit tests
```

## Tests

```sh
.venv/Scripts/python -m pytest              # fast unit tests
.venv/Scripts/python -m pytest --run-slow   # also the live-stack tests (needs `agentctl up` first)
```
