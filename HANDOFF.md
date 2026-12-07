# Handoff: smallagent, after M5 (2026-12-07)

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
| M3 context engine | done | `bench/results/m3.md`, `m3_context.json` |
| M4 planner + subtasks + edits | done: 5/6 bench tasks pass on their latest run (from different runs; see m4.md) | `bench/results/m4.md`, `m4_bench*.json` |
| M5 verify loop, escalation, apply mode | done: **6/6 bench tasks in one live run**, one L0 fix; L1 not yet exercised live | `bench/results/m5.md`, `m5_bench.json` |
| Skills (not in PLAN; asked for by the user) | done in unit tests | `bench/results/m5.md`, README "Skills" |
| M6 benchmarks and quant tuning | **next** | — |

Not verified, because they need the user in VS Code: chat and autocomplete in Continue,
Continue against llama.vscode for autocomplete, peak memory with VS Code open, and `smart` /
`plan` requests from Continue's chat (only exercised through `bench/run.py` and tests). The
configs are ready (`configs/continue.config.yaml`, `configs/llama-vscode.settings.json`). Ask
the user for these results rather than assuming them.

## The machine (development and target hardware)

- Windows 10, i7-4720HQ (4 cores / 8 threads, AVX2), 16 GB RAM (~7 GB usually free).
- GTX 950M: **DDR3, 4 GB, compute 5.0**, driver 582.78; CUDA 12.9 toolkit installed (its
  `bin/` is on PATH and provides the CUDA runtime DLLs).
- Python 3.13 in `server/.venv`, set up with `pip install -e .[dev]`. Dependencies: httpx,
  pyyaml, starlette, uvicorn, tree-sitter, tree-sitter-python, pytest.
- Installed (git-ignored): `runtime/llama.cpp/{cpu,cuda12,vulkan}` (llama.cpp **b12930**),
  `runtime/llama-swap/` (**v278**), 7 models in `models/` (~12 GB, sha256-verified), and the M3
  bench repo `runtime/bench-repos/rich` (Textualize/rich at `3a109cc`, MIT).
- The active profile is **`gpu-4g`** (FIM 0.5B and agent 4B UD-Q4_K_XL, both on CUDA).

## Working with the user

- They ask to be **asked before any download over 500 MB** (also in PLAN.md).
- They asked **not to run slow tests**. That means no long benchmarks and no `pytest --run-slow`
  unless they ask. Short live smoke checks (a few requests, about a minute) have been fine. The
  M4 bench (~1 h for six tasks) was run because they approved it. Always `agentctl down`
  afterwards.
- They commit the work themselves (branch `master`). Don't commit unless asked.
- Results notes go in `bench/results/mN.md`. Each one records deviations from the plan with the
  measurement behind them. Keep doing that.
- When they don't know which option to pick ("use something safe"), pick a conservative,
  well-known default and say which one in the results note.

## Commands

```sh
cd server
scripts/agentctl up --profile gpu-4g --detach --workspace PATH   # llama-swap :8080 + orchestrator :8700
scripts/agentctl status                         # models, RAM (working sets), VRAM, orchestrator RSS
scripts/agentctl down
.venv/Scripts/python -m pytest -q               # 150 fast tests, ~9 s; no models needed
.venv/Scripts/python bench/context_bench.py     # M3: index + query timings on rich
.venv/Scripts/python bench/run.py --baseline    # M4: every check must fail on the untouched fixture
.venv/Scripts/python bench/run.py --task NAME   # M4: one task against the live stack (~5–20 min)
```

`--workspace` (or `SMALLAGENT_WORKSPACE`) is the project the orchestrator indexes and plans
against. `agentctl undo -w PATH [--list|--id ID|--force]` reverts an apply; `agentctl skills -w
PATH` lists skills. Other `agentctl` commands: `detect`, `fetch-runtime`, `fetch-models`, `fetch-swap`,
`render`, `bench-hw`, `serve`. Logs are in `runtime/logs/`: `llama-swap.log`,
`orchestrator.log`, `orchestrator.out.log`, and `bench.log` (every model call the bench made,
with its raw output; read it first when a task fails).

## Code map

- `profiles/*.yaml`: hardware profiles (`cpu-4g`, `cpu-8g`, `gpu-4g`). Model details live
  **only** here.
- `configs/llama-swap.template.yaml` + `scripts/render_swap_config.py` → `runtime/llama-swap.yaml`.
  Model IDs are fixed for every profile: `fim`, `agent`, `agent-fallback`, `router`.
- `scripts/`: `agentctl.py` (dispatcher), `stack.py` (up/down/status, `--workspace`),
  `detect_hw.py`, `fetch_*.py`, `bench_hw.py`, `common.py`.
- `orchestrator/`
  - `server.py`: Starlette app; `/v1/models`, `/v1/chat/completions` (SSE and JSON), `/health`.
    The lifespan creates the `ContextEngine` and indexes the workspace in the background.
  - `pipeline.py`: `run()` yields events (`Progress`, `Text`, `Done`, `Result`). `/undo` →
    `undo_text`. Triage → `quick()` (context + one call) or `smart()` (plan → subtasks →
    `verify_and_fix` → `write_changes` in apply mode → diffs → template report). `plan` mode
    renders the plan and caches it (`PlanCache`, 1 h); `smart` reuses it.
  - `planner.py`: `make_plan` (reasoning on, JSON schema, 2 attempts), `validate`, `topo_order`.
  - `worker.py`: `run_subtask` (2 attempts), `apply_output` (apply + import and syntax gates),
    `fix_subtask` (one escalation step: L0 reasoning off, then L1 reasoning on without the
    grammar), `build_messages` (what a subtask sees), `target_view`, `generate_edits` (streamed,
    applies blocks as they arrive, stops early), `edit_token_cap`.
  - `verify.py`: `syntax_errors`, `build_checks` (project commands, safe plan checks, skill
    checks; `{files}`/`{tests}`), `affected_tests`, `Sandbox` (scratch copy), `Verifier`
    (runs checks, drops ones that fail on the untouched project), `trim_output`, `attribute`.
  - `checkpoint.py`: `apply_changes` (checkpoint, then write keeping line endings),
    `undo`, `list_checkpoints`. State lives in `<project>/.smallagent/checkpoints/`.
  - `skills.py`: `SKILL.md` parsing, `load_skills` (user then project), `select` (named /
    triggers / paths, per stage), `render` (token budget), `strip_invocations`.
  - `edits.py`: SEARCH/REPLACE parsing and applying (`apply_block`, `apply_blocks`), `Overlay`
    (in-memory changes over the disk), `check_imports`, `unified_diff`.
  - `context/`: `index_fts.py` (SQLite FTS5 + symbols/refs/imports tables), `symbols_treesitter.py`,
    `skeleton.py`, `ranker.py` (request parsing, candidates, budget fit), `engine.py`
    (`Workspace`, `ContextEngine`).
  - `project.py`: `.smallagent.yaml` (`ProjectConfig`, ignore patterns, root discovery).
  - `triage.py`, `llm.py` (`LlamaSwap`: `chat`, `stream_chat`, `extra=` for fields such as
    `thinking_budget_tokens`), `messages.py`, `config.py` (`Settings`; `SMALLAGENT_*` env vars).
  - `prompts/` (`quick.md`, `triage.md`, `plan.md`, `edit.md`), `grammars/` (`route.json`,
    `plan.json`, `edits.gbnf`).
- `bench/`: `run.py` (M4 tasks), `context_bench.py` (M3), `tasks/m4.yaml`,
  `tasks/repos/invoicer/` (fixture project), `tasks/checks/` (one check script per task).
- `tests/`: `test_m0.py` … `test_m5.py`. `conftest.py` adds the `slow` marker. Model-facing tests
  use a fake llama-swap through `httpx.MockTransport`; `test_m4.py`'s `FakeModel` answers plan and
  edit calls (streamed in 7-character pieces so markers split across chunks). Reuse it.

## Decisions that differ from PLAN.md (with evidence)

1. **gpu-4g FIM is 0.5B Q8_0 on CUDA**, not 1.5B on the CPU (5–19 s vs ~0.6 s). (m1.md)
2. **Qwen3.5 thinks by default.** Agent models get `enable_thinking:false` from llama-swap's
   `env`; requests turn it on per call with `chat_template_kwargs`, and cap it with
   `thinking_budget_tokens` (works in b12930; the JSON schema applies after thinking ends).
3. **`-lm none` for fully GPU-offloaded models**; `-cram` per role; `-ctxcp 4`. (m1.md)
4. On this GPU the quant barely changes speed; keep UD-Q4_K_XL. (m1.md)
5. **Prompt tokens are the bottleneck** (~45 t/s prompt, ~3.6 t/s generation): quick answers get
   1,500 tokens of context, subtasks 3,000. (m3.md)
6. **Continue edit/apply go to the agent directly**, because progress lines would land in files.
   Still true after M4; revisit with apply mode.
7. **Only Python has tree-sitter symbols**; no ripgrep (FTS5 + symbol tables suffice). (m3.md)
8. **Workers see the user's request verbatim** (marked "for reference only"), not just the
   planner's goal: the 4B planner renamed parameters and paraphrased signatures. (m4.md)
9. **The smart report is a template**, not a model call.
10. **Planning with reasoning costs 193–346 s per task**, 40–60 % of the wall time. Kept for
    now; M6 should measure reasoning off against the pass rate.
11. **Checks run once on the whole change**, not per subtask (intermediate states break on
    purpose); per subtask only the syntax and import gates run. (m5.md)
12. **Checkpoints are file backups** in `.smallagent/checkpoints/`, not git stash/refs. (m5.md)
13. **The L1 fix has no GBNF grammar** (deferring a grammar until after thinking is unverified
    on b12930). Check `bench.log` for L1 calls in the first live bench. (m5.md)
14. **Apply writes only complete, checked results**; plan `check`s run only if their program
    is one the project's commands already use. (m5.md)

## Gotchas (each one cost time)

- **The Bash tool runs backtick spans even inside quoted heredocs (`<<'EOF'`)**, and `\\n`
  inside a heredoc became a real newline in a Python f-string once. It happened again in M3/M4.
  Edit files with the Edit/Write tools, or write a script file with Write and run it.
- **A GBNF line rule that can match a marker line makes the markers optional.** The first
  `edits.gbnf` let the model never close a block, which looked like "the grammar is ignored".
  Keep marker exclusion in `line` when changing the grammar; `tests/test_m4.py` covers it.
- **The 4B loops after a correct edit**, restating it in wider blocks until the token cap. The
  streaming early stop in `generate_edits` handles it; keep edit calls streamed.
- **A retry can make things worse**: given an error, the model sometimes restates its earlier
  blocks as if they were applied. Prefer deterministic repairs (as with stray imports) where the
  fix is unambiguous.
- llama-server sends no timings for a stream we cancel; token counts for those calls are
  estimates (`predicted_n_est`).
- The Windows console is cp1252: set `PYTHONIOENCODING=utf-8` when printing orchestrator output.
  The bench logs show `€` as `â‚¬` (cp1252 view of UTF-8); the files themselves are fine.
- A venv's `python.exe` is a launcher with the real interpreter as a child; memory checks must
  include children. On Windows a CUDA process's private bytes include VRAM backing: use the
  working set.
- Paths contain a space: quote them in llama-swap `cmd` lines (the renderer does).
- llama.cpp release tags are all marked prerelease; `/releases/latest` is useless.
- `render_swap_config.fill()` must leave llama-swap's `${PORT}` alone. Don't switch to
  `str.format`.
- pytest uses `--basetemp=.pytest_tmp`. Starlette's TestClient warns about httpx; harmless.
- Check new llama.cpp or llama-swap flags against `--help`; several changed since the plan.

## Next

- **L1 is still unverified live**: no task needed it in the M5 bench (2026-12-08). Check it the
  first time it fires (look for `fix L1` in `runtime/logs/bench.log`): does the 4B write usable
  blocks with thinking on and no grammar? `bench/run.py --out NAME` keeps earlier results files.
- Run it a few times to get a pass rate rather than one result per task (still open from M4).
- **M6 sweep, ready to run, not yet run**: `bench/sweep.py` + `bench/sweep/m6.yaml` (11 configs:
  the 4B quants IQ4_XS..Q8_0, plan reasoning off, `-fa off`, 2B Q6_K/Q8_0) measure pass rates.
  The user plans to run it on a rented 3090 (`agentctl bundle`, then `scripts/cloud/setup.sh`
  and `scripts/cloud/run.sh`, see `bench/sweep/CLOUD.md`). Pass rates transfer; speed doesn't.
  `report --hw bench/results/hw.json` estimates wall time on the laptop from the token counts.
  Then confirm the chosen configs with real local runs. `setup.sh` has only been
  syntax-checked, never run on Linux. The plumbing is tested with a fake llama-server
  (`tests/test_sweep.py`).
- M0 found that on this laptop the CPU and Vulkan generate faster than CUDA (6.2 vs 3.6 tok/s;
  prompt processing is the other way round, 27 vs 45). The bench is generation-heavy, so the
  `--hw` estimates may favour a CPU or Vulkan agent: measure that locally.
- Not in the sweep: MTP (speed only; no model file chosen yet), more bench tasks (6 is coarse).
- Not verified in VS Code: apply mode and `/undo` from Continue's chat, and skills from the chat.

Questions still open from PLAN §10, for the user:
- Which tree-sitter languages come next? (Python is done; the user's other code includes C and
  Terraform under `tests/`.)
- Should Continue's own agent mode be a baseline?
- In practice, Windows is the first OS.
