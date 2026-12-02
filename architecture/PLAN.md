# smallagent: a local coding agent for VS Code built on small models

> **For Claude Code:** this is the build plan. Work through the milestones in order, and treat each milestone's acceptance criteria as its definition of done. Before writing any llama.cpp or llama-swap flags, check them against `llama-server --help` and the llama-swap README for the installed versions. Both projects move fast, and the flag names below were correct as of Dec 2026 but may have changed. **Ask before downloading any file larger than 500 MB.**

---

## 1. Goal

Build a private, offline coding assistant for VS Code that gets the most out of models **under 4 GB on disk**. It must run in **4–8 GB of usable system RAM**, either on **CPU only** or with an **old 4 GB mobile NVIDIA GPU** (Maxwell/Pascal era, e.g. GTX 960M, 1050, 1050 Ti, MX series). The user picks the mode with a profile switch.

Efficiency is the main goal:

1. **Code before model.** Anything deterministic (finding files, reading symbols, running tests, applying diffs) never goes through an LLM.
2. **One narrow job per model call**, with a small, clean context (ideally 2–6K tokens).
3. **Split large requests into independent subtasks.** Each subtask runs in a fresh context, so the KV cache and prompt-processing cost stay small.
4. **Constrain every structured output** with a grammar or JSON schema, so small models can't produce malformed output.
5. **Escalate effort only when a check fails**: first without reasoning, then with reasoning, then ask the user.

Out of scope for v1: fine-tuning, multi-GPU setups, cloud models (an optional remote fallback can be added later, off by default).

---

## 2. Architecture

```
VS Code
 ├─ Continue extension ── chat / edit ──► orchestrator (:8700, OpenAI-compatible)
 │                                          │
 │                                          ├─ context engine (ripgrep, SQLite FTS5, tree-sitter)
 │                                          ├─ planner  ─┐
 │                                          ├─ workers  ─┼─► llama-swap (:8080) ─► llama-server processes
 │                                          ├─ verifier (runs project commands)    (one agent model at a time,
 │                                          └─ edit applier (git checkpoint)        FIM model pinned)
 └─ autocomplete (FIM) ───────────────────────────────► llama-swap (:8080) ─► FIM llama-server
```

Components reused as they are:
- **llama.cpp `llama-server`**: the inference runtime. Separate builds for CPU, CUDA 12 and Vulkan.
- **llama-swap**: a single binary with one YAML config. Exposes one OpenAI-compatible endpoint and starts or stops models on demand. Its groups feature keeps the FIM model pinned while agent models swap.
- **Continue** (VS Code extension): the UI. Each model gets its own roles: autocomplete → FIM model, chat/edit → orchestrator.
  - Alternative autocomplete client: `ggml-org/llama.vscode`, which is built for llama.cpp FIM and reuses context across requests. Evaluate it in M1 and keep whichever has lower latency.

The one new component is the **orchestrator**: a small Python service that looks like an OpenAI endpoint to Continue and runs the plan → execute → verify pipeline behind it.

---

## 3. Hardware profiles

Profiles live in `profiles/*.yaml`. `scripts/render_swap_config.py --profile <name>` generates the llama-swap config from `configs/llama-swap.template.yaml`. `agentctl up --profile <name>` starts everything. `agentctl detect` suggests a profile:

- It runs `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv`.
- If no NVIDIA GPU is found, or VRAM is under 3.5 GB, it suggests a CPU profile.
- It reads available RAM to choose between 4G and 8G.

Users can always override the suggestion, e.g. to force CPU mode on a machine that has a GPU.

| Profile | Target hardware | FIM model (always loaded) | Agent model (swapped in) | Agent context | Est. peak RAM / VRAM |
|---|---|---|---|---|---|
| `cpu-4g` | 4 GB usable RAM, no GPU | Qwen2.5-Coder-0.5B **base**, Q8_0 (~0.5 GB) | Qwen3.5-4B **IQ4_XS** (~2.7 GB) | 8K | RAM ≈ 3.6 GB |
| `cpu-8g` | 8 GB usable RAM, no GPU | Qwen2.5-Coder-1.5B **base**, Q8_0 (~1.6 GB) | Qwen3.5-4B **Q5_K_M** (~3.4 GB) | 8–12K | RAM ≈ 5.5 GB |
| `gpu-4g` | 4 GB VRAM + 4–8 GB RAM | 1.5B base Q8_0 on **CPU** (0.5B if RAM ≤ 4 GB) | Qwen3.5-4B **UD-Q4_K_XL** fully on GPU (`-ngl 99`) | 8K | VRAM ≈ 3.4 GB, RAM ≈ 2 GB |

Optional models (8 GB profiles only, off by default, keep only if the M6 benchmarks show they help):
- **Router/summarizer:** Qwen3.5-0.8B Q8_0 (~1 GB).
- **Embeddings:** a ~0.6B embedding model, used for semantic code search on top of FTS5.

Low-RAM fallback agent: **Qwen3.5-2B Q6_K**. Use it when 4B is too slow on weak CPUs, and compare the two in M6.

Notes:
- Sizes are approximate. Keep exact filenames and URLs in the profile files, never hardcode them in code.
- Don't load the Qwen3.5 vision projector (`mmproj`). It isn't needed and wastes memory.
- Qwen3.5 small models use a hybrid architecture: most layers keep a fixed-size state instead of a KV cache. Longer contexts therefore cost little RAM, but prompt processing still costs CPU time, so keep prompts small anyway.

### 3.1 Backends and the old-GPU problem
- **CPU build:** standard llama.cpp release with AVX2. Set `-t` to the number of physical cores.
- **CUDA build: must be CUDA 12.x.** CUDA 13 removed support for Maxwell, Pascal and Volta. llama.cpp still publishes CUDA 12 builds that include compute capability 6.1 (Pascal). Check the card's compute capability; Maxwell is 5.0/5.2.
  - Linux: newer NVIDIA driver branches (590+) have dropped Pascal/Maxwell. Stay on the 580 legacy branch. `agentctl detect` should print a warning when it sees this combination.
- **Vulkan build:** the fallback when CUDA 12 can't be set up. Confirm in M0 that the Vulkan backend supports Qwen3.5's hybrid (Gated DeltaNet) layers at acceptable speed.
- Each profile stores its `llama_server_bin` path, so CPU and GPU builds can live side by side.
- Flash attention on Pascal: benchmark `-fa on` against `-fa off`. Quantizing the V cache (`-ctv q8_0`) needs flash attention.

### 3.2 Starting llama-server flags (check names with `--help`)
```
# agent model
-c 8192 -np 1 -fa on -ctk q8_0 -ctv q8_0 --cache-reuse 256
-b 512 -ub 256           # smaller batches mean less memory on low-RAM machines
-t <physical cores>      # CPU profiles; on gpu-4g use a small -t
-ngl 0 | 99              # CPU | GPU
--jinja                  # chat template, needed for tool/thinking flags
# FIM model
-c 4096 -np 1 --cache-reuse 256 -t 2   # leave cores free for the agent
```
- Keep mmap on (the default) and **don't use `--mlock`** on 4 GB machines.
- Check whether the installed llama.cpp can fit offload automatically. If it can't, add `agentctl fit` to binary-search `-ngl` for partial offload. This allows a future `gpu-4g-q5` profile running Q5_K_M with partial offload.
- Speculative decoding: Unsloth publishes an **MTP build of Qwen3.5-4B**, which llama.cpp can use to speed up decoding without a separate draft model. Benchmark it on both CPU and GPU in M6, and keep it only if tokens/s improve without hurting results.

---

## 4. Choosing quantization levels

Rules (the M6 benchmark harness confirms or overrides them per machine):
1. **Smaller models need more bits.** Use Q8_0 (or at least Q6_K) for 0.5–2B models. Use 4–5 bits for the 4B.
2. **Always use imatrix or dynamic quants** (Unsloth `UD-*`, bartowski imatrix), never plain static ones. They give better accuracy at the same size.
3. **Rank by memory left after loading, not by file size.** The model plus KV cache plus the OS and VS Code must fit without swapping to disk. Swapping to disk ruins performance much faster than one quant step costs in quality.
4. Candidate grid for the 4B (approximate sizes): IQ4_XS 2.7 GB · Q4_K_M 3.0 GB · UD-Q4_K_XL ~2.8–3.0 GB · Q5_K_M 3.4 GB · Q6_K 3.8 GB.
5. FIM grid: 0.5B Q8_0 vs 1.5B Q6_K vs 1.5B Q8_0. Always use **base** models for FIM, never instruct models.
6. **Judge by task pass rate** on the bench suite (§9), then by wall time. Perplexity and KLD are only a sanity check.

---

## 5. Orchestrator

**Python 3.11+, minimal dependencies** (`httpx`, `starlette` + `uvicorn` or similar; `tree-sitter` via a language pack; SQLite FTS5 from the standard library). **No LangChain or agent frameworks.** Target resident memory: **under 150 MB**.

### 5.1 API exposed to Continue
OpenAI-compatible `POST /v1/chat/completions` with streaming, plus `GET /v1/models` listing three virtual models:
- `smart`: the full pipeline (triage → context → plan → subtasks → verify → merge).
- `quick`: a single direct call to the agent model with auto-gathered context. No planning.
- `plan`: returns the plan for the user to review without running it. Running the same request again with `smart` executes it.

Progress goes back as streamed text (e.g. `Planning… 3 subtasks` / `✓ t1 edit utils.py` / `✗ t2 tests failed, retrying with reasoning`), because Continue displays streamed chat text.

### 5.2 Pipeline

**Step 0: Triage (rules first).**
- Regex/keyword rules decide `quick` or `smart`. Questions, "explain", "what does" → quick. Edit verbs, multiple files, "add/refactor/fix" → smart.
- If the rules can't decide, use a tiny grammar-constrained call (`{"route":"quick"|"smart"}`) to **whichever model is already loaded**, so triage never forces a swap.

**Step 1: Context (no LLM).**
- Sources: the active file and selection from Continue's request, ripgrep hits for identifiers in the request, the SQLite FTS5 index of code chunks, and a tree-sitter symbol table (definitions, references, imports).
- **Skeleton views:** for files that are relevant but not being edited, include only signatures and docstrings, never bodies. This is the biggest token saver.
- LSP/compiler diagnostics, if the request mentions errors.
- The output is a ranked candidate list of files and symbols with a token estimate for each.

**Step 2: Plan (4B with reasoning on).**
- Turn on reasoning per request via chat-template kwargs (`enable_thinking: true`). The small Qwen3.5 models have reasoning off by default.
- The output is constrained by `grammars/plan.json` (JSON schema → llama-server `json_schema`/grammar):
  ```json
  {
    "summary": "string <= 300 chars",
    "subtasks": [
      {
        "id": "t1",
        "kind": "edit | create | test | explain",
        "goal": "string <= 200 chars",
        "files": ["path"],
        "symbols": ["name"],
        "depends_on": ["t0"],
        "check": "how we know it worked (command or condition)"
      }
    ]
  }
  ```
- Hard limits: **at most 6 subtasks**, and each may touch at most 2 files. If the plan breaks these limits, ask the model once to re-plan more coarsely, then fail clearly.
- The orchestrator checks the plan: paths exist (unless `kind=create`), there are no dependency cycles, and symbols resolve.

**Step 3: Execute subtasks (4B, reasoning off).**
- Run them in topological order, one at a time on the single loaded model. **Batch by model:** do all planner work first, then all worker work, so llama-swap swaps as little as possible.
- Each subtask's context contains only:
  - its goal,
  - the target code region (the symbol's definition ± N lines, chosen with tree-sitter),
  - skeletons of the symbols it references,
  - a summary of each prerequisite subtask's diff (not the full transcript).
- Budget: about **3K tokens of code context**, configurable per profile.
- Keep the system prompt and format example identical across subtasks so llama.cpp's prompt cache (`--cache-reuse`) can reuse them.
- **Edit format: SEARCH/REPLACE text blocks constrained by a GBNF grammar (`grammars/edits.gbnf`), not JSON.** Small models make escaping mistakes when they put code inside JSON strings; plain-text blocks avoid that.
  ```
  path/to/file.py
  <<<<<<< SEARCH
  exact existing lines
  =======
  new lines
  >>>>>>> REPLACE
  ```

**Step 4: Apply and verify.**
- The edit applier tries an exact match first, then a whitespace-tolerant match, then a fuzzy match (difflib ratio ≥ 0.9 on a unique location). If nothing matches, return the error together with the actual surrounding lines, and retry that subtask.
- Run the project's commands from `.smallagent.yaml`: format, lint, typecheck, and fast tests (only the affected ones where possible), each with a timeout.
- On failure, trim the error output to the first relevant ~40 lines and send it to the **same subtask** as a retry.
- Escalation per subtask:
  - L0 is reasoning off (1 retry).
  - L1 is reasoning on (1 retry).
  - L2 is an optional remote model (off by default).
  - L3 stops and reports to the user with the partial result.

**Step 5: Merge and report.**
- `propose` mode (default): stream back a unified diff per file in fenced blocks, so Continue's Apply button works, and nothing is written.
- `apply` mode: before writing, save a checkpoint with `git stash create` (or a ref under `refs/smallagent/`), then write the files. The user reviews changes in VS Code's Source Control view, and `agentctl undo` restores the checkpoint.
- Finish with a short summary written by the model (≤ 5 lines). Skip it in the 4 GB profile and use a template instead.

### 5.3 Prompting rules for small models
- System prompts under ~300 tokens: one role, one task, one format example.
- Put the instruction **after** the context, since small models pay most attention to recent tokens.
- Don't ask for chain-of-thought in non-reasoning mode. Use reasoning mode instead.
- Sampling: start with Qwen's published settings for each mode, then tune temperature and presence penalty on the bench suite. Edits usually need lower temperature than chat.
- Never send the conversation history to workers. The orchestrator owns the state.

### 5.4 Project config: `.smallagent.yaml`
```yaml
languages: [python, typescript]
commands:
  format: "ruff format {files}"
  lint: "ruff check {files}"
  typecheck: "mypy {files}"
  test: "pytest -x -q {tests}"
timeouts_s: { lint: 30, test: 120 }
ignore: [node_modules, .venv, dist]
mode: propose        # or apply
```

---

## 6. Continue configuration (template in `configs/continue.config.yaml`)
- `smallagent smart`, `smallagent quick`, `smallagent plan`: provider `openai`, `apiBase: http://127.0.0.1:8700/v1`, roles `[chat, edit]`.
- `fim`: provider `llama.cpp`, pointing at llama-swap's FIM model, role `[autocomplete]`. Set debounce and max-token options for low latency.
- Turn off Continue's own codebase indexing and embeddings, because the orchestrator does that work and duplicating it wastes RAM.

---

## 7. Repository layout
```
smallagent/
  PLAN.md
  profiles/            cpu-4g.yaml  cpu-8g.yaml  gpu-4g.yaml
  configs/             llama-swap.template.yaml  continue.config.yaml
  scripts/             agentctl  detect_hw.py  fetch_models.py  render_swap_config.py
  orchestrator/
    server.py          # OpenAI-compatible API + streaming progress
    llm.py             # client for llama-swap; per-request thinking toggle, grammar/schema
    triage.py
    context/           index_fts.py  symbols_treesitter.py  skeleton.py  ranker.py
    planner.py
    worker.py
    edits.py           # SEARCH/REPLACE parsing + matching + applying
    verify.py
    checkpoint.py      # git checkpoints / undo
    grammars/          plan.json  edits.gbnf  route.json
    prompts/           plan.md  edit.md  test.md  explain.md
  bench/
    tasks/             # small task suites with automatic checks
    run.py             # pass rate, wall time, tokens, peak RSS/VRAM, swap count
  tests/
```

---

## 8. Milestones

**M0: Hardware and runtime.**
- `detect_hw.py`; scripts to fetch or build llama.cpp (CPU, CUDA 12, Vulkan); `fetch_models.py`, which asks for confirmation and checks hashes.
- *Done when:* `llama-bench` results (prompt-processing and generation tokens/s) for each available backend and profile model are saved to `bench/results/hw.md`.

**M1: Existing tools only.**
- llama-swap config rendered from a profile; Continue chat pointed at the 4B directly; FIM autocomplete working. Compare Continue with llama.vscode for autocomplete.
- *Done when:*
  - Chat and autocomplete work in VS Code.
  - FIM median latency is under 500 ms on `gpu-4g` and under 1 s on CPU profiles (targets).
  - Peak memory stays within the profile budget with VS Code open.

**M2: Orchestrator skeleton.**
- `/v1/models`, `/v1/chat/completions` with streaming, the `quick` route, triage rules.
- *Done when:* Continue can chat through the orchestrator with streamed progress, and the orchestrator's resident memory is under 150 MB.

**M3: Context engine.**
- FTS5 index (incremental, keyed on file modification time), tree-sitter symbols, skeleton views, ranker with token budgets.
- *Done when:* on a 50K-line repo, indexing takes under 60 s on CPU, a query returns in under 200 ms, and there are unit tests for skeleton output.

**M4: Planner, workers, edits (propose mode).**
- *Done when:*
  - Plans always parse (grammar-enforced).
  - The edit applier has unit tests for exact, whitespace-tolerant, fuzzy and failure cases.
  - Multi-file requests produce correct diffs on at least 5 bench tasks.

**M5: Verify loop, escalation, apply mode.**
- *Done when:* a failing check triggers a retry, then escalation, then a clear report; `apply` and `undo` work; no subtask ever sees another subtask's full transcript.

**M6: Benchmarks and quant tuning.**
- Run the bench suite across the quant grid (§4), MTP on/off, `-fa` on/off, and 2B vs 4B, for each profile.
- *Done when:* each profile's defaults are chosen from data and the results are saved to `bench/results/`.

**M7: Polish.**
- `agentctl status` (loaded models, RAM/VRAM in use), structured logs, README, troubleshooting (CUDA 12 vs 13, Linux driver branch, Vulkan fallback).

---

## 9. Benchmark suite (bench/)
- 20–30 small tasks, each with an automatic check, drawn from 2–3 real repos:
  - rename a symbol across files,
  - add a parameter and update its callers,
  - write a unit test for a function,
  - fix a deliberately broken test,
  - explain a module (checked against a few must-mention terms),
  - add input validation.
- Metrics per run: pass rate, wall time, prompt and generated tokens, number of model swaps, peak RSS/VRAM, escalation level reached.
- Use the same suite for every tuning decision. Don't tune on anecdotes.

---

## 10. Risks and open questions
- **Old GPUs:** CUDA 12 builds and the 580 legacy driver branch may disappear eventually, so Vulkan must stay a working fallback.
- **CPU prompt processing** is the real bottleneck (likely tens to low hundreds of tokens/s on laptop CPUs). Every design choice should cut prompt tokens.
- **CPU contention:** FIM and agent calls compete for cores. Consider pausing FIM while a `smart` run is active (orchestrator → simple flag the FIM side checks), or pin thread counts.
- **Model churn:** newer small models (including Qwen3.8 distills) appear often. Keep models in profiles only, so a swap is one config change plus a bench run.
- **Open:**
  - Which OS comes first (Linux, Windows or macOS)?
  - Which languages need tree-sitter grammars first?
  - Should Continue's agent mode with tools be tested against our pipeline, as a baseline?
