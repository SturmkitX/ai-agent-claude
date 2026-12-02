## Observations (2026-12-02, GTX 950M laptop)

**Every backend runs every profile model, with no failures.** Vulkan runs Qwen3.5's hybrid
(Gated DeltaNet) layers, so it is a working fallback. It also confirms that the prebuilt CUDA 12.4
Windows build runs on compute capability 5.0 (Maxwell).

**On this GPU, offloading to the GPU barely pays off:**

- The card is the **DDR3** 950M: its maximum memory clock is 900 MHz, about 29 GB/s. That is
  roughly the same as the system's DDR3L-1600 dual-channel RAM (about 26 GB/s), and generation
  speed is bandwidth-bound.
- Generation (tg) on CUDA is **slower than on the CPU** for every model. For the 4B UD-Q4_K_XL it
  is 3.6 t/s against 6.2 t/s. The whole model was on the GPU (2 graph splits, 33/33 layers), so
  this is not a CPU fallback.
  - The likely cause: compute capability 5.0 has no `dp4a`, which llama.cpp's quantized
    matrix-vector kernels use from 6.1 (Pascal) up.
  - `-t 2` versus `-t 4` makes no real difference on CUDA.
- Prompt processing (pp) on CUDA is about **1.7× faster** than on the CPU for the 4B
  (45 against 27 t/s). A larger `-ub` helps only a little: pp2048 is 40 / 44 / 46 t/s at
  `-ub` 256 / 512 / 1024.
- On Vulkan, generation is close to the CPU (about 6 t/s for the 4B), but prompt processing is
  slower than on the CPU (about 24 t/s).
- Small models gain the most from CUDA prompt processing: the 0.5B FIM model reaches about
  600 t/s, against 100 t/s on the CPU.

**`-fa on` against `-fa off`:**

- On CUDA, `-fa on` is equal or better for every model, and it allows the q8_0 V cache. Keep
  `-fa on`.
- On Vulkan the difference is mixed and small (the 2B gets 10.5 t/s generation with fa off,
  against 8.7 with fa on). Decide per model in M6.

**What this means for later milestones (decisions belong to M6, with the task bench):**

- On a DDR3 Maxwell card, `gpu-4g` is mostly useful because it **takes agent work off the CPU**,
  leaving the cores to FIM, and because it reads prompts faster. It does not decode faster. The
  agent workload is prompt-heavy (2–6K prompt tokens, short outputs), so the 1.7× pp gain still
  matters: a 3K-token prompt takes about 67 s on CUDA against about 110 s on the CPU.
- On this machine, a hybrid layout is worth benchmarking: agent prompt processing on CUDA, and
  FIM on CUDA too, given its ~600 t/s pp and cheap generation.
- Expect GDDR5 and Pascal cards (1050 / 1050 Ti, cc 6.1, with `dp4a`) to behave very differently.
  These numbers do not carry over to them.
- In absolute terms, the 4B on this hardware runs at about 27–45 t/s pp and 6 t/s tg. That
  confirms the plan's main risk: prompt tokens are the bottleneck, so context budgets
  (§5.2 step 3) must stay tight.

**Flag check against llama.cpp b12930 (for M1):**

- Every flag in §3.2 exists.
- `--jinja` is now on by default.
- `--fit on` / `--fit-target` exist, so a custom `agentctl fit` is probably unnecessary.
- `--spec-type draft-mtp` exists for the MTP experiment.
- `--chat-template-kwargs` and `--reasoning-budget` exist for the per-request thinking toggle.
