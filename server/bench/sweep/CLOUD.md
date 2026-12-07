# Running the M6 sweep on a rented GPU (e.g. vast.ai)

The sweep measures **pass rates** (does the task pass?) for each model, quant and setting in
`bench/sweep/m6.yaml`. Pass rates don't depend on the hardware, so a fast rented GPU can
measure them. **Speed does depend on the hardware**: measure it on the target machine
(`agentctl bench-hw`), and `sweep.py report --hw` estimates each config's wall time there
from the token counts.

## 1. On your machine: pack the project

```sh
cd server
scripts/agentctl bundle            # -> dist/smallagent-sweep.tar.gz (~160 KB: code only)
```

## 2. Rent a machine

- GPU: one RTX 3090 (24 GB) is plenty. 4–5 jobs run side by side.
- Image: a **CUDA devel** image, e.g. `nvidia/cuda:12.4.1-devel-ubuntu22.04`. The setup uses the
  prebuilt llama.cpp release if there is one for Linux CUDA; otherwise it builds from source,
  which needs `nvcc` (devel images have it, runtime images don't).
- Disk: **40 GB** or more. The models are ~25 GB, plus the build and the results.
- Nothing private is uploaded: the bundle is this project's code and the bench fixture.

## 3. On the rented machine

```sh
scp -P <port> dist/smallagent-sweep.tar.gz root@<host>:~      # from your machine
ssh -p <port> root@<host>
tar xzf smallagent-sweep.tar.gz && cd smallagent
bash scripts/cloud/setup.sh        # ~15-30 min, mostly the model downloads; safe to re-run
tmux new -s sweep                  # so a dropped connection doesn't stop the run
bash scripts/cloud/run.sh          # RUNS=3 PARALLEL=4 by default
```

`setup.sh` ends with the fast tests and the bench baseline. If those fail, stop there and
bring back the output.

Quick screen first: 11 configs x 1 run. That's an estimated 15-30 min on a 3090 with 4 jobs
at a time, and 3 runs take ~45-90 min. These are guesses from expected 3090 speeds: nothing
has been measured there yet, and the first finished jobs give the real pace.

```sh
RUNS=1 bash scripts/cloud/run.sh
```

Then the full run (the screen's results are kept, and only runs 2 and 3 are added):

```sh
RUNS=3 bash scripts/cloud/run.sh
```

Options pass through to `bench/sweep.py run`, e.g. `bash scripts/cloud/run.sh --only 4b-q4km`.
The run is resumable: after an interruption, run the same command again.

Watch it: `tail -f sweep-m6.log`. Each finished job prints a line with its pass count, the
elapsed time and an estimate of the time left. Check `nvidia-smi` in the first minutes:
if VRAM is near 24 GB, use `PARALLEL=3`.

## 4. Bring the results back

`run.sh` ends by writing `sweep-results-m6.tar.gz`:

```sh
scp -P <port> root@<host>:~/smallagent/sweep-results-m6.tar.gz .      # from your machine
cd server && tar xzf ../sweep-results-m6.tar.gz                         # -> bench/results/sweep/m6/
.venv/Scripts/python bench/sweep.py report bench/sweep/m6.yaml --hw bench/results/hw.json
```

`report.md` has the pass rate per config and per task, mean tokens per task, and (with
`--hw`) estimated minutes per task on this laptop for each backend in `hw.json`. Each job's
folder also has the llama-server log, the bench output and every model call
(`calls-runN.log`), for when a task fails. **Destroy the instance** when you're done:
providers bill until it is destroyed.

## What it can't tell you

- Speed on the target hardware: `--hw` gives an estimate only. Confirm the chosen configs
  with a real local run (`bench/run.py`), and measure configs missing from `hw.json` with
  `agentctl bench-hw`.
- MTP (speculative decoding) only changes speed, so it isn't in the sweep.
- With 6 tasks, one task is 17 points of pass rate. More runs narrow the noise from sampling,
  not the narrowness of the suite.
