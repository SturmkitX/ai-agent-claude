#!/usr/bin/env bash
# Run the M6 sweep on the rented machine and pack the results for download.
#
#   bash scripts/cloud/run.sh                     # all configs, RUNS=3, PARALLEL=4
#   RUNS=1 PARALLEL=4 bash scripts/cloud/run.sh   # a quick screen
#   bash scripts/cloud/run.sh --only 4b-q4km      # extra arguments go to `sweep.py run`
#
# Resumable: run it again after an interruption and finished jobs are skipped. Run it inside
# tmux or screen (or with nohup) so a dropped SSH connection doesn't stop it.
set -euo pipefail
cd "$(dirname "$0")/../.."

SWEEP="${SWEEP:-bench/sweep/m6.yaml}"
RUNS="${RUNS:-3}"
PARALLEL="${PARALLEL:-4}"
NAME="$(basename "$SWEEP" .yaml)"

set +e
.venv/bin/python bench/sweep.py run "$SWEEP" --runs "$RUNS" --parallel "$PARALLEL" "$@" \
  2>&1 | tee -a "sweep-$NAME.log"
status=${PIPESTATUS[0]}
set -e
.venv/bin/python bench/sweep.py report "$SWEEP" >/dev/null
tar czf "sweep-results-$NAME.tar.gz" "bench/results/sweep/$NAME" "sweep-$NAME.log"
echo
echo "results: $(pwd)/sweep-results-$NAME.tar.gz  (sweep exit status $status)"
echo "copy it back with:  scp -P <port> root@<host>:$(pwd)/sweep-results-$NAME.tar.gz ."
exit "$status"
