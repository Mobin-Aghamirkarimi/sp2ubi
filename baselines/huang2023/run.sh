#!/usr/bin/env bash
# One-command runner for the Huang et al. (IEEE TVT 2023) vs SP2UBI measured baseline.
#
# Usage (from the repository root on the Ubuntu 24.04 measurement laptop):
#   bash baselines/huang2023/run.sh [--smoke] [--reps 1000]
#
#   --smoke   Runs unit tests, correctness, both benchmarks, figures and Table A with
#             tiny repetition counts in under 2 minutes (marked SMOKE, not a measurement).
#   (default) Runs full 10,000-record correctness + 4x1,000 soundness tests, then
#             single-threaded >= 1000-rep measurements of BOTH Huang et al. and SP2UBI
#             in the same session on the same machine, then generates Fig. A-C and Table A.
#             Before each benchmark it waits until the 1-minute load is <= 0.5 (the correctness
#             tests use every core); each benchmark marks its result `final` only under that rule.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
SP2UBI_ROOT="$REPO_ROOT"
TIMINGS_DIR="$SP2UBI_ROOT/experiments/timings"
OUT_DIR="$HERE/results"

SMOKE=0
REPS=1000
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --reps) REPS="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

MAX_LOAD=0.5
wait_idle() {       # up to 30 minutes for a 1-minute load <= MAX_LOAD (smoke runs do not wait)
  [ "$SMOKE" -eq 1 ] && return 0
  local t=0
  until awk -v l="$(cut -d' ' -f1 /proc/loadavg)" -v m="$MAX_LOAD" 'BEGIN{exit !(l <= m)}'; do
    [ $t -ge 1800 ] && { echo "load still $(cut -d' ' -f1 /proc/loadavg) after 30 min"; return 0; }
    [ $((t % 300)) -eq 0 ] && echo "waiting for an idle machine (1-min load $(cut -d' ' -f1 /proc/loadavg), must be <= $MAX_LOAD)"
    sleep 15; t=$((t+15))
  done
}

T_START=$(date +%s)
mkdir -p "$OUT_DIR"

echo "=== 1. Environment setup (experiments/timings/setup_envs.sh) ==="
if [ ! -x "$SP2UBI_ROOT/.venv/bin/python" ] || [ ! -x "$SP2UBI_ROOT/.venv-paillier/bin/python" ] || [ ! -x "$SP2UBI_ROOT/.venv-speed/bin/python" ]; then
  bash "$TIMINGS_DIR/setup_envs.sh"
fi

IMPL_PY="$SP2UBI_ROOT/.venv/bin/python"
PAILLIER_PY="$SP2UBI_ROOT/.venv-paillier/bin/python"
PLOT_PY="$SP2UBI_ROOT/.venv-speed/bin/python"

echo "=== 2. Machine check ==="
( bash "$TIMINGS_DIR/check_machine.sh" || true ) | tee "$OUT_DIR/machine_check.txt"

echo "=== 3. Unit tests (pytest) ==="
# Ensure pytest is available in the paillier env or run via PYTHONPATH
if "$PAILLIER_PY" -c "import pytest" >/dev/null 2>&1; then
  ( cd "$REPO_ROOT" && "$PAILLIER_PY" -m pytest -v baselines/huang2023/tests/test_huang2023.py )
else
  echo "Installing pytest into temporary check or running via python unittest fallback..."
  "$PAILLIER_PY" -m pip install -q pytest
  ( cd "$REPO_ROOT" && "$PAILLIER_PY" -m pytest -v baselines/huang2023/tests/test_huang2023.py )
fi

echo "=== 4. Correctness & soundness tests ==="
if [ "$SMOKE" -eq 1 ]; then
  ( cd "$REPO_ROOT" && "$PAILLIER_PY" -m baselines.huang2023.correctness --smoke --out "$OUT_DIR/correctness.json" )
else
  ( cd "$REPO_ROOT" && "$PAILLIER_PY" -m baselines.huang2023.correctness --honest 10000 --soundness 1000 --out "$OUT_DIR/correctness.json" )
fi

echo "=== 5. Measured benchmark: Huang et al. (2023), single thread (OMP_NUM_THREADS=1) ==="
if [ "$SMOKE" -eq 1 ]; then
  ( cd "$REPO_ROOT" && OMP_NUM_THREADS=1 "$PAILLIER_PY" -m baselines.huang2023.bench_huang2023 --smoke --out "$OUT_DIR/huang2023_bench.json" )
else
  wait_idle
  ( cd "$REPO_ROOT" && OMP_NUM_THREADS=1 "$PAILLIER_PY" -m baselines.huang2023.bench_huang2023 --reps "$REPS" --max-load "$MAX_LOAD" --out "$OUT_DIR/huang2023_bench.json" )
fi

echo "=== 6. Measured benchmark: SP2UBI risk path budget, same session (OMP_NUM_THREADS=1) ==="
if [ "$SMOKE" -eq 1 ]; then
  ( cd "$SP2UBI_ROOT" && OMP_NUM_THREADS=1 "$IMPL_PY" "$TIMINGS_DIR/bench_risk_path.py" --part budget --smoke --out "$OUT_DIR/sp2ubi_budget.json" )
else
  wait_idle
  ( cd "$SP2UBI_ROOT" && OMP_NUM_THREADS=1 "$IMPL_PY" "$TIMINGS_DIR/bench_risk_path.py" --part budget --reps "$REPS" --max-load "$MAX_LOAD" --out "$OUT_DIR/sp2ubi_budget.json" )
fi

echo "=== 7. Generate Figures A-C (PDF + PNG) and Table A (LaTeX) ==="
( cd "$REPO_ROOT" && "$PLOT_PY" -m baselines.huang2023.make_figures_and_table \
    --huang "$OUT_DIR/huang2023_bench.json" \
    --sp2ubi "$OUT_DIR/sp2ubi_budget.json" \
    --sizes "$SP2UBI_ROOT/experiments/sizes/results/risk_path_sizes.json" \
    --out-dir "$OUT_DIR" )

T_END=$(date +%s)
echo "=== DONE in $((T_END - T_START))s (results in $OUT_DIR) ==="
