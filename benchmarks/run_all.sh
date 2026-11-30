#!/usr/bin/env bash
# Every number and chart in the README and the write-up, from scratch, in one run (~3-4 h on an RTX 3060 Ti).
# Needs the fixtures (make_fixtures.sh), GPU perf-counter access for ncu, and ../.venv with torch + matplotlib.
# Each step logs to results/run_all.log and the run continues past a failed step, so one failure doesn't cost the rest.
#
#   1. build every stage          bin/bench_s*
#   2. correctness gate           results/correctness.csv
#   3. SDPA reference point       results/sdpa.csv
#   4. sequence-length sweep      results/n_sweep.csv
#   5. Nsight Compute + timing    results/raw/, results/timing.csv   (final stages first, so they're done earliest)
#   6. summary + charts           results/summary.csv, charts/
cd "$(dirname "$0")"
PY=../.venv/bin/python
LOG=results/run_all.log
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/bin/.mplconfig}
mkdir -p results bin "$MPLCONFIGDIR"
: > "$LOG"

step() {   # step <name> <command...>
    local name=$1; shift
    echo "=== $(date '+%F %T')  $name" | tee -a "$LOG"
    if "$@" >> "$LOG" 2>&1; then
        echo "    ok    $(date '+%T')" | tee -a "$LOG"
    else
        echo "    FAILED ($?) - see $LOG" | tee -a "$LOG"
    fi
}

step build            bash build_all.sh
step gate             python3 run_gate.py
step sdpa             "$PY" sdpa_baseline.py
step n_sweep          "$PY" n_sweep.py
step "ncu 10-11"      python3 run_ncu.py 10 11
step "ncu all"        python3 run_ncu.py
step summarize        python3 summarize.py
step charts           "$PY" make_charts.py
echo "=== $(date '+%F %T')  done" | tee -a "$LOG"
