#!/usr/bin/env bash
# Every number and chart in the README and the write-up, from scratch, in one run (~3-4 h on an RTX 3060 Ti).
# Needs the fixtures (make fixtures), GPU perf-counter access for ncu, and ../.venv with torch + matplotlib + uv.
# Each step logs to results/run_all.log; the run continues past a failed step, so one failure doesn't cost the rest.
#
#   build + test    stage binaries, fa2 extension, pytest                      bin/, tests
#   gate            every stage x workload x tile vs fp64                       results/correctness.csv
#   library         SDPA on the ladder workloads; fa2 vs SDPA grid + model shapes; N sweep
#                                                                               results/{sdpa,sdpa_compare,model_shapes,n_sweep}.csv
#   profile         Nsight Compute (clocks locked to base) + wall time          results/raw/, results/timing.csv
#   report          summary, % of peak, precision, charts                       results/*.csv, charts/
#   environment     GPU / driver / CUDA / commit / binary hashes / clock range  results/env.json, results/telemetry.csv
cd "$(dirname "$0")"
PY=../.venv/bin/python
LOG=results/run_all.log
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/bin/.mplconfig}
export PATH="$(cd ../.venv/bin && pwd):$PATH"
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

# wall-clock timings run at boost; lock the SM clock if allowed (needs admin - not possible from a WSL user shell)
if nvidia-smi -lgc 1410,1410 >> "$LOG" 2>&1; then
    LOCK="SM clock locked to 1410 MHz (base) for wall timings"
    trap 'nvidia-smi -rgc >/dev/null 2>&1' EXIT
else
    LOCK="not permitted - wall timings at default boost; see telemetry for the clock range"
fi
echo "clock lock: $LOCK" | tee -a "$LOG"

# clock / temperature / throttle telemetry for the whole run, summarised into env.json at the end
nvidia-smi --query-gpu=timestamp,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,clocks_event_reasons.active \
    --format=csv -lms 1000 > results/telemetry.csv 2>/dev/null &
TELEMETRY=$!
trap 'kill $TELEMETRY 2>/dev/null; nvidia-smi -rgc >/dev/null 2>&1' EXIT

step build            bash build_all.sh
step "fa2 extension"  bash -c "cd .. && uv pip install --python .venv/bin/python --no-build-isolation -e python"
[[ -d ../tests ]] && step tests "$PY" -m pytest ../tests -q -p no:cacheprovider   # local only (tests/ is not published)
step gate             python3 run_gate.py
step "sdpa (ladder)"  "$PY" sdpa_baseline.py
step "fa2 vs sdpa"    "$PY" compare_sdpa.py
step "model shapes"   "$PY" model_shapes.py
step "n sweep"        "$PY" n_sweep.py
step "ncu 10-11"      python3 run_ncu.py 10 11
step "ncu all"        python3 run_ncu.py
step summarize        python3 summarize.py
step analysis         python3 analysis.py
step charts           "$PY" make_charts.py
kill $TELEMETRY 2>/dev/null
step environment      "$PY" env_capture.py --clock-lock "$LOCK"
echo "=== $(date '+%F %T')  done" | tee -a "$LOG"
