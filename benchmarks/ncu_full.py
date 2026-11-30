"""Full Nsight Compute reports (every section, with source) for the handful of configs the docs screenshot.

The main profile (run_ncu.py) collects a fixed 69-metric set for every config, which is fast but leaves the GUI's
formatted panels (Warp State Statistics, Memory Workload Analysis, the roofline) empty. This collects `--set full` for
the best tile of the stages the write-up compares, so those panels can be opened in ncu-ui:

    stage 2 vs 1   (workload A0)   the causal mask's Q reloads - Source page
    stage 4 vs 5   (workload B)    the accidental 4x - Warp State Statistics
    stage 6 vs 7   (workload B)    bank conflicts - Memory Workload Analysis > Shared Memory
    stage 12       (workload B)    the final kernel - roofline, tensor pipe

Best tile = lowest ncu time in results/summary.csv. Output: results/full/<stage>_<workload>_br<r>_bc<c>.ncu-rep
(gitignored, like results/raw/). Needs GPU performance-counter access.

usage: python ncu_full.py
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

from matrix import STAGES, WORKLOADS

ROOT = Path(__file__).parent
NCU = os.environ.get("NCU", "ncu")
OUT = ROOT / "results" / "full"
STAGE_ID = {v: k for k, v in STAGES.items()}
PICKS = [("01_tiled", "A0"), ("02_causal_mask", "A0"), ("04_multihead", "B"), ("05_s_registers", "B"),
         ("06_warp_partitioning", "B"), ("07_fp16_smem", "B"), ("12_diagonal_mask", "B")]


def main():
    with open(ROOT / "results" / "summary.csv", newline="") as f:
        summ = [r for r in csv.DictReader(f) if r["status"] == "PASS" and r.get("ncu_ms")]
    with open(ROOT / "results" / "correctness.csv", newline="") as f:
        tol = {(r["stage"], r["workload"], r["br"], r["bc"]): r.get("tol") or "1e-4" for r in csv.DictReader(f)}
    OUT.mkdir(parents=True, exist_ok=True)
    for stage, wl in PICKS:
        rows = [r for r in summ if r["stage"] == stage and r["workload"] == wl]
        if not rows:
            print(f"{stage} {wl}: not in summary.csv - profile it first", flush=True)
            continue
        b = min(rows, key=lambda r: float(r["ncu_ms"]))
        fixture, causal = WORKLOADS[wl]
        out = OUT / f"{stage}_{wl}_br{b['br']}_bc{b['bc']}"
        cmd = [NCU, "--set", "full", "--import-source", "yes", "--clock-control", "base", "--cache-control", "all",
               "-k", "regex:flash_attention", "--launch-skip", "1", "--launch-count", "1", "-f", "-o", str(out),
               str(ROOT / f"bin/bench_s{STAGE_ID[stage]}"), "--fixture", f"fixtures/{fixture}", "--causal",
               str(causal), "--br", b["br"], "--bc", b["bc"], "--mode", "profile",
               "--tol", tol.get((stage, wl, b["br"], b["bc"]), "1e-4")]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if "ERR_NVGPUCTRPERM" in p.stdout + p.stderr:
            sys.exit("ncu: no permission for GPU performance counters")
        ok = out.with_suffix(".ncu-rep").exists()
        print(f"{stage:22s} {wl:3s} {b['br']:>3s}x{b['bc']:<3s} {'ok' if ok else 'FAILED: ' + (p.stdout + p.stderr)[-200:]}",
              flush=True)
    print(f"-> {OUT}  (open in Nsight Compute: ncu-ui <file>.ncu-rep)")


if __name__ == "__main__":
    main()
