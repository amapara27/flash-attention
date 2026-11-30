"""Derived tables for the write-up, from results/summary.csv and results/correctness.csv (no GPU needed).

  results/peak.csv       best tile per stage and workload: useful TFLOPS and % of the relevant hardware peak
  results/precision.csv  worst error per stage against its reference and against true fp32

Peaks (RTX 3060 Ti, GA104, 38 SMs, 4864 FP32 lanes):
  FP32 FMA:                      2 x 4864 x clock
  fp16 tensor, fp32 accumulate:  38 SMs x 512 FLOP/clk (half the fp16-accumulate rate on GeForce Ampere)
Nsight Compute times are at the locked base clock (1410 MHz); wall times run at boost, so their % of peak uses the
rated boost clock (1665 MHz) and is approximate (the card boosts higher when it's cool).
Stages 1-8 are scored against FP32, stages 9-11 against the tensor-core peak (stage 9's P @ V is still FP32, so
its tensor-core % understates how busy the FP32 pipe is).

usage: python analysis.py
"""
import csv
from pathlib import Path

RES = Path(__file__).parent / "results"
BASE_HZ, BOOST_HZ = 1.410e9, 1.665e9
FP32 = lambda hz: 2 * 4864 * hz / 1e12
TENSOR = lambda hz: 38 * 512 * hz / 1e12


def rows(name):
    with open(RES / name, newline="") as f:
        return list(csv.DictReader(f))


def main():
    summ = [r for r in rows("summary.csv") if r["status"] == "PASS" and r.get("ncu_ms")]
    stages = sorted({r["stage"] for r in summ})
    peak = []
    for s in stages:
        tensor = int(s[:2]) >= 9
        for wl in ("A0", "A", "B"):
            c = [r for r in summ if r["stage"] == s and r["workload"] == wl]
            if not c:
                continue
            b = min(c, key=lambda r: float(r["ncu_ms"]))
            pk_base = (TENSOR if tensor else FP32)(BASE_HZ)
            pk_boost = (TENSOR if tensor else FP32)(BOOST_HZ)
            tf_ncu, tf_wall = float(b["tflops_ncu"]), float(b["tflops_wall"] or 0)
            peak.append(dict(stage=s, workload=wl, tile=f"{b['br']}x{b['bc']}", ncu_ms=b["ncu_ms"],
                             wall_ms=b["wall_ms"], tflops_ncu=f"{tf_ncu:.2f}", tflops_wall=f"{tf_wall:.2f}",
                             peak="fp16 tensor (fp32 acc)" if tensor else "fp32 FMA",
                             pct_peak_ncu=f"{100 * tf_ncu / pk_base:.1f}",
                             pct_peak_wall=f"{100 * tf_wall / pk_boost:.1f}" if tf_wall else ""))
    with open(RES / "peak.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(peak[0]))
        w.writeheader()
        w.writerows(peak)

    gate = [r for r in rows("correctness.csv") if r["status"] == "PASS"]
    prec = []
    for s in sorted({r["stage"] for r in gate}):
        g = [r for r in gate if r["stage"] == s]
        perf = [r for r in g if r["fixture"] in ("single_4096", "batch4_4096")]
        odd = [r for r in g if r not in perf]
        mx = lambda rs, k: f"{max(float(r[k]) for r in rs):.2e}" if rs else ""
        prec.append(dict(stage=s, dtype=g[0]["dtype"], checks=len(g),
                         err_perf=mx(perf, "max_err"), err_vs_fp32_perf=mx(perf, "max_err_vs_fp32"),
                         err_ragged=mx(odd, "max_err"), err_vs_fp32_ragged=mx(odd, "max_err_vs_fp32"),
                         reference="fp16 inputs + fp16 P" if int(s[:2]) >= 10 else
                                   ("fp16 inputs" if g[0]["dtype"] == "fp16" else "fp32 inputs")))
    with open(RES / "precision.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prec[0]))
        w.writeheader()
        w.writerows(prec)

    print("| stage | workload | tile | ncu ms | TFLOPS | % of peak (base) |")
    print("|---|---|---|---|---|---|")
    for p in peak:
        print(f"| {p['stage']} | {p['workload']} | {p['tile']} | {float(p['ncu_ms']):.3f} | {p['tflops_ncu']} | "
              f"{p['pct_peak_ncu']}% {p['peak']} |")
    print("\n| stage | checks | err (perf) | vs fp32 (perf) | err (ragged) | reference |")
    print("|---|---|---|---|---|---|")
    for p in prec:
        print(f"| {p['stage']} | {p['checks']} | {p['err_perf']} | {p['err_vs_fp32_perf']} | {p['err_ragged'] or '—'} "
              f"| {p['reference']} |")


if __name__ == "__main__":
    main()
