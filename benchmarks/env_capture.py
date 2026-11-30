"""Record the environment a benchmark run used -> results/env.json

GPU, driver, CUDA, PyTorch, the git commit (and whether the tree was dirty), a SHA-256 of every benchmark binary and
of the fa2 extension, and - if results/telemetry.csv exists (written by run_all.sh while it runs) - the SM clock,
temperature and throttle-reason range seen during the run. A result is only comparable with another one from the
same commit, binaries and clock behaviour.

usage: python env_capture.py [--clock-lock <status>]
"""
import csv
import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "env.json"


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def telemetry():
    path = ROOT / "results" / "telemetry.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f, skipinitialspace=True)]
    num = lambda r, k: float(r[k].split()[0]) if r.get(k) and r[k].split()[0].replace(".", "").isdigit() else None
    clk = sorted(c for c in (num(r, "clocks.current.sm [MHz]") for r in rows) if c and c > 500)   # skip idle
    tmp = [t for t in (num(r, "temperature.gpu") for r in rows) if t is not None]
    reasons = sorted({r.get("clocks_event_reasons.active", "") for r in rows} - {""})
    if not clk:
        return {"samples": len(rows)}
    pct = lambda p: clk[min(len(clk) - 1, int(p * len(clk)))]
    return {"samples": len(rows), "busy_samples": len(clk), "sm_clock_mhz": {"min": clk[0], "p5": pct(0.05),
            "median": pct(0.5), "p95": pct(0.95), "max": clk[-1]}, "temp_c_max": max(tmp) if tmp else None,
            "clock_event_reasons_seen": reasons}


def main():
    lock = sys.argv[sys.argv.index("--clock-lock") + 1] if "--clock-lock" in sys.argv else "not attempted"
    q = sh("nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem",
           "--format=csv,noheader").split(", ")
    try:
        import torch
        torch_info = {"version": torch.__version__, "cuda": torch.version.cuda}
    except ImportError:
        torch_info = None
    try:
        import fa2
        ext = Path(fa2._C.__file__)
        ext_info = {"path": str(ext.relative_to(ROOT.parent)), "sha256": sha256(ext)}
    except (ImportError, ValueError):
        ext_info = None
    repo = ROOT.parent
    env = {
        "captured": datetime.datetime.now().isoformat(timespec="seconds"),
        "gpu": dict(zip(["name", "driver", "memory", "max_sm_clock", "max_mem_clock"], q)),
        "nvcc": sh("nvcc", "--version").splitlines()[-1] if sh("nvcc", "--version") else "",
        "torch": torch_info,
        "os": platform.platform(),
        "git": {"commit": sh("git", "-C", str(repo), "rev-parse", "HEAD"),
                "dirty": bool(sh("git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"))},
        "clock_lock": lock,
        "ncu_clocks": "locked to base by ncu --clock-control base (all ncu_ms numbers)",
        "binaries": {p.name: sha256(p) for p in sorted((ROOT / "bin").glob("bench_s*")) if p.is_file()},
        "fa2_extension": ext_info,
        "telemetry": telemetry(),
    }
    OUT.write_text(json.dumps(env, indent=2) + "\n")
    print(f"-> {OUT}  (commit {env['git']['commit'][:7]}{', dirty' if env['git']['dirty'] else ''})")


if __name__ == "__main__":
    main()
