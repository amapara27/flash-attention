"""Sequence-length sweep: the final kernel vs naive PyTorch attention vs SDPA's FlashAttention-2 backend.

Causal, B = 1, H = 4, d = 64 (workload B's shape) at N = 512 ... 32768. For each N:
  1. fixtures/nsweep_<N>/: random Q/K/V (fixed seed) and references computed on the GPU in fp64, one 1024-row
     chunk at a time (never N x N in memory): O_c_f32in, O_c_f16in (inputs rounded to fp16) and O_c_f16in_p16
     (P rounded to fp16 too, which sets the stage 10+ tolerance exactly as run_gate.py does)
  2. the final kernel (bin/bench_s11): every tile timed (--mode time, median of 50), best tile then checked
  3. naive PyTorch (fp16): S = QK^T * scale, causal mask, softmax, P @ V - materialises N x N per head
  4. SDPA forced onto its FlashAttention-2 backend
Peak memory is the total on the GPU for one call, inputs included: for 3-4, the fp16 Q/K/V plus
torch.cuda.max_memory_allocated during the call; for the kernel, what bench allocates (fp16 Q/K/V + fp32 O, nothing else). Boost clocks, no profiler.

usage: ../.venv/bin/python n_sweep.py [N ...]       -> results/n_sweep.csv
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from matrix import TILES

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "n_sweep.csv"
B, H, D = 1, 4, 64
NS = [int(a) for a in sys.argv[1:]] or [512, 1024, 2048, 4096, 8192, 16384, 32768]
BIN = ROOT / "bin" / "bench_s11"
torch.backends.cuda.matmul.allow_tf32 = False


def make_fixture(N):
    fx = ROOT / "fixtures" / f"nsweep_{N}"
    fx.mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(1234 + N)
    Q, K, V = (g.standard_normal((B, N, H, D), dtype=np.float32) for _ in range(3))
    for name, arr in (("Q", Q), ("K", K), ("V", V)):
        arr.tofile(fx / f"{name}.f32")
    (fx / "shape.txt").write_text(f"{B} {N} {H} {D} {D}\n")
    for tag, f16, p16 in (("O_c_f32in", False, False), ("O_c_f16in", True, False), ("O_c_f16in_p16", True, True)):
        path = fx / f"{tag}.f32"
        if not path.exists():
            reference(Q, K, V, f16, p16).tofile(path)
    return fx


def reference(Q, K, V, f16, p16):
    """causal attention in fp64 on the GPU, row chunks of 1024 -> [B, N, H, D] fp32"""
    t = lambda a: torch.from_numpy(a).cuda()
    q, k, v = (t(a).double() for a in (Q, K, V))
    if f16:
        q, k, v = (x.half().double() for x in (q, k, v))
    N = q.shape[1]
    out = torch.empty_like(q)
    scale = 1.0 / D ** 0.5
    for h in range(H):
        kh, vh = k[0, :, h], v[0, :, h]
        for r0 in range(0, N, 1024):
            r1 = min(N, r0 + 1024)
            s = (q[0, r0:r1, h] @ kh[:r1].T) * scale                      # keys past r1 are all masked
            rows = torch.arange(r0, r1, device="cuda")[:, None]
            s.masked_fill_(torch.arange(r1, device="cuda")[None, :] > rows, float("-inf"))
            p = torch.exp(s - s.max(dim=1, keepdim=True).values)
            pv = p.half().double() if p16 else p
            out[0, r0:r1, h] = (pv @ vh[:r1]) / p.sum(dim=1, keepdim=True)
    return out.float().cpu().numpy()


def bench(fx, br, bc, mode, tol=1e-4):
    p = subprocess.run([str(BIN), "--fixture", str(fx), "--causal", "1", "--br", str(br), "--bc", str(bc),
                        "--mode", mode, "--tol", f"{tol:.3e}"], cwd=ROOT, capture_output=True, text=True)
    f = (p.stdout.strip().splitlines() or [""])[-1].split(",")
    return f if len(f) > 10 else None


def time_torch(fn, reps=20):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts))


def naive(q, k, v):
    N = q.shape[2]
    s = (q @ k.transpose(-1, -2)) * (1.0 / D ** 0.5)
    s = s.masked_fill(torch.ones(N, N, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def torch_impl(name, fn, q, k, v, ref):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    try:
        ms = time_torch(lambda: fn(q, k, v))
        o = fn(q, k, v)
        inputs = sum(x.numel() * x.element_size() for x in (q, k, v))
        peak = (torch.cuda.max_memory_allocated() - base + inputs) / 2**20
        err = (o.transpose(1, 2).float().cpu() - ref).abs().max().item()
        return dict(impl=name, ms=f"{ms:.4f}", peak_mb=f"{peak:.1f}", status="ok", max_err=f"{err:.3e}")
    except torch.OutOfMemoryError:
        return dict(impl=name, ms="", peak_mb="", status="OOM", max_err="")
    finally:
        torch.cuda.empty_cache()


def main():
    rows = []
    for N in NS:
        fx = make_fixture(N)
        flops = 4 * B * H * N * N * D * 0.5                                  # causal: half of QK^T + PV
        tag = lambda r: {**r, "N": N, "tflops": f"{flops / float(r['ms']) / 1e9:.2f}" if r.get("ms") else ""}

        # final kernel: best tile by wall time, then a correctness check at that tile
        times = {}
        for br, bc in TILES:
            f = bench(fx, br, bc, "time", tol=1.0)
            if f and f[11]:
                times[(br, bc)] = float(f[11])
        (br, bc), ms = min(times.items(), key=lambda kv: kv[1])
        a = np.fromfile(fx / "O_c_f16in.f32", dtype=np.float32)
        b = np.fromfile(fx / "O_c_f16in_p16.f32", dtype=np.float32)
        tol = max(1e-4, 2 * float(np.abs(a - b).max()))
        f = bench(fx, br, bc, "check", tol=tol)
        kernel_mb = (3 * B * N * H * D * 2 + B * N * H * D * 4) / 2**20
        rows.append(tag(dict(impl="ours_stage11", ms=f"{ms:.4f}", peak_mb=f"{kernel_mb:.1f}",
                             status=f[10] if f else "CRASH", max_err=f[8] if f else "", tile=f"{br}x{bc}",
                             tol=f"{tol:.3e}")))

        ref = torch.from_numpy(np.fromfile(fx / "O_c_f16in.f32", dtype=np.float32)).view(B, N, H, D)
        load = lambda n: torch.from_numpy(np.fromfile(fx / f"{n}.f32", dtype=np.float32)).view(B, N, H, D)
        q, k, v = (load(n).cuda().half().transpose(1, 2).contiguous() for n in "QKV")
        rows.append(tag(torch_impl("naive_pytorch", naive, q, k, v, ref)))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            rows.append(tag(torch_impl("sdpa_flash", lambda q, k, v: F.scaled_dot_product_attention(
                q, k, v, is_causal=True), q, k, v, ref)))
        del q, k, v
        for r in rows[-3:]:
            print(f"N={N:6d} {r['impl']:14s} {r['status']:5s} {r['ms']:>9s} ms {r['peak_mb']:>9s} MB "
                  f"{r['tflops']:>6s} TFLOPS err={r['max_err']} {r.get('tile', '')}", flush=True)

    fields = ["N", "impl", "status", "ms", "tflops", "peak_mb", "max_err", "tol", "tile"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
