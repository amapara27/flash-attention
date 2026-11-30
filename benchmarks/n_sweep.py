"""Sequence-length sweep: this kernel vs naive PyTorch attention vs SDPA's FlashAttention-2 backend.

Causal, fp16, B = 1, H = 4, d = 64 (workload B's shape) at N = 512 ... 32768, all in one process:
  - this kernel through the fa2 extension, best tile per N (every compiled tile is timed)
  - naive PyTorch: S = QK^T * scale, causal mask, softmax, P @ V - materialises N x N per head
  - SDPA forced onto its FlashAttention-2 backend
Timing: the three run in rotating order, 3 rounds x median of 20 launches each (5 warmup), median of the rounds.
Memory: total on the GPU for one call, inputs included (fp16 Q/K/V + whatever the call allocates).
Correctness: every implementation is compared with an fp64 reference computed on the GPU in row chunks (never N x N).

usage: ../.venv/bin/python n_sweep.py [N ...]       -> results/n_sweep.csv
"""
import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import fa2

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "n_sweep.csv"
B, H, D = 1, 4, 64
NS = [int(a) for a in sys.argv[1:]] or [512, 1024, 2048, 4096, 8192, 16384, 32768]
ROUNDS, ITERS, WARMUP = 3, 20, 5
torch.backends.cuda.matmul.allow_tf32 = False


def reference(q, k, v):
    """causal attention in fp64, [B, N, H, D], 1024 query rows at a time"""
    q, k, v = (x.double() for x in (q, k, v))
    N, out = q.shape[1], torch.empty_like(q)
    for h in range(H):
        for r0 in range(0, N, 1024):
            r1 = min(N, r0 + 1024)
            s = (q[0, r0:r1, h] @ k[0, :r1, h].T) / math.sqrt(D)      # keys past r1 are all masked
            s.masked_fill_(torch.arange(r1, device="cuda")[None] > torch.arange(r0, r1, device="cuda")[:, None],
                           float("-inf"))
            p = torch.softmax(s, dim=1)
            out[0, r0:r1, h] = p @ v[0, :r1, h]
    return out


def timed(fn, iters=ITERS):
    for _ in range(WARMUP):
        fn()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e))
    return sorted(ts)[len(ts) // 2]


def naive(q, k, v):   # q, k, v: [B, H, N, D]
    N = q.shape[2]
    s = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(D))
    s = s.masked_fill(torch.ones(N, N, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def sdpa(q, k, v):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def peak_mb(fn, inputs):
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return out, (torch.cuda.max_memory_allocated() - base + sum(x.numel() * x.element_size() for x in inputs)) / 2**20


def main():
    rows = []
    for N in NS:
        g = torch.Generator(device="cuda").manual_seed(1234 + N)
        q, k, v = (torch.randn(B, N, H, D, device="cuda", dtype=torch.float16, generator=g) for _ in range(3))
        qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))     # [B, H, N, D] for torch
        ref = reference(q, k, v)
        flops = 4 * B * H * N * N * D * 0.5                                    # causal: half of QK^T + P @ V

        tile_ms = {t: timed(lambda t=t: fa2.flash_attn_func(q, k, v, causal=True, tile=t)) for t in fa2.tiles(D)}
        tile = min(tile_ms, key=tile_ms.get)
        impls = {"ours": (lambda: fa2.flash_attn_func(q, k, v, causal=True, tile=tile), (q, k, v), False),
                 "sdpa_flash": (lambda: sdpa(qt, kt, vt), (qt, kt, vt), True),
                 "naive_pytorch": (lambda: naive(qt, kt, vt), (qt, kt, vt), True)}
        res = {name: {"impl": name, "N": N, "status": "ok", "times": []} for name in impls}
        for rnd in range(ROUNDS):
            order = list(impls)[rnd % 3:] + list(impls)[:rnd % 3]             # rotate who runs first
            for name in order:
                if res[name]["status"] != "ok":
                    continue
                try:
                    res[name]["times"].append(timed(impls[name][0]))
                except torch.OutOfMemoryError:
                    res[name]["status"] = "OOM"
                torch.cuda.empty_cache()
        for name, (fn, inputs, bhnd) in impls.items():
            r = res[name]
            if r["status"] == "ok":
                try:
                    o, mb = peak_mb(fn, inputs)
                    o = o.transpose(1, 2) if bhnd else o
                    r["max_err"] = f"{(o.double() - ref).abs().max().item():.3e}"
                    r["peak_mb"] = f"{mb:.1f}"
                    ms = sorted(r["times"])[len(r["times"]) // 2]
                    r["ms"], r["tflops"] = f"{ms:.4f}", f"{flops / ms / 1e9:.2f}"
                    del o
                except torch.OutOfMemoryError:
                    r["status"] = "OOM"
            r["tile"] = f"{tile[0]}x{tile[1]}" if name == "ours" else ""
            rows.append(r)
            print(f"N={N:6d} {name:14s} {r['status']:4s} {r.get('ms', ''):>9s} ms {r.get('peak_mb', ''):>9s} MB "
                  f"{r.get('tflops', ''):>6s} TFLOPS err={r.get('max_err', '')} {r['tile']}", flush=True)
            torch.cuda.empty_cache()
        del q, k, v, qt, kt, vt, ref
        torch.cuda.empty_cache()

    fields = ["N", "impl", "status", "ms", "tflops", "peak_mb", "max_err", "tile"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
