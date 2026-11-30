"""Reference points on the same workloads as the ladder: PyTorch SDPA forced onto its FlashAttention-2 backend, and
naive PyTorch attention (QK^T, mask, softmax, PV - materialises the N x N matrix).

Same inputs as the harness ([B, N, H, D] fp16; SDPA wants [B, H, N, D], so we pass a transposed view - the flash
backend only needs the head dim contiguous). Times with cudaEvents, 3 warmup + median of 50, boost clocks.
Note SDPA writes fp16 O while the ladder kernels write fp32 O (2x the output bytes; small next to the K/V traffic).

usage: ../.venv/bin/python sdpa_baseline.py        -> results/sdpa.csv
"""
import csv

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

WORKLOADS = {"A0": ("single_4096", False), "A": ("single_4096", True), "B": ("batch4_4096", True)}


def load(fixture, name, shape):
    return torch.from_numpy(np.fromfile(f"fixtures/{fixture}/{name}.f32", dtype=np.float32)).view(shape)


def bench(run):
    for _ in range(3):
        o = run()
    times = []
    for _ in range(50):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); run(); e.record(); e.synchronize()
        times.append(s.elapsed_time(e))
    return float(np.median(times)), o


rows = []
for wl, (fixture, causal) in WORKLOADS.items():
    B, N, H, DK, DV = map(int, open(f"fixtures/{fixture}/shape.txt").read().split())
    q, k, v = [load(fixture, x, (B, N, H, DK)).cuda().half().transpose(1, 2) for x in "QKV"]
    ref = load(fixture, f"O_{'c' if causal else 'nc'}_f16in", (B, N, H, DV))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        run = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        sdpa_ms, sdpa_o = bench(run)

    def naive():
        s = (q @ k.transpose(-1, -2)) * (1.0 / DK ** 0.5)
        if causal:
            s = s.masked_fill(torch.ones(N, N, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
        return torch.softmax(s, dim=-1) @ v

    naive_ms, naive_o = bench(naive)
    flops = 4 * B * H * N * N * DK * (0.5 if causal else 1.0)
    for impl, ms, o in (("sdpa_flash", sdpa_ms, sdpa_o), ("naive_pytorch", naive_ms, naive_o)):
        err = (o.transpose(1, 2).float().cpu() - ref).abs().max().item()
        print(f"{impl},{wl},{fixture},{int(causal)},{ms:.4f} ms,{flops / ms / 1e9:.1f} TFLOPS,max_err={err:.2e}")
        rows.append(dict(impl=impl, workload=wl, fixture=fixture, causal=int(causal), wall_ms=f"{ms:.4f}",
                         tflops=f"{flops / ms / 1e9:.2f}", max_err=f"{err:.3e}"))

with open("results/sdpa.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
