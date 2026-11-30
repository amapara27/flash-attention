"""This kernel (fa2 extension) vs PyTorch SDPA's FlashAttention-2 backend, same process, same tensors.

Grid: head dim 32 / 64 / 128 x fp16 / bf16 x causal / full x N = 1024 / 4096, at B = 1, H = 8.
For each config: every compiled tile of ours is timed and the best kept; then ours and SDPA alternate, 3 rounds x
median of 30 launches (5 warmup), with the order flipped every round; the median of the rounds is reported.
Both outputs are checked against an fp64 reference from the same 16-bit inputs.
Also prints the best tile per head dim, which is what fa2.DEFAULT_TILE is set from.

usage: ../.venv/bin/python compare_sdpa.py       -> results/sdpa_compare.csv
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import fa2

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "sdpa_compare.csv"
B, H = 1, 8
ROUNDS, ITERS, WARMUP = 3, 30, 5
torch.backends.cuda.matmul.allow_tf32 = False


def timed(fn):
    for _ in range(WARMUP):
        fn()
    ts = []
    for _ in range(ITERS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e))
    return sorted(ts)[len(ts) // 2]


def reference(q, k, v, causal):
    """fp64 attention on [B, N, H, D], one head and 1024 query rows at a time"""
    q, k, v = (x.double() for x in (q, k, v))
    N, D = q.shape[1], q.shape[3]
    out = torch.empty_like(q)
    for b in range(q.shape[0]):
        for h in range(q.shape[2]):
            for r0 in range(0, N, 1024):
                r1 = min(N, r0 + 1024)
                kend = r1 if causal else N
                s = (q[b, r0:r1, h] @ k[b, :kend, h].T) / math.sqrt(D)
                if causal:
                    s.masked_fill_(torch.arange(kend, device="cuda")[None] > torch.arange(r0, r1, device="cuda")[:, None],
                                   float("-inf"))
                out[b, r0:r1, h] = torch.softmax(s, dim=1) @ v[b, :kend, h]
    return out


def main():
    rows, slowdown = [], {d: defaultdict(list) for d in (32, 64, 128)}   # log(tile time / best tile time)
    for D in (32, 64, 128):
        for dtype, dname in ((torch.float16, "fp16"), (torch.bfloat16, "bf16")):
            for causal in (False, True):
                for N in (1024, 4096):
                    g = torch.Generator(device="cuda").manual_seed(N + D)
                    q, k, v = (torch.randn(B, N, H, D, device="cuda", dtype=dtype, generator=g) for _ in range(3))
                    qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))
                    tile_ms = {t: timed(lambda t=t: fa2.flash_attn_func(q, k, v, causal=causal, tile=t))
                               for t in fa2.tiles(D)}
                    tile = min(tile_ms, key=tile_ms.get)
                    for t, ms_t in tile_ms.items():
                        slowdown[D][t].append(math.log(ms_t / tile_ms[tile]))
                    ours = lambda: fa2.flash_attn_func(q, k, v, causal=causal, tile=tile)

                    def sdpa():
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                            return F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal)

                    t_ours, t_sdpa = [], []
                    for rnd in range(ROUNDS):
                        pair = [(ours, t_ours), (sdpa, t_sdpa)]
                        for fn, acc in (pair if rnd % 2 == 0 else pair[::-1]):
                            acc.append(timed(fn))
                    ref = reference(q, k, v, causal)
                    e_ours = (ours().double() - ref).abs().max().item()
                    e_sdpa = (sdpa().transpose(1, 2).double() - ref).abs().max().item()
                    mo, ms = sorted(t_ours)[1], sorted(t_sdpa)[1]
                    flops = 4 * B * H * N * N * D * (0.5 if causal else 1.0)
                    r = dict(D=D, dtype=dname, causal=int(causal), N=N, B=B, H=H, tile=f"{tile[0]}x{tile[1]}",
                             ours_ms=f"{mo:.4f}", sdpa_ms=f"{ms:.4f}", sdpa_over_ours=f"{ms / mo:.3f}",
                             ours_tflops=f"{flops / mo / 1e9:.2f}", sdpa_tflops=f"{flops / ms / 1e9:.2f}",
                             ours_err=f"{e_ours:.2e}", sdpa_err=f"{e_sdpa:.2e}")
                    rows.append(r)
                    print(f"d={D:3d} {dname} causal={int(causal)} N={N:5d}  ours {mo:7.3f} ms ({r['tile']})  "
                          f"sdpa {ms:7.3f} ms  sdpa/ours {ms / mo:5.2f}  err {e_ours:.1e} / {e_sdpa:.1e}", flush=True)
                    del q, k, v, qt, kt, vt, ref
                    torch.cuda.empty_cache()
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}")
    # the tile with the smallest geometric-mean slowdown over every config is the default for that head dim
    best = {d: min(sl, key=lambda t: sum(sl[t]) / len(sl[t])) for d, sl in slowdown.items()}
    print("default tile per head dim (geometric-mean best, for fa2.DEFAULT_TILE):", best)
    for d, sl in slowdown.items():
        print(f"  d={d}: " + ", ".join(f"{t[0]}x{t[1]} +{100 * (math.exp(sum(v) / len(v)) - 1):.0f}%"
                                         for t, v in sorted(sl.items(), key=lambda kv: sum(kv[1]))))


if __name__ == "__main__":
    main()
