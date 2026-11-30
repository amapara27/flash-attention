"""This kernel vs PyTorch SDPA (FlashAttention-2) at the attention shapes of real models, fp16.

The ladder workloads (1 or 4 heads, batch 1) are small next to a real model. These are shapes from two common model
sizes, causal (decoder self-attention) and not:

    GPT-2 small    12 heads, d = 64,  batch 8,  N = 1024 and 2048
    Llama-2 7B     32 heads, d = 128, batch 2 at N = 2048, batch 1 at N = 4096

Same method as compare_sdpa.py (imported from it): every compiled tile of ours timed and the best kept, then ours and
SDPA alternate for 3 rounds x median of 30 launches with the order flipped each round; both outputs checked against
an fp64 reference from the same fp16 inputs.

usage: ../.venv/bin/python model_shapes.py       -> results/model_shapes.csv
"""
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import fa2
from compare_sdpa import ROUNDS, reference, timed

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "model_shapes.csv"
SHAPES = [   # (model, B, H, D, N)
    ("GPT-2 small", 8, 12, 64, 1024),
    ("GPT-2 small", 8, 12, 64, 2048),
    ("Llama-2 7B", 2, 32, 128, 2048),
    ("Llama-2 7B", 1, 32, 128, 4096),
]


def main():
    rows = []
    for model, B, H, D, N in SHAPES:
        for causal in (True, False):
            g = torch.Generator(device="cuda").manual_seed(B * N + H + D)
            q, k, v = (torch.randn(B, N, H, D, device="cuda", dtype=torch.float16, generator=g) for _ in range(3))
            qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))
            tile_ms = {t: timed(lambda t=t: fa2.flash_attn_func(q, k, v, causal=causal, tile=t)) for t in fa2.tiles(D)}
            tile = min(tile_ms, key=tile_ms.get)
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
            r = dict(model=model, B=B, H=H, D=D, N=N, causal=int(causal), tile=f"{tile[0]}x{tile[1]}",
                     ours_ms=f"{mo:.4f}", sdpa_ms=f"{ms:.4f}", sdpa_over_ours=f"{ms / mo:.3f}",
                     ours_tflops=f"{flops / mo / 1e9:.2f}", sdpa_tflops=f"{flops / ms / 1e9:.2f}",
                     ours_err=f"{e_ours:.2e}", sdpa_err=f"{e_sdpa:.2e}")
            rows.append(r)
            print(f"{model:12s} B={B} H={H:2d} d={D:3d} N={N:5d} causal={int(causal)}  ours {mo:8.3f} ms ({r['tile']}) "
                  f"{r['ours_tflops']:>6s} TF  sdpa {ms:8.3f} ms {r['sdpa_tflops']:>6s} TF  sdpa/ours {ms / mo:5.2f}  "
                  f"err {e_ours:.1e} / {e_sdpa:.1e}", flush=True)
            del q, k, v, qt, kt, vt, ref
            torch.cuda.empty_cache()
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
