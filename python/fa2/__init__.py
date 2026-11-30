"""FlashAttention-2 forward on tensor cores (mma.sync), for Ampere and newer.

    import fa2
    o = fa2.flash_attn_func(q, k, v, causal=True)      # q, k, v: [B, N, H, D] fp16 / bf16 CUDA tensors

Same layout and argument names as the official flash_attn.flash_attn_func (forward only, no dropout, no GQA).
Head dims 32, 64 and 128; any B, N, H. Output has the input dtype.
"""
import math

import torch

from . import _C

__all__ = ["flash_attn_func", "tiles", "DEFAULT_TILE"]

# default (B_r, B_c) per head dim: smallest geometric-mean slowdown across benchmarks/compare_sdpa.py (RTX 3060 Ti)
DEFAULT_TILE = {32: (64, 64), 64: (64, 32), 128: (64, 16)}


def tiles(head_dim):
    """compiled (B_r, B_c) tiles that fit in 48 KB of shared memory for this head dim"""
    return [tuple(t) for t in _C.tiles(head_dim)]


def flash_attn_func(q, k, v, causal=False, softmax_scale=None, tile=None):
    """softmax(q k^T * softmax_scale) v, with an optional causal mask. Inputs [B, N, H, D]."""
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])
    br, bc = tile if tile is not None else DEFAULT_TILE.get(q.shape[-1], (64, 32))
    return _C.forward(q, k, v, bool(causal), float(softmax_scale), int(br), int(bc))
