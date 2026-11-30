"""Correctness tests for the fa2 extension (kernels/fa2.cuh through python/).

Every case is checked against an fp64 reference computed from the *same 16-bit inputs*, so input rounding isn't
counted as error. The tolerance is derived, not guessed (the same rule as benchmarks/run_gate.py):

    tol = max(1e-4, 2 x |O_p16 - O_ref|_max)  +  half an ulp of the output dtype x max|O_ref|

where O_p16 is the reference with P also rounded to the input dtype before P @ V (what the tensor-core P @ V does),
and the last term is the rounding of the 16-bit output.

run: make test   (or: .venv/bin/python -m pytest tests -q)
"""
import math

import pytest
import torch
import torch.nn.functional as F

fa2 = pytest.importorskip("fa2")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

DTYPES = [torch.float16, torch.bfloat16]
HALF_ULP = {torch.float16: 2.0 ** -11, torch.bfloat16: 2.0 ** -8}
SHAPES = [   # (B, N, H): single row, ragged tiles, batched, one full tile, long
    (1, 1, 1), (1, 17, 1), (2, 333, 3), (1, 1024, 4), (3, 129, 2), (1, 2048, 2),
]


def reference(q, k, v, causal, scale, round_p=None):
    """fp64 attention on [B, N, H, D]; round_p rounds unnormalised P to that dtype before P @ V"""
    q, k, v = (x.double().transpose(1, 2) for x in (q, k, v))
    s = (q @ k.transpose(-1, -2)) * scale
    if causal:
        n = s.shape[-1]
        s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device=s.device).triu(1), float("-inf"))
    p = torch.exp(s - s.amax(-1, keepdim=True))
    pv = p.to(round_p).double() if round_p is not None else p
    return ((pv @ v) / p.sum(-1, keepdim=True)).transpose(1, 2)


def tolerance(q, k, v, causal, scale, ref):
    p_cost = (reference(q, k, v, causal, scale, round_p=q.dtype) - ref).abs().max().item()
    return max(1e-4, 2 * p_cost) + HALF_ULP[q.dtype] * ref.abs().max().item()


def inputs(B, N, H, D, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(B, N, H, D, device="cuda", dtype=dtype, generator=g) for _ in range(3)]


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("D", [32, 64, 128])
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "B{}N{}H{}".format(*s))
def test_matches_fp64_reference(shape, causal, D, dtype):
    B, N, H = shape
    q, k, v = inputs(B, N, H, D, dtype)
    scale = 1.0 / math.sqrt(D)
    ref = reference(q, k, v, causal, scale)
    tol = tolerance(q, k, v, causal, scale, ref)
    for tile in fa2.tiles(D):   # every compiled tile must agree, not just the default
        o = fa2.flash_attn_func(q, k, v, causal=causal, tile=tile)
        assert o.dtype == dtype and o.shape == q.shape
        err = (o.double() - ref).abs().max().item()
        assert err <= tol, f"tile {tile}: max err {err:.3e} > tol {tol:.3e}"


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16"])
def test_rescale_path(dtype):
    """boost a few key rows x25 so the running max moves mid-sequence and corr != 1 is exercised"""
    q, k, v = inputs(2, 700, 2, 64, dtype, seed=1)
    k[:, 300:305] *= 25
    scale = 1.0 / 8
    for causal in (False, True):
        ref = reference(q, k, v, causal, scale)
        err = (fa2.flash_attn_func(q, k, v, causal=causal).double() - ref).abs().max().item()
        assert err <= tolerance(q, k, v, causal, scale, ref)


def test_custom_softmax_scale():
    q, k, v = inputs(1, 257, 2, 64, torch.float16, seed=2)
    for scale in (0.05, 0.3):
        ref = reference(q, k, v, True, scale)
        err = (fa2.flash_attn_func(q, k, v, causal=True, softmax_scale=scale).double() - ref).abs().max().item()
        assert err <= tolerance(q, k, v, True, scale, ref)


def test_matches_pytorch_sdpa():
    """same API semantics as F.scaled_dot_product_attention (which wants [B, H, N, D])"""
    q, k, v = inputs(2, 512, 4, 64, torch.float16, seed=3)
    for causal in (False, True):
        o = fa2.flash_attn_func(q, k, v, causal=causal)
        s = F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v)), is_causal=causal).transpose(1, 2)
        assert (o.float() - s.float()).abs().max().item() < 5e-3


def test_non_contiguous_inputs():
    q, k, v = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in inputs(1, 300, 3, 64, torch.float16, seed=4))
    assert not q.is_contiguous()
    ref = reference(q, k, v, True, 1 / 8)
    err = (fa2.flash_attn_func(q, k, v, causal=True).double() - ref).abs().max().item()
    assert err <= tolerance(q, k, v, True, 1 / 8, ref)


def test_deterministic():
    q, k, v = inputs(2, 1000, 2, 64, torch.bfloat16, seed=5)
    a = fa2.flash_attn_func(q, k, v, causal=True)
    b = fa2.flash_attn_func(q, k, v, causal=True)
    assert torch.equal(a, b)


def test_empty_sequence():
    q, k, v = inputs(1, 0, 2, 64, torch.float16)
    assert fa2.flash_attn_func(q, k, v).shape == (1, 0, 2, 64)


@pytest.mark.parametrize("bad", ["dtype", "head_dim", "shape", "cpu", "tile"])
def test_rejects_bad_inputs(bad):
    q, k, v = inputs(1, 64, 2, 64, torch.float16)
    kw = {}
    if bad == "dtype":
        q, k, v = (x.float() for x in (q, k, v))
    elif bad == "head_dim":
        q, k, v = (torch.randn(1, 64, 2, 48, device="cuda", dtype=torch.float16) for _ in range(3))
    elif bad == "shape":
        k = k[:, :32]
    elif bad == "cpu":
        q, k, v = (x.cpu() for x in (q, k, v))
    elif bad == "tile":
        kw = dict(tile=(48, 16))
    with pytest.raises(RuntimeError):
        fa2.flash_attn_func(q, k, v, **kw)
