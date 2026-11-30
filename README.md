# FlashAttention-2: Forward Kernel from Scratch

![CUDA](https://img.shields.io/badge/CUDA-C%2B%2B-76B900?logo=nvidia&logoColor=white)
![PTX](https://img.shields.io/badge/PTX-mma.sync-76B900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-extension%20%2B%20verification-EE4C2C?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX%203060%20Ti%20(Ampere%2C%20CC%208.6)-blue)
[![build](https://github.com/amapara27/flash-attention/actions/workflows/build.yml/badge.svg)](https://github.com/amapara27/flash-attention/actions/workflows/build.yml)

The FlashAttention-2 forward pass, written from scratch in CUDA for consumer Ampere (RTX 3060 Ti, 8 GB). Both matmuls
run on tensor cores through hand-written `mma.sync` PTX, the softmax runs on the accumulator registers, and the
N × N score matrix never leaves the chip. No cuBLAS, cuDNN or CUTLASS. Every stage of the optimisation is kept,
verified against fp64 references and profiled with Nsight Compute.

**Contents**
1. [Results](#1-results)
2. [Attention and FlashAttention](#2-attention-and-flashattention)
3. [How this kernel works](#3-how-this-kernel-works)
4. [The process](#4-the-process)
5. [Correctness](#5-correctness)
6. [Use it](#6-use-it)
7. [Quick start](#7-quick-start)
8. [Repository layout](#8-repository-layout)
9. [What's next](#9-whats-next)
10. [References](#10-references)

---

## 1. Results

Causal attention, fp16, d = 64, RTX 3060 Ti, all in one process with the order rotated between rounds
(`benchmarks/n_sweep.py`):

| N = 4096, B = 1, H = 4 | time | TFLOPS | GPU memory | max error vs fp64 |
|---|---:|---:|---:|---:|
| Naive PyTorch (materialises S) | 4.35 ms | 2.0 | 278 MB | 1.3e-3 |
| **This kernel** | **0.72 ms** | **12.0** | **8 MB** | **8.5e-4** |
| PyTorch SDPA, FlashAttention-2 backend | 0.40 ms | 21.6 | 8 MB | 8.5e-4 |

- **6× faster than naive attention, with 35× less memory.** Naive attention runs out of the 8 GB as N grows; this
  kernel only ever holds Q, K, V and O (`benchmarks/charts/nscaling_*.png`).
- **The same accuracy as PyTorch's FlashAttention-2**, against the same fp64 reference.
- **Slower than PyTorch's FlashAttention-2: 0.46–0.98× its speed** across head dims, dtypes and lengths
  (`benchmarks/compare_sdpa.py`). The gap is shared-memory bank conflicts in the fragment loads, which `ldmatrix` and
  swizzled layouts remove ([what's next](#9-whats-next)).
- **10.7× faster than the first causal kernel** on one head through stage 9 (8.82 → 0.82 ms); stages 10–11 are being
  re-profiled.

Charts for the progression, stall breakdown, tile sweep and sequence-length scaling are in
[`benchmarks/charts/`](benchmarks/charts); full write-ups in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

## 2. Attention and FlashAttention

### Attention

For one head, with Q, K and V each N × d:

$$
S = \frac{QK^\top}{\sqrt{d}}, \qquad P = \mathrm{softmax}_{\text{row}}(S), \qquad O = PV
$$

S and P are N × N: at N = 4096 that's 64 MB per head in fp32, written to DRAM and read back, for very little math.
*Prefill* means attention over a full sequence at once, as when a model processes a prompt; single-token decode is a
different, latency-bound problem and isn't covered here.

### FlashAttention: never materialise S

FlashAttention tiles Q, K and V so a block of S lives on-chip for a moment, is folded into O and discarded. That works
because softmax can be computed one tile of columns at a time (**online softmax**): each row keeps a running max $m$,
a running sum $\ell$ and an unnormalised $O_{acc}$, and on every K/V tile

$$
\begin{aligned}
m_{\text{new}} &= \max\big(m,\ \mathrm{rowmax}(S_j)\big) \\
\ell &\leftarrow e^{\,m - m_{\text{new}}}\,\ell + \textstyle\sum_k e^{\,S_{jk} - m_{\text{new}}} \\
O_{acc} &\leftarrow e^{\,m - m_{\text{new}}}\,O_{acc} + e^{\,S_j - m_{\text{new}}}\,V_j
\end{aligned}
\qquad\qquad O = O_{acc} / \ell
$$

The factor $e^{\,m - m_{\text{new}}}$ re-bases every earlier term onto the new max in one multiply
([`reference/flash_attention.py`](reference/flash_attention.py)).

### FlashAttention-2

FlashAttention-2 keeps the recurrence and changes the work split: each warp owns a set of query rows and streams
all of K/V past them ("split-Q"), so warps never combine partial results, and the divide by $\ell$ happens once at the
end.

## 3. How this kernel works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/dataflow_dark.svg">
  <img alt="Q, K and V come from global memory into shared memory (K and V via cp.async), fragments feed mma.sync for S = QKᵀ on tensor cores, the online softmax runs in registers, a second mma.sync computes O += P·V with P straight from registers, the loop repeats for the next K/V tile, and O is divided by ℓ and written to global memory once." src="docs/diagrams/dataflow_light.svg">
</picture>

- **`mma.sync.m16n8k16`, not WMMA.** Its register layout is documented: lane `L` owns rows `L/4` and `L/4 + 8`,
  columns `2(L%4)` and `+1`. So the masking, the row max (two `__shfl_xor_sync` steps inside a quad) and the
  exponentials run on the accumulators directly.
- **P never moves.** The accumulator layout of two adjacent 16×8 S tiles is exactly the A-operand layout of one 16×16
  P slice, so P is packed to fp16 in place and fed to the second `mma.sync`.
- **`cp.async` double buffering.** Tile i+1 loads while tile i computes, and causal blocks stop at the diagonal, so
  masked tiles are never loaded.
- **ℓ stays a per-lane partial sum** until one reduction in the epilogue; every lane in a quad applies the same
  rescale, so the partials stay consistent.

[`learning/mma_layout.cu`](learning/mma_layout.cu) pins the fragment layout down against a CPU reference before the
kernel uses it.

## 4. The process

### Method

No kernel was written before a reference existed, and no optimisation was kept before it passed the gate and was
profiled:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/verification_dark.svg">
  <img alt="PyTorch reference, checked against SDPA, produces fixtures and per-tile traces; fp64 CPU references feed the correctness gate, which runs every stage and tile; on PASS the config is profiled with 69 Nsight Compute metrics and summarised into results and charts; on FAIL the traces are diffed to find the bad tile." src="docs/diagrams/verification_light.svg">
</picture>

1. **Reference first.** The PyTorch tiled reference is verified against a manual attention *and* PyTorch SDPA before
   any CUDA exists. It can emit `(m, ℓ, O_acc, corr, rowsum)` per tile, so a kernel mismatch points at one iteration.
2. **Grow the scale.** 8 × 4 × 6 (checkable by hand) → N = 517 (ragged tiles, d_k ≠ d_v) → 4096 → batched multi-head.
3. **Separate rounding from bugs.** fp16 stages compare against a reference built from the *same fp16-rounded inputs*.
   From stage 10, P is also rounded to fp16 for the second `mma.sync` (as in FA2); that alone costs up to 2.8e-4, and
   the tolerance is twice the measured cost, per fixture, rather than a guess.
4. **Profile with a fixed method.** Clocks locked to base, caches flushed, the same 69 Nsight Compute metrics for every
   configuration, the median of 5 launches, and every claim cross-checked against the SASS.

### The ladder

Each stage fixed what the previous profile pointed at. Every stage is kept as the exact code that was benchmarked
([`stages/`](stages)), so `diff stages/04_multihead/kernel.cuh stages/05_s_registers/kernel.cuh` shows one
optimisation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/ladder_dark.svg">
  <img alt="The stages in order with their best times: 1 tiled 3.42 ms non-causal, 2 causal mask 8.82 ms (slower), 3 tile skipping 7.39 ms, 4 multi-head 18.20 ms on 4 heads, 5 S in registers 4.55 ms (4.00×), 6 warp partitioning 5.26 ms (slower), 7 fp16 storage 3.80 ms, 8 double buffering 2.74 ms, 9 WMMA QKᵀ 2.66 ms, 10 mma.sync (both matmuls on tensor cores), 11 skip-aware prefetch (the final FA2 kernel), then 12 ldmatrix and 13 swizzled shared memory as work in progress." src="docs/diagrams/ladder_light.svg">
</picture>

| # | Stage | What changed | 1 head | 4 heads | What the profiler said |
|---|---|---|---:|---:|---|
| 1 | Tiled | Online softmax, one thread per row, fp32 | 3.42¹ | — | 8% occupancy, `S[]` in local memory |
| 2 | Causal mask | Per-element mask, NaN-safe | 8.82 | — | 2.6× slower, not from the mask: Q re-read per key |
| 3 | Tile skipping | Skip tiles above the diagonal | 7.39 | — | Half the work, 0% faster: the last block needs every tile |
| 4 | Multi-head | Grid over `[B, N, H, D]` | 7.64 | 18.20 | 14.1 of 20.4 cycles/inst waiting on shared memory |
| 5 | S in registers | Compile-time bounds, full unroll | 3.05 | 4.55 | **4×**; unrolling also put Q back in registers |
| 6 | Warp partitioning | Two threads per row | 2.70 | 5.26 | Occupancy doubled, slower: 2-way bank conflicts |
| 7 | fp16 storage | `__half` Q/K/V, fp32 math, `exp2f` | 2.16 | 3.80 | Conflicts 53% → 16% (64 B half-rows) |
| 8 | Double buffering | `cp.async` K/V prefetch | 1.02 | 2.74 | Long-scoreboard stalls −96% |
| 9 | WMMA | `QKᵀ` on tensor cores | 0.82 | 2.66 | 3%: P·V still scalar, S round-trips smem |
| 10 | mma.sync | Both matmuls on `mma.sync`, S / P in registers | ² | ² | |
| 11 | Skip-aware prefetch | Masked tiles never loaded | ² | ² | |

ms, Nsight Compute duration with clocks locked to base, causal, N = 4096, d = 64, best tile per stage.
¹ non-causal. ² being re-profiled with the rest of the ladder. Commits and details per stage:
[`stages/README.md`](stages/README.md).

<details>
<summary>What the profiling showed, in more detail</summary>

- **It's never memory-bound.** Peak DRAM utilisation across all profiled configurations is under 3%. FlashAttention
  removes the HBM bottleneck by design, so every bottleneck here is on-chip: bank conflicts, latency, issue rate.
- **The causal mask cost 2.6×, and the mask wasn't why.** The causal build got 94 registers instead of 156, so nvcc
  re-read each thread's Q row from shared memory for every key: 512 extra loads per warp per tile, 8-way conflicted.
- **Halving the work saved 0%.** At 128×32 there are 32 blocks on 38 SMs and the last block needs every tile.
- **The biggest win (4×) was mostly a side effect.** Compile-time bounds moved `S` out of local memory, and full
  unrolling brought Q back into registers. Shared-memory stalls fell 12.9 cycles/inst; local-memory stalls 0.9.
- **Doubling occupancy made it slower.** Two threads per row put their reads 128 B apart, one lap of the banks.
- **fp16 helped through the bank layout, not bandwidth.** 64 B half-rows land 16 banks apart.
- **Double buffering hid global latency almost completely.** Long-scoreboard stalls −96%, issue-slot use 81%.
- **Tensor cores halved the FMAs and bought 3%** in stage 9, because P·V stayed scalar and S round-tripped through
  shared memory. Stage 10 removes both.
- **Profiling caught a race.** The first WMMA kernel was wrong whenever a block had more than one warp;
  `compute-sanitizer --tool racecheck` confirmed a missing end-of-loop barrier.

</details>

## 5. Correctness

Every stage × workload × tile is checked against fp64 CPU references (370 checks, all passing), and the library is
tested across every head dim, dtype, tile and shape against fp64 references from the same 16-bit inputs (84 cases).

- **Adversarial cases.** Key rows scaled ×25 so the running max moves mid-sequence; ragged N with d_k ≠ d_v; batched,
  multi-head; fully masked rows.
- **The same accuracy as PyTorch.** Against an fp64 reference, this kernel and SDPA's FlashAttention-2 agree to within
  rounding in every configuration (`results/sdpa_compare.csv`). bf16 is about 8× looser than fp16 for both, as its 3
  fewer mantissa bits predict.

<details>
<summary>Precision per stage</summary>

| Stages | Inputs | Max error vs its reference | vs true fp32 |
|---|---|---:|---:|
| 1–6 | fp32 | ≤ 6.0e-7 | ≤ 6.0e-7 |
| 7–9 | fp16 | ≤ 8.4e-7 | ~1.0e-3 (input rounding) |
| 10–11 | fp16, fp16 P | ≤ 2.8e-4 | ~1.0e-3 |

From `benchmarks/results/precision.csv` (`make analysis`).

</details>

## 6. Use it

```bash
make ext                     # builds kernels/fa2.cuh into the fa2 PyTorch extension (sm_86 by default)
```

```python
import torch, fa2

q, k, v = (torch.randn(2, 4096, 8, 64, device="cuda", dtype=torch.float16) for _ in range(3))
o = fa2.flash_attn_func(q, k, v, causal=True)          # [B, N, H, D] in, same shape and dtype out
```

Same layout and arguments as the official `flash_attn.flash_attn_func`: fp16 or bf16, head dim 32 / 64 / 128, any
batch, sequence length and head count, causal or not, optional `softmax_scale`. Forward only: no dropout, no
grouped-query attention, no backward pass. `fa2.tiles(d)` lists the compiled tiles; the defaults were picked by
geometric-mean speed across the comparison grid.

## 7. Quick start

```bash
make fixtures        # PyTorch test cases -> fp64 CPU references
make test            # 84 pytest cases: head dim x dtype x causal x shape, every tile
make gate            # every optimisation stage x workload x tile
make compare sweep   # this kernel vs SDPA vs naive PyTorch
make all             # everything above, plus Nsight Compute on every config and all charts (~3-4 h)
```

<details>
<summary>Requirements and measurement details</summary>

**Requirements:** an sm_80+ GPU (`TORCH_CUDA_ARCH_LIST` / `CUDA_ARCH` for others; the default is sm_86), CUDA 12.x,
Python 3 with PyTorch, NumPy and matplotlib, [uv](https://docs.astral.sh/uv/), and Nsight Compute for profiling.
Profiling needs GPU performance-counter access (under WSL2: NVIDIA Control Panel → Developer → Manage GPU Performance
Counters → all users).

**How things are measured:**
- **Profiler numbers** (the ladder): Nsight Compute, clocks locked to base, caches flushed, the same 69 metrics for
  every configuration, 1 warmup + 5 profiled launches, median.
- **Wall times**: CUDA events at boost clocks, 3 separate processes × median of 50 launches, median of the three.
- **Library comparisons**: one process, the same tensors, implementations alternated between rounds.
- **Environment**: every `make all` writes `results/env.json` with the GPU, driver, CUDA and PyTorch versions, the git
  commit (and whether the tree was dirty), a SHA-256 of every binary and of the extension, and the SM clock and
  temperature range sampled once a second during the run. It also records whether the SM clock could be locked for
  wall timings (that needs administrator rights, which a WSL user shell doesn't have).

The CI job compiles every stage, the layout test and every extension instantiation; hosted runners have no GPU, so
the tests run locally.

</details>

## 8. Repository layout

```
.
├── kernels/                    # the three milestones
│   ├── fa2_scalar.cuh          #   scalar FA2 (stage 8): fp16 storage, cp.async double buffering
│   ├── fa2_mma.cuh             #   tensor-core FA2 as profiled (stage 11): mma.sync, S / P in registers
│   └── fa2.cuh                 #   final, general: runtime H, d = 32 / 64 / 128, fp16 / bf16
├── stages/                     # every optimisation stage, extracted from the commit that finished it
├── python/                     # fa2 PyTorch extension: tile dispatch + binding around kernels/fa2.cuh
├── tests/                      # pytest suite for the extension
├── reference/                  # PyTorch ground truth and the tiled recurrence, with per-tile traces
├── learning/mma_layout.cu      # one-warp m16n8k16 fragment-layout test
├── benchmarks/                 # one harness for every stage: gate, profile, time, compare, charts
│   ├── RESULTS.md              #   full results and per-stage write-ups
│   ├── charts/                 #   light and dark charts
│   └── results/                #   correctness, summary, timing, comparison and environment records
├── docs/diagrams/              # README diagrams (make_diagrams.py)
├── blog/outline.md             # outline for the write-up
└── Makefile                    # make help
```

## 9. What's next

The remaining gap to PyTorch's FlashAttention-2 is in how fragments come out of shared memory:

- **Stage 12: `ldmatrix` / `ldmatrix.trans`** (in progress). One instruction loads a whole fragment, in place of 4–8
  scalar loads per lane, and `.trans` transposes V in hardware, replacing today's 16-bit gather.
- **Stage 13: swizzled shared memory** (in progress). With 128 B rows the K fragment loads are 8-way bank conflicts.
  XOR-swizzling the `cp.async` stores and the fragment loads together removes them.
- **`cp.async` for the Q tile**, a small fixed cost per block.

## 10. References

**Papers**
- Dao, Fu, Ermon, Rudra, Ré. [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135) (2022)
- Dao. [*FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*](https://arxiv.org/abs/2307.08691) (2023)
- Milakov, Gimelshein. [*Online normalizer calculation for softmax*](https://arxiv.org/abs/1805.02867) (2018)

**NVIDIA documentation**
- PTX ISA: [Matrix fragments for `mma.m16n8k16` (floating point)](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float) and [`ldmatrix`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix)
- CUDA C++ Best Practices Guide: [Shared Memory and Memory Banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html): Pipelines and Asynchronous Data Copies
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html): warp stall reasons

**Writing that helped**
- Simon Boehm, [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM)
- Alex Armbruster, [*How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores*](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html)
- Lei Mao, [*CUDA Shared Memory Swizzling*](https://leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/)
- gau-nernst, [*Writing Speed-of-Light Flash Attention for 5090 in CUDA C++*](https://gau-nernst.github.io/fa-5090/)

---

Active learning project. Timings are specific to this GPU (RTX 3060 Ti) and shouldn't be assumed to generalise.
