<h1 align="center">FlashAttention-2: Forward Kernel from Scratch</h1>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-C%2B%2B-76B900?logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/PTX-mma.sync-76B900?logo=nvidia&logoColor=white" alt="PTX">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-extension%20%2B%20verification-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/GPU-RTX%203060%20Ti%20(Ampere%2C%20CC%208.6)-blue" alt="GPU">
  <a href="https://github.com/amapara27/flash-attention/actions/workflows/build.yml"><img src="https://github.com/amapara27/flash-attention/actions/workflows/build.yml/badge.svg" alt="build"></a>
</p>

Attention is the core of every transformer, and the textbook version spends most of its time moving one huge matrix
in and out of GPU memory. FlashAttention-2 is the algorithm that avoids that. This repo builds it from scratch in CUDA
on an RTX 3060 Ti, one profiled optimization at a time, with every kernel, the benchmarks and what each step showed.

<p align="center">
  <a href="#1-results">Results</a> &nbsp;·&nbsp;
  <a href="#2-attention-and-flashattention">Attention</a> &nbsp;·&nbsp;
  <a href="#3-how-this-kernel-works">How it works</a> &nbsp;·&nbsp;
  <a href="#4-the-optimization-ladder">The ladder</a> &nbsp;·&nbsp;
  <a href="#5-what-the-profiler-showed">Lessons</a> &nbsp;·&nbsp;
  <a href="#6-how-its-verified">Verification</a> &nbsp;·&nbsp;
  <a href="#7-use-it">Use it</a> &nbsp;·&nbsp;
  <a href="#8-quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#9-whats-next">What's next</a> &nbsp;·&nbsp;
  <a href="#10-references">References</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/overview_dark.svg">
    <img width="900" alt="Left: the RTX 3060 Ti memory hierarchy as a pyramid, on-chip SRAM at about 8 TB/s and 4.9 MB, GDDR6 at 448 GB/s and 8 GB, CPU DRAM over PCIe 4.0 at about 32 GB/s. Right: FlashAttention-2's loop order, with one Q block per thread block as the outer loop, K and V tiles streamed through a fused on-chip step (QKᵀ on tensor cores, online softmax in registers, P·V on tensor cores) as the inner loop, and the output block written once after the inner loop." src="assets/diagrams/overview_light.svg">
  </picture>
</p>

---

## 1. Results

Here's the final kernel against PyTorch, on the same inputs and in the same process: causal attention, fp16, 4 heads
of dimension 64, a 4096-token sequence, on a 3060 Ti.

| | Time | GPU memory | Error vs fp64 |
|---|---:|---:|---:|
| Naive PyTorch attention | 4.35 ms | 278 MB | 1.3e-3 |
| **This kernel** | **0.72 ms** | **8 MB** | **8.5e-4** |
| PyTorch's FlashAttention-2 (SDPA) | 0.40 ms | 8 MB | 8.5e-4 |

- It's **6× faster** than naive attention, and it only needs memory for Q, K, V and the output. Naive attention
  stores every score, so at 32k tokens it runs out of the card's 8 GB.
- It's **as accurate as PyTorch's FlashAttention-2**. Both land within rounding of the same fp64 reference.
- PyTorch's version is still about **2× faster** (that's being worked on). [What's next](#9-whats-next) covers where the
  gap comes from.

Per-stage numbers are in [`docs/OPTIMIZATIONS.md`](docs/OPTIMIZATIONS.md) and the charts are in
[`benchmarks/charts/`](benchmarks/charts).

## 2. Attention and FlashAttention

### What attention computes

Every token in a sequence produces three vectors of length d: a **query** (what the token is looking for), a **key**
(what it can be matched on) and a **value** (what it passes along). A token's output is a weighted average of every
token's value, where the weights come from how well its query matches each key. Stack the N tokens into matrices Q, K
and V (each N × d) and you get:

$$
S = \frac{QK^\top}{\sqrt{d}}, \qquad P = \mathrm{softmax}_{\text{row}}(S), \qquad O = PV
$$

- **S** (N × N) holds every query–key match score. Dividing by $\sqrt{d}$ keeps the spread of the scores the same no
  matter the head size, so softmax doesn't saturate as d grows.
- **P** is S with each row turned into weights that are positive and sum to 1.
- **O** (N × d) is each token's weighted average of the values.
- **Causal** attention (what language models use) lets token i only see tokens ≤ i. Scores above the diagonal get
  set to −∞, so their weight is 0.

A model runs this for every head (independent copies with their own Q, K, V) and every sequence in the batch. This
repo only covers **prefill** for now, where all N queries are processed at once, like when a model reads a prompt.
Single-token decode is a different, latency-bound problem.

### Why the textbook version is slow

S and P are N × N. At N = 4096 that's 16.8 M scores per head. On 4 heads in fp16, naive PyTorch attention allocates
278 MB for them, and at N = 16384 it needs 4.4 GB (§1). The size isn't even the worst part, the traffic is. S gets
written to DRAM, read back for the softmax, written again as P, and read again for P·V, while each score only needs a
handful of arithmetic operations. So the GPU spends its time moving the matrix, not computing it.

The obvious fix is to never write S at all: compute a block of it on-chip, use it, and throw it away. The catch is
the softmax, which needs the max and the sum of the **whole row** before it can produce a single weight.

### Online softmax: the trick that makes tiling possible

It turns out softmax can be computed one block of columns at a time, as long as you're willing to correct earlier
work. For each query row, you keep three running values while the K/V blocks stream past: the largest score so far
$m$, the sum of exponentials so far $\ell$, and an unnormalized output $O_{acc}$. When block $j$ arrives:

$$
\begin{aligned}
m_{\text{new}} &= \max\big(m,\ \mathrm{rowmax}(S_j)\big) \\
\ell &\leftarrow e^{\,m - m_{\text{new}}}\,\ell + \textstyle\sum_k e^{\,S_{jk} - m_{\text{new}}} \\
O_{acc} &\leftarrow e^{\,m - m_{\text{new}}}\,O_{acc} + e^{\,S_j - m_{\text{new}}}\,V_j
\end{aligned}
\qquad\qquad O = O_{acc} / \ell \ \text{ at the end}
$$

The earlier terms were computed against an older, smaller max. Multiplying them by $e^{\,m - m_{\text{new}}}$
re-bases all of them onto the new max in one go, since $e^{a - m}\,e^{m - m_{\text{new}}} = e^{a - m_{\text{new}}}$.

<details>
<summary>Worked example: one row, two blocks</summary>

Scores `[1, 3 | 5, 2]`, split into two blocks of two.

| | m | correction | ℓ |
|---|---:|---:|---:|
| after block 1 `[1, 3]` | 3 | — | e⁻² + e⁰ = 1.1353 |
| after block 2 `[5, 2]` | 5 | e³⁻⁵ = 0.1353 | 1.1353 × 0.1353 + e⁰ + e⁻³ = **1.2034** |
| all four at once | 5 | — | e⁻⁴ + e⁻² + e⁰ + e⁻³ = **1.2034** |

Same ℓ, without ever holding the whole row. $O_{acc}$ gets corrected by the same factor, so the final $O_{acc}/\ell$
is exact. [`reference/flash_attention.py`](reference/flash_attention.py) is the PyTorch version of this, and it can
trace (m, ℓ, O_acc, correction) per block.

</details>

### FlashAttention (2022)

FlashAttention fuses the whole computation into one kernel and tiles it, so S only ever exists one block at a time,
in on-chip SRAM (shared memory and registers):

1. Split Q into blocks of $B_r$ rows and K, V into blocks of $B_c$ rows, sized to fit in SRAM.
2. For each block pair, compute that block of S on-chip, apply the online-softmax update, and add its contribution to
   O. Then throw the block of S away.
3. DRAM traffic drops from $\Theta(Nd + N^2)$ to $\Theta(N^2 d^2 / M)$ for SRAM size $M$, which is many times less
   for typical head sizes. The math is the same, and it's exact.

FlashAttention-1 loops over **K/V blocks on the outside and Q blocks on the inside**. That means every Q block's
running $O$, $m$ and $\ell$ get read from DRAM, updated and written back once per K/V block.

### FlashAttention-2 (2023)

FlashAttention-2 keeps the same algorithm but reorganizes the work for the GPU:

1. **Swap the loops.** Each thread block owns one block of Q rows and loops over all the K/V blocks. Its $O$, $m$ and
   $\ell$ never leave the chip, and $O$ gets written to DRAM exactly once.
2. **Parallelize over the sequence.** Thread blocks are launched over (Q blocks × heads × batch), so even one long
   sequence fills the GPU.
3. **Split Q across warps, not K.** Inside a block, each warp owns its own 16 query rows and sees all of K/V, so warps
   never have to combine partial results through shared memory.
4. **Fewer non-matmul operations.** $O$ stays unnormalized and gets divided by $\ell$ once at the end. On GPUs,
   non-matmul work costs many times more per FLOP than tensor-core matmuls.
5. **Causal blocks stop at the diagonal**, and only the diagonal block needs per-element masking.

The kernel here does all five (the diagonal-only mask was the last one added, in stage 12).
[§3](#3-how-this-kernel-works) shows how they map onto the hardware, and [§4](#4-the-optimization-ladder) shows how the
kernel got there one change at a time.

## 3. How this kernel works

The kernel follows FlashAttention-2 exactly. Each group of 32 threads (a *warp*) owns 16 query rows, and the K/V
tiles stream past it through shared memory.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/dataflow_dark.svg">
  <img alt="Q, K and V come from global memory into shared memory (K and V via cp.async), fragments feed mma.sync for S = QKᵀ on tensor cores, the online softmax runs in registers, a second mma.sync computes O += P·V with P straight from registers, the loop repeats for the next K/V tile, and O is divided by ℓ and written to global memory once." src="assets/diagrams/dataflow_light.svg">
</picture>

- **Both matmuls run on tensor cores** (the GPU's matrix units) through the `mma.sync` instruction. NVIDIA documents
  which thread holds which piece of its result, so the softmax can run directly on those registers.
- **P never moves.** The registers holding two tiles of scores are laid out exactly how the next matmul wants its
  input, so P gets converted to fp16 in place and fed straight back in.
- **Loads overlap compute.** The next K/V tile is copied with `cp.async` while the current one is being processed,
  and causal blocks stop at the diagonal.
- **The output is written once**, and divided by ℓ at the very end.


## 4. The optimization ladder

The kernel was built in twelve measured steps. Each one fixed whatever the previous profile pointed at, and every
step is kept as the exact code that was benchmarked, in [`stages/`](stages).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/ladder_dark.svg">
  <img alt="The stages in order with their best times: 1 tiled 3.42 ms non-causal, 2 causal mask 8.82 ms (slower), 3 tile skipping 7.39 ms, 4 multi-head 18.20 ms on 4 heads, 5 S in registers 4.55 ms (4.00×), 6 warp partitioning 5.26 ms (slower), 7 fp16 storage 3.80 ms, 8 double buffering 2.74 ms, 9 WMMA QKᵀ 2.66 ms, 10 mma.sync (both matmuls on tensor cores), 11 skip-aware prefetch, 12 diagonal-only masking, then 13 ldmatrix and 14 swizzled shared memory as work in progress." src="assets/diagrams/ladder_light.svg">
</picture>

All on one head, causal, 4096 tokens, with the best tile for each stage. Each row links to its write-up.

| # | Stage | What it does | Time | vs previous |
|---|---|---|---:|---:|
| 1 | [Tiled](docs/OPTIMIZATIONS.md#1--tiled) | The first correct kernel, one thread per query row | 3.42 ms¹ | — |
| 2 | [Causal mask](docs/OPTIMIZATIONS.md#2--causal-mask) | Hide future keys | 8.82 ms | —¹ |
| 3 | [Tile skipping](docs/OPTIMIZATIONS.md#3--tile-skipping) | Skip tiles that are entirely in the future | 7.39 ms | 1.19× |
| 4 | [Multi-head](docs/OPTIMIZATIONS.md#4--multi-head) | Every head and batch in one launch | 7.64 ms | 0.97× |
| 5 | [S in registers](docs/OPTIMIZATIONS.md#5--s-in-registers) | Keep the scores in registers | 3.05 ms | 2.50× |
| 6 | [Warp partitioning](docs/OPTIMIZATIONS.md#6--warp-partitioning) | Two threads per row | 2.70 ms | 1.13× |
| 7 | [fp16 storage](docs/OPTIMIZATIONS.md#7--fp16-storage) | Store Q, K, V in half precision | 2.16 ms | 1.25× |
| 8 | [Double buffering](docs/OPTIMIZATIONS.md#8--double-buffering) | Load the next tile while computing this one | 1.02 ms | 2.12× |
| 9 | [WMMA](docs/OPTIMIZATIONS.md#9--wmma-tensor-cores-for-qkᵀ) | First matmul on tensor cores | 0.82 ms | 1.24× |
| 10 | [mma.sync](docs/OPTIMIZATIONS.md#10--mmasync-both-matmuls-on-tensor-cores) | Both matmuls on tensor cores, softmax in registers | ² | |
| 11 | [Skip-aware prefetch](docs/OPTIMIZATIONS.md#11--skip-aware-prefetch) | Never load a tile that will be skipped | ² | |
| 12 | [Diagonal-only masking](docs/OPTIMIZATIONS.md#12--diagonal-only-masking) | Mask only the tiles that need it | ² | |

¹ stage 1 has no mask, so its time is non-causal and not comparable with stage 2. ² profiling now. Times are Nsight Compute durations at locked base clocks.

## 5. What the profiler showed

Most of what mattered wasn't what you'd expect going in. Each of these is written up with its counters in
[`docs/OPTIMIZATIONS.md`](docs/OPTIMIZATIONS.md).

- **Adding the causal mask made it 2.6× slower, and the mask wasn't why.** The compiler stopped keeping Q in
  registers, so Q got reread from shared memory for every key.
- **Halving the work saved nothing.** The last block of the causal triangle still needs every tile, and the kernel
  only finishes when that block does.
- **The biggest win was basically a side effect.** Unrolling a loop to move the scores into registers also put Q
  back in registers, and that ended up being most of the 4×.
- **Doubling occupancy made it slower.** With two threads per row, their reads sat exactly one lap of the memory
  banks apart, so they conflicted.
- **Tensor cores bought 3% the first time.** Only half the work was on them, and the scores still had to round trip
  through shared memory.
- **The profiler caught a race.** The first tensor-core kernel was wrong whenever a block had more than one warp. A
  missing barrier let one warp overwrite data another warp was still reading.

## 6. How it's verified

No kernel got written until a reference existed, and no change was kept until it passed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/verification_dark.svg">
  <img alt="PyTorch reference, checked against SDPA, produces fixtures and per-tile traces; fp64 CPU references feed the correctness gate, which runs every stage and tile; on PASS the config is profiled with 69 Nsight Compute metrics and summarized into results and charts; on FAIL the traces are diffed to find the bad tile." src="assets/diagrams/verification_light.svg">
</picture>

- **A reference first.** A PyTorch version of the tiled algorithm gets checked against plain attention and
  PyTorch's own before any CUDA exists. It can print its state after every tile, so a wrong kernel points at one step.
- **Rounding is kept separate from bugs.** Half-precision kernels are compared against a reference built from the
  same rounded inputs, and the tolerance comes from the measured cost of rounding (not a guess).
- **Every stage, every tile.** Each stage is checked on every tile size against fp64 references, including ragged
  lengths and rows built to move the running max mid-sequence. The library gets checked the same way across head
  sizes and dtypes.

## 7. Use it

```bash
make ext                     # builds kernels/fa2.cuh into the fa2 PyTorch extension
```

```python
import torch, fa2

q, k, v = (torch.randn(2, 4096, 8, 64, device="cuda", dtype=torch.float16) for _ in range(3))
o = fa2.flash_attn_func(q, k, v, causal=True)          # [batch, tokens, heads, head dim]
```

It uses the same layout and arguments as the official `flash_attn.flash_attn_func`: fp16 or bf16, head dim 32, 64 or
128, any batch, length and head count, causal or not, and an optional `softmax_scale`. It's forward only for now, so no
dropout, no grouped-query attention and no backward pass.

## 8. Quick start

```bash
make fixtures        # PyTorch test cases -> fp64 references
make gate            # every optimization stage, every tile
make compare sweep   # this kernel vs PyTorch
make all             # everything, plus Nsight Compute on every configuration and all charts
```

`make help` lists every target.

<details>
<summary>Requirements and how things are measured</summary>

**Requirements:** an sm_80 or newer GPU (`TORCH_CUDA_ARCH_LIST` / `CUDA_ARCH` for others; the default is sm_86),
CUDA 12.x, Python 3 with PyTorch, NumPy and matplotlib, [uv](https://docs.astral.sh/uv/), and Nsight Compute.
Profiling needs GPU performance-counter access (under WSL2: NVIDIA Control Panel → Developer → Manage GPU Performance
Counters → all users).

- **Profiler numbers** (the ladder): Nsight Compute, clocks locked to base, caches flushed, the same 69 metrics for
  every configuration, the median of 5 launches.
- **Wall times:** CUDA events at boost clocks, 3 separate processes, the median of their medians.
- **Comparisons with PyTorch:** one process, the same tensors, the order alternated between rounds.
- **Environment:** every `make all` records the GPU, driver, CUDA and PyTorch versions, the git commit, a hash of
  every binary, and the clock and temperature range during the run, in `benchmarks/results/env.json`.

The CI job compiles every stage and every kernel variant; hosted runners have no GPU, so correctness runs locally.

</details>

<details>
<summary>Repository layout</summary>

```
.
├── kernels/                    # the three milestones
│   ├── fa2_scalar.cuh          #   scalar FA2 (stage 8)
│   ├── fa2_mma.cuh             #   tensor-core FA2 as profiled (stage 12)
│   └── fa2.cuh                 #   final, general: runtime heads, d = 32 / 64 / 128, fp16 / bf16
├── stages/                     # every optimization stage, extracted from the commit that finished it
├── docs/OPTIMIZATIONS.md       # every stage: what the profile showed, the change, the numbers, the lesson
├── python/                     # the fa2 PyTorch extension around kernels/fa2.cuh
├── reference/                  # PyTorch ground truth and the tiled algorithm, with per-tile traces
├── benchmarks/                 # one harness for every stage: gate, profile, time, compare, charts
├── assets/                     # README diagrams (make_diagrams.py) and the blog outline
└── Makefile                    # make help
```

</details>

## 9. What's next

PyTorch's FlashAttention-2 is still about twice as fast, and the difference is in how data comes out of shared
memory. Here's what's next:

- **Stage 13: `ldmatrix`** (in progress). One instruction loads what currently takes four to eight, and its
  transposing form replaces the slow way V gets gathered right now.
- **Stage 14: swizzled shared memory** (in progress). Rearranging where each row is stored gets rid of the bank
  conflicts the K loads hit today.
- **Bigger tiles.** Shared memory is capped at 48 KB per block right now. Asking for more lets each loaded tile
  serve more query rows.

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

This is an active learning project. All timings are from an RTX 3060 Ti and won't necessarily generalize to other
GPUs.
