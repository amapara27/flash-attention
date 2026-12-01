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
  <a href="#performance">Performance</a> ·
  <a href="#attention-and-flashattention">Attention</a> ·
  <a href="#how-this-kernel-works">How it works</a> ·
  <a href="#the-optimization-ladder">Ladder</a> ·
  <a href="#what-the-profiler-showed">Lessons</a> ·
  <a href="#how-its-verified">Verification</a> ·
  <a href="#use-it">Use it</a> ·
  <a href="#quick-start">Setup</a> ·
  <a href="#whats-next">Next</a> ·
  <a href="#references">References</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/overview_dark.svg">
    <img width="1000" alt="Left: the RTX 3060 Ti memory hierarchy as a pyramid, on-chip SRAM at about 8 TB/s and 4.9 MB, GDDR6 at 448 GB/s and 8 GB, CPU DRAM over PCIe 4.0 at about 32 GB/s. Right: FlashAttention-2's loop order, with one Q block per thread block as the outer loop, K and V tiles streamed through a fused on-chip step (QKᵀ on tensor cores, online softmax in registers, P·V on tensor cores) as the inner loop, and the output block written once after the inner loop. Right: measured time for causal fp16 attention with 4 heads, d = 64 and N = 4096: naive PyTorch 4.32 ms and 278 MB, this kernel 0.71 ms and 8 MB, PyTorch SDPA (FlashAttention-2) 0.40 ms and 8 MB." src="assets/diagrams/overview_light.svg">
  </picture>
</p>

---

## Performance

Here's the final kernel against PyTorch, on the same inputs and in the same process: causal attention, fp16, 4 heads
of dimension 64, a 4096-token sequence, on a 3060 Ti.

| | Time | GPU memory | Error vs fp64 |
|---|---:|---:|---:|
| Naive PyTorch attention | 4.32 ms | 278 MB | 1.3e-3 |
| **This kernel** | **0.71 ms** | **8 MB** | **8.5e-4** |
| PyTorch's FlashAttention-2 (SDPA) | 0.40 ms | 8 MB | 8.5e-4 |

- It's **6× faster** than naive attention, and it only needs memory for Q, K, V and the output. Naive attention
  stores every score, so at 32k tokens it runs out of the card's 8 GB.
- It supports **fp16 and bf16** across **d = 32, 64, 128**, and is **as accurate as PyTorch's FlashAttention-2**.
  Both land within rounding of the same fp64 reference.
- PyTorch's version is still about **1.8× faster** at d = 64/128 (that's being worked on; at d = 32, N = 1024 this
  kernel is 1.1–1.5× faster, peaking at 21.4 TFLOPS at N = 4096). [What's next](#whats-next) covers where the gap comes
  from.

### At real model sizes

The table above is a small workload. At the attention shapes of GPT-2 small and Llama-2 7B the gap is the same,
about 2×: this kernel runs at 14–17 TFLOPS and SDPA at 27–35. Ratio is SDPA's time over ours (below 1 means SDPA is
faster), and errors match SDPA's in every case. fp16, same process, best tile for this kernel; from
[`benchmarks/model_shapes.py`](benchmarks/model_shapes.py).

| Model | Batch × heads | d | N | Causal | Ours (ms) | SDPA (ms) | Ratio |
|---|---|---:|---:|---|---:|---:|---:|
| GPT-2 small | 8 × 12 | 64 | 1024 | yes | 0.91 | 0.48 | 0.53 |
| GPT-2 small | 8 × 12 | 64 | 1024 | no | 1.56 | 0.79 | 0.51 |
| GPT-2 small | 8 × 12 | 64 | 2048 | yes | 3.27 | 1.66 | 0.51 |
| GPT-2 small | 8 × 12 | 64 | 2048 | no | 6.05 | 2.99 | 0.49 |
| Llama-2 7B | 2 × 32 | 128 | 2048 | yes | 4.56 | 2.10 | 0.46 |
| Llama-2 7B | 2 × 32 | 128 | 2048 | no | 8.16 | 3.95 | 0.48 |
| Llama-2 7B | 1 × 32 | 128 | 4096 | yes | 9.04 | 4.15 | 0.46 |
| Llama-2 7B | 1 × 32 | 128 | 4096 | no | 16.11 | 7.90 | 0.49 |

Per-stage numbers are in [`docs/OPTIMIZATIONS.md`](docs/OPTIMIZATIONS.md) and the charts are in
[`benchmarks/charts/`](benchmarks/charts).

## Attention and FlashAttention

### What attention computes

Every token in a sequence produces three vectors of length d: a **query** (what the token is looking for), a **key**
(what it can be matched on) and a **value** (what it passes along). A token's output is a weighted average of every
token's value, where the weights come from how well its query matches each key. Stack the N tokens into matrices Q, K
and V (each N × d) and you get:

$$S = \frac{QK^\top}{\sqrt{d}}, \qquad P = \mathrm{softmax}_{\text{row}}(S), \qquad O = PV$$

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
278 MB for them, and at N = 16384 it needs 4.4 GB (see [Results](#results)). The size isn't even the worst part, the
traffic is. S gets written to DRAM, read back for the softmax, written again as P, and read again for P·V, while each
score only needs a handful of arithmetic operations. So the GPU spends its time moving the matrix, not computing it.

The obvious fix is to never write S at all: compute a block of it on-chip, use it, and throw it away. The catch is
the softmax, which needs the max and the sum of the **whole row** before it can produce a single weight.

### Online softmax: the trick that makes tiling possible

It turns out softmax can be computed one block of columns at a time, as long as you're willing to correct earlier
work. For each query row, you keep three running values while the K/V blocks stream past: the largest score so far
$m$, the sum of exponentials so far $\ell$, and an unnormalized output $O_{acc}$. When block $j$ arrives:

$$\begin{aligned} m_{\text{new}} &= \max\big(m,\ \mathrm{rowmax}(S_j)\big) \\ \ell &\leftarrow e^{\,m - m_{\text{new}}}\,\ell + \textstyle\sum_k e^{\,S_{jk} - m_{\text{new}}} \\ O_{acc} &\leftarrow e^{\,m - m_{\text{new}}}\,O_{acc} + e^{\,S_j - m_{\text{new}}}\,V_j \end{aligned} \qquad\qquad O = O_{acc} / \ell \ \text{ at the end}$$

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
[How this kernel works](#how-this-kernel-works) shows how they map onto the hardware, and
[The optimization ladder](#the-optimization-ladder) shows how the kernel got there one change at a time.

## How this kernel works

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


## The optimization ladder

The kernel was built in twelve measured steps. Each one fixed whatever the previous profile pointed at, and every
step is kept as the exact code that was benchmarked, in [`stages/`](stages).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/ladder_dark.svg">
  <img alt="The stages in order with their best times: 1 tiled 3.43 ms non-causal, 2 causal mask 8.83 ms (2.6× slower), 3 tile skipping 7.40 ms (1.19×), 4 multi-head 18.19 ms on 4 heads, then on 4 heads: 5 S in registers 4.60 ms (3.95×), 6 warp partitioning 5.11 ms (0.90×, slower), 7 fp16 storage 3.83 ms (1.33×), 8 double buffering 2.86 ms (1.34×), 9 WMMA QKᵀ 2.73 ms (1.05×), 10 mma.sync 1.07 ms (2.56×), 11 skip-aware prefetch 1.01 ms (1.06×), 12 diagonal-only masking 0.995 ms (1.01×), then 13 ldmatrix and 14 swizzled shared memory as work in progress." src="assets/diagrams/ladder_light.svg">
</picture>

Causal, 4096 tokens, d = 64, with the best tile for each stage. "Speedup" is over the previous stage, on one head up to stage 4, then on
four heads, the same as the diagram. Each row links to its write-up.

<table>
  <thead>
    <tr>
      <th>#</th>
      <th>Stage</th>
      <th>What it does</th>
      <th align="right">1 head (ms)</th>
      <th align="right">4 heads (ms)</th>
      <th align="right">Speedup</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="6"><strong>Phase 1: Correctness &amp; multi-head baseline</strong></td>
    </tr>
    <tr>
      <td>1</td>
      <td><a href="docs/OPTIMIZATIONS.md#1--tiled">Tiled</a></td>
      <td>First correct kernel, a thread per row</td>
      <td align="right">3.43¹</td>
      <td align="right">—</td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td>2</td>
      <td><a href="docs/OPTIMIZATIONS.md#2--causal-mask">Causal mask</a></td>
      <td>Hide future keys</td>
      <td align="right">8.83</td>
      <td align="right">—</td>
      <td align="right">—¹</td>
    </tr>
    <tr>
      <td>3</td>
      <td><a href="docs/OPTIMIZATIONS.md#3--tile-skipping">Tile skipping</a></td>
      <td>Skip fully masked tiles</td>
      <td align="right">7.40</td>
      <td align="right">—</td>
      <td align="right">1.19×</td>
    </tr>
    <tr>
      <td>4</td>
      <td><a href="docs/OPTIMIZATIONS.md#4--multi-head">Multi-head</a></td>
      <td>All heads in one launch</td>
      <td align="right">7.65</td>
      <td align="right">18.19</td>
      <td align="right">0.97×</td>
    </tr>
    <tr>
      <td colspan="6"><strong>Phase 2: Register &amp; memory hierarchy</strong></td>
    </tr>
    <tr>
      <td>5</td>
      <td><a href="docs/OPTIMIZATIONS.md#5--s-in-registers">S in registers</a></td>
      <td>Scores stay in registers</td>
      <td align="right">3.07</td>
      <td align="right">4.60</td>
      <td align="right">3.95×</td>
    </tr>
    <tr>
      <td>6</td>
      <td><a href="docs/OPTIMIZATIONS.md#6--warp-partitioning">Warp partitioning</a></td>
      <td>Two threads per row</td>
      <td align="right">2.72</td>
      <td align="right">5.11</td>
      <td align="right">0.90×</td>
    </tr>
    <tr>
      <td>7</td>
      <td><a href="docs/OPTIMIZATIONS.md#7--fp16-storage">fp16 storage</a></td>
      <td>Q, K, V in half precision</td>
      <td align="right">2.16</td>
      <td align="right">3.83</td>
      <td align="right">1.33×</td>
    </tr>
    <tr>
      <td>8</td>
      <td><a href="docs/OPTIMIZATIONS.md#8--double-buffering">Double buffering</a></td>
      <td>Load the next tile early</td>
      <td align="right">1.03</td>
      <td align="right">2.86</td>
      <td align="right">1.34×</td>
    </tr>
    <tr>
      <td colspan="6"><strong>Phase 3: Tensor cores &amp; causal pruning</strong></td>
    </tr>
    <tr>
      <td>9</td>
      <td><a href="docs/OPTIMIZATIONS.md#9--wmma-tensor-cores-for-qkᵀ">WMMA</a></td>
      <td>QKᵀ on tensor cores</td>
      <td align="right">0.831</td>
      <td align="right">2.73</td>
      <td align="right">1.05×</td>
    </tr>
    <tr>
      <td>10</td>
      <td><a href="docs/OPTIMIZATIONS.md#10--mmasync-both-matmuls-on-tensor-cores">mma.sync</a></td>
      <td>Both matmuls on tensor cores</td>
      <td align="right">0.351</td>
      <td align="right">1.07</td>
      <td align="right">2.56×</td>
    </tr>
    <tr>
      <td>11</td>
      <td><a href="docs/OPTIMIZATIONS.md#11--skip-aware-prefetch">Skip prefetch</a></td>
      <td>Never load a skipped tile</td>
      <td align="right">0.342</td>
      <td align="right">1.01</td>
      <td align="right">1.06×</td>
    </tr>
    <tr>
      <td>12</td>
      <td><a href="docs/OPTIMIZATIONS.md#12--diagonal-only-masking">Diagonal mask</a></td>
      <td>Mask only the diagonal</td>
      <td align="right">0.340</td>
      <td align="right">0.995</td>
      <td align="right">1.01×</td>
    </tr>
  </tbody>
</table>

¹ Stage 1 has no mask, so its time is non-causal and not comparable with stage 2. Ladder times are Nsight Compute
durations at locked base clocks (which run ~1.35× slower than boost-clock wall time—`0.995 ms` here corresponds to the
`0.71–0.75 ms` wall time in [Results](#results)). Two full runs agreed to within 5%, so steps under that (stages 9, 11
and 12) are close to noise.

## What the profiler showed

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
- **Tensor cores bought 5% the first time.** Only half the work was on them, and the scores still had to round trip
  through shared memory.
- **The profiler caught a race.** The first tensor-core kernel was wrong whenever a block had more than one warp. A
  missing barrier let one warp overwrite data another warp was still reading.
- **Both matmuls on tensor cores moved the bottleneck, not just the time.** 5× fewer instructions bought 2.6×,
  because the schedulers ended up waiting on shared memory, where the fragment loads hit 8-way bank conflicts.
- **8% fewer instructions bought nothing.** Masking only the diagonal tile is what FA2 does, but the schedulers
  had room to spare. Shared memory was the limit, and that's what stages 13 and 14 go after.

## How it's verified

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

## Use it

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

## Quick start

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

## What's next

### Why PyTorch's FlashAttention-2 is still faster

At 4096 tokens SDPA runs at 21.7 TFLOPS and this kernel at 12.0, so it's about 1.8× faster (2× at 32k). Both use
the same algorithm and read Q, K and V from GPU memory once, so the gap is on-chip, and the profile of stage 12 points
at one place:

- **Shared memory can't feed the tensor cores fast enough.** The biggest stall (5.0 of 9.7 cycles per instruction)
  is warps waiting for the shared-memory pipe. Tensor cores are busy only 20% of the time.
- **The fragment loads conflict.** Each mma needs its operands copied from shared memory into registers, and here
  that's done with plain 32-bit loads. Eight lanes read the same column of eight rows that are 128 bytes apart, so
  they all land in one bank (8-way for K, 4-way for the V gather). A shared load takes 4.7 passes on average when it
  could take 1.
- **Tiles are capped at 48 KB of shared memory.** That's the static limit; the card allows about 99 KB per block
  with an opt-in. Bigger tiles mean each loaded K/V tile serves more query rows.

FlashAttention-2 does all three differently: `ldmatrix` loads, a swizzled shared-memory layout and bigger tiles. It
also explains why the gap grows with head dim (0.46× at d = 128), since the fragment loads grow with d. At head dim 32
and 1024 tokens, the smallest case measured, this kernel is actually 1.1–1.5× *faster*.

### What's left to add

| | Change | What it fixes | Status |
|---|---|---|---|
| 13 | **`ldmatrix`** | One instruction loads up to four 8×8 fragments for the whole warp, and `ldmatrix.trans` hands V over already transposed, so the 16-bit V gather goes away | in progress |
| 14 | **Swizzled shared memory** | XOR-ing each row's column index spreads the eight rows across eight banks, so the fragment loads stop conflicting | in progress |
| 15 | **Bigger tiles** | Opt in to dynamic shared memory past 48 KB, so each K/V tile serves more query rows (fewer reloads, less L2 traffic) | planned |
| 16 | **Async Q load** | Load the Q tile with `cp.async` too, so it overlaps with the first K/V tile | planned |

13 and 14 go together: `ldmatrix` without swizzling still conflicts, and swizzling without `ldmatrix` doesn't cut the
instruction count. The diagnosis above comes from this kernel's counters; profiling SDPA's own kernel with the same
69 metrics would confirm it from the other side.

## References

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
