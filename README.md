# FlashAttention-2: Forward Kernel from Scratch

![CUDA](https://img.shields.io/badge/CUDA-C%2B%2B-76B900?logo=nvidia&logoColor=white)
![PTX](https://img.shields.io/badge/PTX-mma.sync-76B900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-reference%20%2B%20verification-EE4C2C?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX%203060%20Ti%20(Ampere%2C%20CC%208.6)-blue)

A from-scratch CUDA implementation of the FlashAttention-2 forward pass for **prefill**, built for consumer Ampere
(RTX 3060 Ti, 8 GB, 38 SMs). No cuBLAS, no cuDNN, no PyTorch in the kernel layer: every kernel is hand-written,
verified element-wise against fp64 references, and profiled with Nsight Compute.

The repo is the whole derivation, not just the final kernel. A plain attention reference becomes a tiled online-softmax
reference in PyTorch, then a fused CUDA kernel, then a ladder of optimisation stages. Each stage is kept as the exact code
that was benchmarked, with what the profiler said about it.

**Where it stands:** causal prefill at N = 4096, d = 64 runs in **0.82 ms on 1 head** and **2.66 ms on 4 heads**:
10.7× and 6.8× faster than the first causal kernel. Stage 10, both matmuls on tensor cores with S in registers,
is in progress.

**Contents**
1. [Attention and FlashAttention](#1-attention-and-flashattention)
2. [The process](#2-the-process)
3. [Results](#3-results)
4. [Current work and roadmap](#4-current-work-and-roadmap)
5. [Repository layout](#5-repository-layout)
6. [Quick start](#6-quick-start)
7. [References](#7-references)

---

## 1. Attention and FlashAttention

### Attention

For one head, with Q, K and V each N × d:

$$
S = \frac{QK^\top}{\sqrt{d}}, \qquad P = \mathrm{softmax}_{\text{row}}(S), \qquad O = PV
$$

The math per element is tiny; the problem is the middle. S and P are N × N. At N = 4096 that's 16.8 M values (64 MB in
fp32) per head, written to DRAM and read back. A naive implementation is limited by memory traffic, not FLOPs.

*Prefill* means attention over a full sequence at once (all N queries against all N keys), as when a model processes a
prompt. Single-token decode is a different, latency-bound problem and isn't covered here.

### FlashAttention: never materialise S

FlashAttention tiles Q, K and V so a block of S lives on-chip for a moment, is consumed into O, and is discarded. That
needs softmax to be computable one tile of columns at a time, which is what **online softmax** does. For each query row
it keeps a running max $m$, a running sum $\ell$ and an unnormalised output $O_{acc}$, and on each K/V tile $j$:

$$
\begin{aligned}
m_{\text{new}} &= \max\big(m,\ \mathrm{rowmax}(S_j)\big) \\
\ell &\leftarrow e^{\,m - m_{\text{new}}}\,\ell + \textstyle\sum_k e^{\,S_{jk} - m_{\text{new}}} \\
O_{acc} &\leftarrow e^{\,m - m_{\text{new}}}\,O_{acc} + e^{\,S_j - m_{\text{new}}}\,V_j \\
m &\leftarrow m_{\text{new}}
\end{aligned}
\qquad\qquad O = O_{acc} / \ell
$$

The factor $e^{\,m - m_{\text{new}}}$ re-bases every earlier term onto the new max in one multiply. That recurrence is
[`reference/flash_attention.py`](reference/flash_attention.py), and every kernel here implements it.

**FlashAttention-2** keeps the recurrence and changes the work split: each thread block (and inside it, each warp) owns
a set of *query rows* and streams all of K/V past them ("split-Q"). Warps never have to combine partial results, so
there's no inter-warp reduction through shared memory. FA2 also cuts non-matmul FLOPs by deferring the divide by ℓ to
the end.

### How this kernel maps it onto the GPU

The target design (stage 10) with the memory level each piece lives in:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Arial, Helvetica, sans-serif", "fontSize": "15px", "lineColor": "#64748b", "primaryTextColor": "#0f172a", "edgeLabelBackground": "#f8fafc", "clusterBkg": "#f8fafc", "clusterBorder": "#cbd5e1"}, "flowchart": {"curve": "basis", "nodeSpacing": 36, "rankSpacing": 52, "padding": 14}}}%%
flowchart TB
  subgraph HBM["Global memory (HBM) · [B, N, H, D] · fp16"]
    direction LR
    Q[("Q")]
    K[("K")]
    V[("V")]
  end

  subgraph SMEM["Shared memory · one thread block, B_r query rows"]
    direction LR
    Qs["<b>Qs</b><br/>B_r × d · loaded once"]
    Ks["<b>Ks</b> × 2 buffers<br/>tile j + prefetch j+1"]
    Vs["<b>Vs</b> × 2 buffers<br/>tile j + prefetch j+1"]
  end

  subgraph CHIP["Registers + tensor cores · one warp, 16 query rows"]
    direction LR
    MMA1{{"<b>mma.sync</b><br/>S = Q·Kᵀ"}} --> S["<b>S</b><br/>fp32 accumulators"]
    S --> SM["<b>online softmax</b><br/>mask · row max · rescale m, ℓ"]
    SM --> P["<b>P</b><br/>fp16, same registers"]
    P --> MMA2{{"<b>mma.sync</b><br/>O += P·V"}}
    MMA2 --> OA["<b>O_acc</b><br/>fp32"]
  end

  OUT[("O · HBM · fp32")]

  Q -->|"once per block"| Qs
  K -->|"cp.async, every tile"| Ks
  V -->|"cp.async, every tile"| Vs
  Qs --> MMA1
  Ks --> MMA1
  Vs --> MMA2
  OA -->|"÷ ℓ, once per block"| OUT

  classDef hbm fill:#e2e8f0,stroke:#475569,stroke-width:1.5px,color:#0f172a
  classDef smem fill:#ccfbf1,stroke:#0f766e,stroke-width:1.5px,color:#042f2e
  classDef reg fill:#ede9fe,stroke:#6d28d9,stroke-width:1.5px,color:#2e1065
  classDef tc fill:#ffedd5,stroke:#c2410c,stroke-width:2px,color:#431407
  class Q,K,V,OUT hbm
  class Qs,Ks,Vs smem
  class S,SM,P,OA reg
  class MMA1,MMA2 tc
  style HBM fill:#f1f5f9,stroke:#94a3b8
  style SMEM fill:#f0fdfa,stroke:#5eead4
  style CHIP fill:#f5f3ff,stroke:#c4b5fd
```

Read it top to bottom: inputs come down from HBM (grey) into shared memory (teal), the two matmuls run on tensor cores
(orange), and the softmax works on the same registers in between (purple). Q and O cross the chip boundary once per
block, K and V once per tile, and S and P never leave the chip.

One K/V iteration of that loop, in order:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Arial, Helvetica, sans-serif", "fontSize": "15px", "actorBkg": "#ffffff", "actorBorder": "#475569", "actorTextColor": "#0f172a", "signalColor": "#475569", "signalTextColor": "#0f172a", "noteBkgColor": "#ffffff", "noteBorderColor": "#94a3b8", "noteTextColor": "#0f172a", "loopTextColor": "#0f172a", "labelBoxBkgColor": "#ffffff", "labelBoxBorderColor": "#94a3b8", "labelTextColor": "#0f172a"}, "sequence": {"mirrorActors": false, "messageAlign": "left", "boxMargin": 8, "noteMargin": 8}}}%%
sequenceDiagram
  box rgb(241, 245, 249) Memory
    participant G as Global memory
    participant SH as Shared memory
  end
  box rgb(245, 243, 255) One warp
    participant W as Registers
    participant TC as Tensor cores
  end

  rect rgb(204, 251, 241)
    Note over G,SH: 1 · Prefetch, overlapping everything below
    G-)SH: cp.async K, V tile j+1 into the other buffer
    SH-->>W: wait_prior(1) + __syncthreads: tile j ready
  end

  rect rgb(255, 237, 213)
    Note over W,TC: 2 · S = Q·Kᵀ
    loop every 16 × 8 piece of S
      SH->>W: K fragments
      W->>TC: mma.sync
      TC-->>W: S accumulators
    end
  end

  rect rgb(237, 233, 254)
    Note over W: 3 · Online softmax, registers only
    W->>W: scale + causal mask, row max (2 shuffles)
    W->>W: rescale O_acc and ℓ, P = exp2(S − m)
  end

  rect rgb(255, 237, 213)
    Note over W,TC: 4 · O += P·V
    loop every 16 × 8 piece of O
      SH->>W: V fragments
      W->>TC: mma.sync, P straight from registers
      TC-->>W: O accumulators
    end
  end

  W-->>SH: 5 · __syncthreads: buffer j free for tile j+2
```

The last barrier is the one the first WMMA commit dropped: without it, a fast warp's `cp.async` for tile j+2
overwrites a buffer a slow warp is still reading.

---

## 2. The process

### Method

No kernel was written before a reference existed, and no optimisation was kept before it passed the gate and was
profiled:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Arial, Helvetica, sans-serif", "fontSize": "15px", "lineColor": "#64748b", "primaryTextColor": "#0f172a", "edgeLabelBackground": "#f8fafc", "clusterBkg": "#f8fafc", "clusterBorder": "#cbd5e1"}, "flowchart": {"curve": "basis", "nodeSpacing": 36, "rankSpacing": 52, "padding": 14}}}%%
flowchart TB
  subgraph PY["1 · Ground truth · PyTorch"]
    direction LR
    A["<b>attention.py</b><br/>softmax(QKᵀ)·V"] -->|"must match SDPA"| B["<b>flash_attention.py</b><br/>tiled online softmax"]
    B --> C["<b>dump_trace.py</b><br/>fixtures + per-tile traces"]
  end

  subgraph CHECK["2 · Correctness"]
    direction LR
    D["<b>make_refs.cu</b><br/>fp64 CPU reference"] --> E{"<b>run_gate.py</b><br/>every stage × tile"}
    E -.->|"FAIL"| X["<b>diff the traces</b><br/>find the bad tile"]
  end

  subgraph MEASURE["3 · Measurement"]
    direction LR
    F["<b>run_ncu.py</b><br/>69 metrics · median of 5"] --> G["<b>summarize.py</b><br/>summary.csv"] --> H["<b>make_charts.py</b><br/>charts/"]
  end

  PY -->|"inputs + traces"| CHECK
  CHECK -->|"PASS"| MEASURE

  classDef py fill:#dbeafe,stroke:#1d4ed8,stroke-width:1.5px,color:#172554
  classDef chk fill:#dcfce7,stroke:#15803d,stroke-width:1.5px,color:#052e16
  classDef gate fill:#bbf7d0,stroke:#15803d,stroke-width:2px,color:#052e16
  classDef mes fill:#ffedd5,stroke:#c2410c,stroke-width:1.5px,color:#431407
  class A,B,C py
  class D chk
  class E gate
  classDef fail fill:#fee2e2,stroke:#b91c1c,stroke-width:1.5px,stroke-dasharray:5 4,color:#450a0a
  class X fail
  class F,G,H mes
  style PY fill:#eff6ff,stroke:#93c5fd
  style CHECK fill:#f0fdf4,stroke:#86efac
  style MEASURE fill:#fff7ed,stroke:#fdba74
```

1. **Reference first.** The PyTorch tiled reference is verified against a manual attention *and* PyTorch SDPA before
   any CUDA exists. It can emit `(m, ℓ, O_acc, corr, rowsum)` per tile, so a kernel mismatch points at one iteration.
2. **Grow the scale.** 8 × 4 × 6 (checkable by hand) → N = 517 (ragged tiles, d_k ≠ d_v) → 4096 → batched multi-head.
   Adversarial cases scale some key rows ×25, so the running max actually changes mid-sequence and the rescale path runs.
3. **Separate rounding from bugs.** fp16 stages are compared against a reference built from the *same fp16-rounded
   inputs* (tolerance 1e-4). Input rounding alone costs about 1e-3 against true fp32.
4. **Profile with a fixed method.** Clocks locked to base, caches flushed, the same 69 Nsight Compute metrics for every
   config, the median of 5 launches, and every claim cross-checked against the SASS.

### The ladder

Each stage fixed what the previous profile pointed at, and several problems were only fixed stages later:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Arial, Helvetica, sans-serif", "fontSize": "15px", "lineColor": "#64748b", "primaryTextColor": "#0f172a", "edgeLabelBackground": "#f8fafc", "clusterBkg": "#f8fafc", "clusterBorder": "#cbd5e1"}, "flowchart": {"curve": "basis", "nodeSpacing": 36, "rankSpacing": 52, "padding": 14}}}%%
flowchart TB
  subgraph E1["Correct first · 1 head"]
    direction LR
    S1["<b>1 · Tiled</b><br/>3.42 ms · non-causal"] -->|"+ causal"| S2["<b>2 · Causal mask</b><br/>8.82 ms · 0.39×"]
    S2 -->|"skip tiles"| S3["<b>3 · Tile skipping</b><br/>7.39 ms · 1.19×"]
    S3 -->|"+ heads"| S4["<b>4 · Multi-head</b><br/>18.20 ms on 4 heads"]
  end

  subgraph E2["Memory access · 4 heads"]
    direction LR
    S5["<b>5 · S in registers</b><br/>4.55 ms · 4.00×<br/><i>also undoes stage 2</i>"] -->|"2 threads / row"| S6["<b>6 · Warp partitioning</b><br/>5.26 ms · 0.86×"]
    S6 -->|"fp16"| S7["<b>7 · fp16 storage</b><br/>3.80 ms · 1.38×"]
  end

  subgraph E3["Latency and tensor cores · 4 heads"]
    direction LR
    S8["<b>8 · Double buffering</b><br/>2.74 ms · 1.39×"] -->|"WMMA"| S9["<b>9 · WMMA QKᵀ</b><br/>2.66 ms · 1.03×"]
    S9 -->|"mma.sync"| S10["<b>10 · mma.sync</b><br/>in progress"]
  end

  E1 -->|"unroll the loops"| E2
  E2 -->|"cp.async"| E3

  classDef base fill:#e2e8f0,stroke:#475569,stroke-width:1.5px,color:#0f172a
  classDef faster fill:#dcfce7,stroke:#15803d,stroke-width:1.5px,color:#052e16
  classDef slower fill:#fee2e2,stroke:#b91c1c,stroke-width:1.5px,color:#450a0a
  classDef wip fill:#f8fafc,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 4,color:#0f172a
  class S1,S4 base
  class S3,S5,S7,S8,S9 faster
  class S2,S6 slower
  class S10 wip
  style E1 fill:#f8fafc,stroke:#cbd5e1
  style E2 fill:#f8fafc,stroke:#cbd5e1
  style E3 fill:#f8fafc,stroke:#cbd5e1
```

Best tile per stage: 1 head through stage 3, 4 heads from stage 4; × is the speedup over the stage before. Green got
faster, red got *slower*, grey added a feature. Stage 5's unroll also fixed the Q re-reads stage 2 introduced.

| # | Stage | What changed | Kernel |
|---|---|---|---|
| 1 | Tiled | Tiled FA2 forward with online softmax, one thread per row | [`stages/01_tiled`](stages/01_tiled/kernel.cuh) |
| 2 | Causal mask | Per-element mask; fully masked rows never produce NaN | [`stages/02_causal_mask`](stages/02_causal_mask/kernel.cuh) |
| 3 | Tile skipping | Whole K/V tiles above the diagonal skipped (block-uniform, no divergence) | [`stages/03_tile_skipping`](stages/03_tile_skipping/kernel.cuh) |
| 4 | Multi-head | Grid `y` / `z` = head / batch over `[B, N, H, D]` | [`stages/04_multihead`](stages/04_multihead/kernel.cuh) |
| 5 | S in registers | Compile-time bounds + full unroll, no local memory | [`stages/05_s_registers`](stages/05_s_registers/kernel.cuh) |
| 6 | Warp partitioning | Two threads per row, partial dot products combined with `__shfl_xor_sync` | [`stages/06_warp_partitioning`](stages/06_warp_partitioning/kernel.cuh) |
| 7 | fp16 storage | `__half` Q/K/V, fp32 accumulation, `exp2f` with log₂e folded into the scale | [`stages/07_fp16_smem`](stages/07_fp16_smem/kernel.cuh) |
| 8 | Double buffering | `cp.async` prefetch of tile i+1 while tile i computes | [`stages/08_double_buffering`](stages/08_double_buffering/kernel.cuh) |
| 9 | WMMA | `QKᵀ` on tensor cores with 16×16×16 WMMA fragments | [`stages/09_wmma_qk`](stages/09_wmma_qk/kernel.cuh) |
| 10 | mma.sync | Both matmuls on `mma.sync` PTX, S and P in registers (in progress) | [`kernels/flash_attention_mma.cuh`](kernels/flash_attention_mma.cuh) |

Every stage is extracted verbatim from the commit that finished it, so `diff stages/0N… stages/0N+1…` shows exactly
one optimisation. Per-stage commits and profiler numbers: [`stages/README.md`](stages/README.md).

---

## 3. Results

Every stage re-extracted and benchmarked with one harness, one metric set and one methodology, across a
B_r × B_c ∈ {16, 32, 64, 128} × {16, 32, 64} sweep, and every configuration checked against an fp64 reference first.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/charts/progression_dark.png">
  <img alt="Best time per optimisation stage, 1 head and 4 heads: causal attention goes from 8.82 to 0.82 ms on 1 head and from 18.20 to 2.66 ms on 4 heads." src="benchmarks/charts/progression_light.png">
</picture>

| # | Stage | 1 head | 4 heads | Speedup (4 heads) |
|---|---|---|---|---|
| 2 | Causal masking | 8.82 ms (6.53) | — | — |
| 3 | + tile skipping | 7.39 ms (5.63) | — | — |
| 4 | + batched multi-head | 7.64 ms (5.80) | 18.20 ms (13.14) | baseline |
| 5 | `S` in registers | 3.05 ms (2.46) | 4.55 ms (3.40) | **4.00×** |
| 6 | Warp partitioning | 2.70 ms (2.11) | 5.26 ms (3.99) | 0.86× |
| 7 | fp16 storage | 2.16 ms (1.37) | 3.80 ms (2.86) | 1.38× |
| 8 | `cp.async` double buffering | 1.02 ms (0.77) | 2.74 ms (2.12) | **1.39×** |
| 9 | WMMA tensor cores for `QKᵀ` | **0.82 ms (0.58)** | **2.66 ms (1.88)** | 1.03× |

Nsight Compute duration at base clocks; boost-clock wall time in brackets. Stage 1 (non-causal only) runs 3.42 ms (2.68).

### Where the cycles went

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/charts/stalls_dark.png">
  <img alt="Average cycles per issued instruction by stall reason, stages 4 to 9, 4 heads: shared-memory waits dominate stage 4 (14.1 of 20.4 cycles); stage 6 adds 4.1 cycles of MIO throttle; stage 8 is lowest at 4.6." src="benchmarks/charts/stalls_light.png">
</picture>

### What the profiling showed

- **It's never memory-bound.** Peak DRAM utilisation across all 165 profiled configurations is **2.8%**. FlashAttention
  removes the HBM bottleneck by design, so every bottleneck here is on-chip: bank conflicts, latency, issue rate.
- **The causal mask cost 2.6×, and the mask wasn't why.** The causal build got 94 registers instead of 156, so nvcc
  stopped keeping each thread's Q row resident and re-read it from shared memory for every key: 512 extra loads per warp
  per tile, 8-way conflicted.
- **Halving the work saved 0%.** At 128×32 there are 32 blocks on 38 SMs and the last block needs every tile; the kernel
  ends when its slowest block does. Causal speedups come from many small blocks.
- **The biggest win (4×) was mostly a side effect.** Compile-time loop bounds moved `S` out of local memory as intended,
  and full unrolling also brought Q back into registers. Shared-memory stalls fell 12.9 cycles/inst; local-memory
  stalls 0.9.
- **Doubling occupancy made it slower.** Two threads per row put their K/V reads 128 B apart, one full lap of the
  banks, turning free broadcasts into 2-way conflicts (17% → 53%).
- **fp16 helped through the bank layout, not bandwidth.** 64 B half-rows land 16 banks apart: conflicts 53% → 16%,
  issue-slot use 33% → 72%.
- **Double buffering hid global latency almost completely.** Long-scoreboard stalls −96%, issue-slot use 81%.
- **Tensor cores halved the FMAs and bought 3%.** `QKᵀ` uses 3.6% of tensor-pipe capacity; scalar P·V and the round trip
  of S through shared memory dominate. That's what stage 10 removes.
- **Profiling caught a race.** The first WMMA kernel produced wrong output whenever a block had more than one warp;
  `compute-sanitizer --tool racecheck` confirmed a missing barrier (see the sequence diagram above).

### Tile size

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/charts/tiles_dark.png">
  <img alt="Heatmaps of every B_r × B_c tile relative to each stage's best, stages 4 to 9, 4 heads causal: the best tile moves from 128×32 in early stages to 64×16 and 32×16 at the end." src="benchmarks/charts/tiles_light.png">
</picture>

The best tile shrinks as the kernel improves: once per-tile work is cheap, more blocks (better causal load balance)
matter more. B_c = 64 is never competitive after stage 5 because of register pressure.

### Correctness

234 checks across all stages and tiles against fp64 CPU references. Worst kernel error is 8.4e-7 on the perf shapes and
2.6e-5 on the adversarial ragged batch; fp16 input rounding alone accounts for ~1e-3 against fp32.

Full write-ups, per-stage tables and tile sweeps: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

---

## 4. Current work and roadmap

### Stage 10: `mma.sync` with S in registers

WMMA fragments are opaque: NVIDIA doesn't document which lane holds which element, so stage 9 had to store S to shared
memory before it could take a row max. `mma.sync.m16n8k16` is the PTX underneath WMMA, and its register layout *is*
documented. Lane `L` owns rows `L/4` and `L/4 + 8`, columns `2(L%4)` and `+1`. That allows the softmax to run on the
accumulators directly, and because the accumulator (C) layout of two adjacent 16×8 S tiles equals the A-operand layout
of one 16×16 P slice, P feeds the second MMA without moving between lanes.

[`learning/mma_layout.cu`](learning/mma_layout.cu) is a one-warp test that pins the layout down against a CPU reference
before it's used in the kernel.

**Why S is still written to shared memory.** For now, `QKᵀ` runs on `mma.sync` but the accumulators are stored to a
per-block `S_smem` tile, and the stage 9 scalar softmax and P·V read them back. That tile is B_r × B_c and on-chip, not
the N × N matrix FlashAttention avoids. It's a temporary step so the new fragment code is verified on its own before the
softmax changes. It still costs a round trip of every score through shared memory (61% bank conflicts in stage 9), and it
goes away when the softmax runs on the accumulator registers and P feeds the second `mma.sync` directly.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Arial, Helvetica, sans-serif", "fontSize": "15px", "lineColor": "#64748b", "primaryTextColor": "#0f172a", "edgeLabelBackground": "#f8fafc", "clusterBkg": "#f8fafc", "clusterBorder": "#cbd5e1"}, "flowchart": {"curve": "basis", "nodeSpacing": 36, "rankSpacing": 52, "padding": 14}}}%%
flowchart TB
  subgraph NOW["Stage 10 · mma.sync"]
    direction LR
    A["<b>Layout test</b><br/>one warp, one mma"] --> B["<b>QKᵀ on mma.sync</b><br/>S via smem for now"]
    B --> C["<b>Q fragments</b><br/>loaded once"]
    C --> D["<b>Softmax in registers</b><br/>S never in smem"]
    D --> E["<b>P·V on mma.sync</b><br/>P from registers"]
  end

  subgraph NEXT["After stage 10"]
    direction LR
    F["<b>ldmatrix</b><br/>+ .trans for V"] --> G["<b>Swizzled smem</b><br/>no fragment conflicts"]
    H["<b>Skip-aware prefetch</b><br/>stop loading skipped tiles"]
  end

  NOW --> NEXT

  classDef done fill:#dcfce7,stroke:#15803d,stroke-width:1.5px,color:#052e16
  classDef todo fill:#dbeafe,stroke:#1d4ed8,stroke-width:1.5px,color:#172554
  classDef later fill:#f8fafc,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 4,color:#0f172a
  class A,B done
  class C,D,E todo
  class F,G,H later
  style NOW fill:#f8fafc,stroke:#cbd5e1
  style NEXT fill:#f8fafc,stroke:#cbd5e1
```

Green is done, blue is the rest of stage 10, dashed is next. Each step passes the correctness gate before the next begins.

### Known issue

The double-buffered loop prefetches tile i+1 before checking whether it'll be skipped, so every block loads every K/V
tile. Hardware counters show exactly 2× the necessary `cp.async` bytes. It's cheap today (DRAM under 3% utilised), but the
fix is to stop the loop at the block's last non-skipped tile.

### Roadmap

- [x] fp16 tile storage with fp32 accumulation
- [x] `cp.async` double buffering of the K/V tiles
- [x] Nsight Compute profiling of every stage
- [x] WMMA tensor-core `QKᵀ` prototype
- [x] `mma.sync` layout test and `QKᵀ` on `mma.sync`
- [ ] Softmax on the accumulators, S never in shared memory
- [ ] `P·V` on tensor cores
- [ ] `ldmatrix` / `ldmatrix.trans` fragment loads (stage 11)
- [ ] Swizzled shared-memory layouts (stage 12)
- [ ] Skip-aware prefetch
- [ ] Comparison against PyTorch SDPA's FlashAttention-2 backend (`benchmarks/sdpa_baseline.py`)

---

## 5. Repository layout

```
.
├── reference/                  # PyTorch: ground truth and the tiled recurrence
│   ├── attention.py            #   S = QKᵀ·scale, P = softmax(S), O = PV (+ causal)
│   ├── flash_attention.py      #   the (m, ℓ, O_acc) recurrence the kernels implement, with per-tile trace
│   ├── cases.py                #   hand-sized, adversarial, ragged, batched and fp16 test cases
│   ├── check.py                #   tiled reference vs manual attention vs SDPA
│   ├── dump_trace.py           #   .npz traces + .f32 fixtures for the CUDA harness
│   └── attention.ipynb         #   single- and multi-head exploration
├── stages/                     # every optimisation stage, verbatim from its commit
│   ├── README.md               #   index: commit, change, what profiling showed
│   └── 01_tiled … 09_wmma_qk/kernel.cuh
├── kernels/                    # the two endpoints
│   ├── flash_attention.cuh     #   finished scalar FA2 (stage 8): fp16, cp.async double buffering
│   └── flash_attention_mma.cuh #   stage 10, in progress: mma.sync tensor cores
├── learning/
│   └── mma_layout.cu           # one-warp m16n8k16 fragment-layout test
├── benchmarks/                 # one harness for every stage: gate, profile, time, charts
│   ├── README.md               #   method and how to reproduce
│   ├── RESULTS.md              #   full results and per-stage write-ups
│   ├── charts/                 #   the figures above (light and dark)
│   └── results/                #   correctness.csv, summary.csv, timing.csv
└── blog/
    └── outline.md              # outline for the write-up
```

---

## 6. Quick start

**Requirements:** an sm_86 GPU (change `-arch` in `benchmarks/build_all.sh` for others), CUDA 12.x, Python 3 with
PyTorch and NumPy for the fixtures, matplotlib for the charts, and Nsight Compute for profiling.

```bash
# 1. fixtures: PyTorch test cases -> matrices/, then fp64 CPU references -> benchmarks/fixtures/
(cd reference && python dump_trace.py)      # run from reference/: it writes ../matrices and traces/
bash benchmarks/make_fixtures.sh

# 2. build one binary per stage (stage 10 = the in-progress mma.sync kernel)
cd benchmarks
bash build_all.sh                           # every stage, ~10 min; or a subset: bash build_all.sh 8 10

# 3. correctness gate: every workload × tile -> results/correctness.csv
python run_gate.py                          # or one stage: python run_gate.py 10

# 4. run one configuration by hand (modes: check | profile | time)
./bin/bench_s10 --fixture fixtures/batch4_4096 --causal 1 --br 64 --bc 16 --mode time

# 5. profile every passing config, summarise, redraw the charts
python run_ncu.py && python summarize.py && python make_charts.py
```

Each run prints one CSV line: stage, shape, tile, max error against the fp64 reference, PASS / FAIL, and wall time.
Profiling needs access to GPU performance counters (run as administrator / root, or enable access for all users in the
NVIDIA driver settings). To see what any stage changed, diff it against the one before:
`diff stages/04_multihead/kernel.cuh stages/05_s_registers/kernel.cuh`.

---

## 7. References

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
