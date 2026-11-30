# Optimizations, one stage at a time

Every stage below is one change to the kernel, kept as the exact code that was measured
([`stages/`](../stages)). Each one was made because the profile of the stage before pointed at it, and each one
was checked against fp64 references before it was timed. Some made things worse; those are the most useful ones.

**How to read a stage.** The one-line summary says what changed and what it bought. The dropdown has four parts:
what the profiler showed *before*, what changed (with the code), the numbers, and the lesson.

**Workloads.** N = 4096, d = 64, the same for every stage:
**A0** is 1 head, non-causal; **A** is 1 head, causal; **B** is 4 heads, causal.
Times are Nsight Compute durations with the clock locked to base, for the best tile of each stage.

<details>
<summary>Method</summary>

- **Correctness first.** Every stage × workload × tile is checked against fp64 CPU references before it's profiled.
  fp16 stages compare against a reference built from the *same fp16-rounded inputs*, so storage rounding isn't
  mistaken for a bug. From stage 10, P is also rounded to fp16 for the second matmul, and the tolerance is twice the
  measured cost of that rounding (up to 2.8e-4), per fixture.
- **Profiling.** Nsight Compute, clocks locked to base, caches flushed, 1 warmup launch skipped and the median of 5
  profiled launches, the same 69 metrics (`benchmarks/metrics.txt`) for every configuration.
- **Wall time.** CUDA events at boost clocks, 3 separate processes × median of 50 launches, median of the three.
- **Run to run.** Two complete profiling runs agreed to within 1% on every hardware counter and within 5% on
  duration, so a time difference smaller than about 5% between stages isn't treated as real.
- **TFLOPS** count useful work only: 4·N²·d·H, halved for causal.
- **Tiles.** B_r ∈ {16, 32, 64, 128} × B_c ∈ {16, 32, 64}, minus anything over 48 KB of static shared memory.

</details>

## Summary

| # | Stage | What it does | A: 1 head, causal | B: 4 heads, causal |
|---|---|---|---:|---:|
| 1 | [Tiled](#1--tiled) | The first correct kernel: online softmax, one thread per query row | 3.43 ms¹ | — |
| 2 | [Causal mask](#2--causal-mask) | Hide future keys | 8.83 ms | — |
| 3 | [Tile skipping](#3--tile-skipping) | Don't compute tiles that are entirely in the future | 7.40 ms | — |
| 4 | [Multi-head](#4--multi-head) | Run every head and batch in one launch | 7.65 ms | 18.19 ms |
| 5 | [S in registers](#5--s-in-registers) | Keep the scores in registers instead of local memory | 3.07 ms | 4.60 ms |
| 6 | [Warp partitioning](#6--warp-partitioning) | Two threads per row instead of one | 2.72 ms | 5.11 ms |
| 7 | [fp16 storage](#7--fp16-storage) | Store Q, K, V in half precision | 2.16 ms | 3.83 ms |
| 8 | [Double buffering](#8--double-buffering) | Load the next tile while computing this one | 1.03 ms | 2.86 ms |
| 9 | [WMMA](#9--wmma-tensor-cores-for-qkᵀ) | First matmul on tensor cores | 0.831 ms | 2.73 ms |
| 10 | [mma.sync](#10--mmasync-both-matmuls-on-tensor-cores) | Both matmuls on tensor cores, softmax in registers | 0.351 ms | 1.07 ms |
| 11 | [Skip-aware prefetch](#11--skip-aware-prefetch) | Never load a tile that will be skipped | 0.342 ms | 1.01 ms |
| 12 | [Diagonal-only masking](#12--diagonal-only-masking) | Only mask the tiles that cross the diagonal | 0.340 ms | 0.995 ms |

¹ Stage 1 has no causal mask; this is A0 (non-causal).

---

## 1 · Tiled

The first complete FlashAttention-2 forward: correct, and leaving almost the whole GPU idle. **3.43 ms (A0).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** Each thread block owns B_r query rows and one thread owns one row. The block loads its Q tile into
shared memory once and streams every K/V tile through. Each thread keeps its row's running max, sum and
unnormalised output, and rescales them when a tile raises the max.

```cpp
float m = -INFINITY;
float ell = 0;
// ... per K/V tile:
float corr = expf(m - m_new);   // re-base earlier terms onto the new max
ell = corr * ell;
O_acc[v] *= corr;
```

**What the profiler showed** (128×32): 8.3% of the GPU's warp slots in use, 0.42 waves (32 blocks for 38 SMs), and
134 MB of local-memory traffic, because the score array `S[]` didn't fit in registers. DRAM read only 3.3 MB, which
is Q, K and V once; everything else came from L2.

- 4,096 threads on a chip that holds about 58,000.
- B_r is the thread count, so B_r = 16 means half-empty warps.

**Lesson.** Correct first, then find out how idle the GPU is.

**Left for later:** causal masking; `S[]` in local memory; one head only; fp32 storage; synchronous loads.

</details>

## 2 · Causal mask

Hiding future keys made the kernel **2.6× slower**, and the mask itself wasn't the reason. **8.83 ms (A).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** A `causal` template flag sets scores with key index > query index to −∞, plus a guard so a row
whose scores are all −∞ never computes `exp(−∞ − (−∞)) = NaN`.

```cpp
if (causal && k_idx > q_idx) S[col] = -INFINITY;
// ...
bool masked_out = (m_new == -INFINITY);   // whole row masked so far: skip the update
if (!masked_out) { /* online softmax update */ }
```

**What the profiler showed.** With `causal = false` it matched stage 1, so the unused mask was free. With
`causal = true` it did the same arithmetic and took 2.6× as long:

| 128×32 | non-causal | causal |
|---|---:|---:|
| Registers per thread | 156 | **94** |
| Shared loads per warp per tile | 1,040 | **1,536** |
| Bank-conflict rate | 17% | **78%** |
| Waiting on shared memory (cycles/instruction) | 0.46 | **8.3** |

1,040 loads is the Q row once (16) plus K (512) plus V (512). The causal build issues exactly 512 more: the Q row
re-loaded for every one of the 32 keys. With 94 registers instead of 156, the compiler stopped keeping Q resident.
Those reloads are also 8-way bank conflicts, because each lane reads its own row and rows are 256 B apart.

**Lesson.** A change in register allocation can cost more than the feature that triggered it. Count the loads.

**Left for later:** every masked tile is still loaded and computed.

</details>

## 3 · Tile skipping

Skipping tiles that are entirely in the future halved the work and, at the best tile from before, **saved 0%**.
**7.40 ms (A), 1.19× at a smaller tile.**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** A K/V tile is skipped when its first key comes after the block's last query. Every thread in the
block agrees, so there's no divergence.


```cpp
int lowest_kidx = B_c * iter;
bool skip = causal && lowest_kidx > highest_qidx;
if (skip) continue;
```

**What the profiler showed.** Instructions and FMAs halved, but at 128×32 the time didn't move (8.83 → 8.79 ms).
There are 32 blocks for 38 SMs, so every block has its own SM, and the last block (the bottom rows) needs every tile
anyway. The kernel ends when its slowest block does. At 64×32 there are 64 blocks, some SMs run two, and the shorter
blocks finally help: −20%.

**Lesson.** Halving the work doesn't halve the time if the slowest block still does all of it. Causal speedups come
from many small blocks.

**Left for later:** the stage-2 Q reloads.

</details>

## 4 · Multi-head

One launch now covers every head and batch, which made this the real baseline. **18.19 ms (B).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** The grid became (Q blocks × heads × batch) over a `[B, N, H, D]` layout, with per-block offsets.

```cpp
const size_t qk_off = ((size_t) b * (N * H * D_K)) + h * D_K;   // this block's batch and head
const int stride_n_qk = H * D_K;                                 // step between sequence positions
Q += qk_off;  K += qk_off;
```

**What the profiler showed.** About 3% overhead on one head. On four heads: 4× the work in 2× the time, since the
grid grew from 0.42 to 1.68 waves. Each instruction waited 20.4 cycles on average, 14.1 of them for shared memory;
77.6% of shared loads conflicted, and the schedulers issued in only 9% of cycles.

**Lesson.** More parallel work hides some waste, but none of it goes away.

</details>

## 5 · S in registers

The biggest jump in the ladder, **4.0×**, and mostly by accident. **4.60 ms (B).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** The score loop's bound became a compile-time constant and the loop was fully unrolled. Ragged tiles
are zero-padded and their extra columns masked, so every loop can run to `B_c`.

```cpp
// before: runtime bound, so S[] lives in local memory
for (int col = 0; col < cols; ++col) S[col] = ...;
// after: compile-time bound, S[] fits in registers
#pragma unroll
for (int col = 0; col < B_c; ++col) S[col] = ...;
```

**Numbers** (B, 128×32):

| | stage 4 | stage 5 |
|---|---:|---:|
| Local-memory loads | 277 MB | **0** |
| Shared loads per warp per tile | 1,536 | **1,040** |
| Bank-conflict rate | 77.6% | **17.3%** |
| Waiting on shared / global memory (cycles/instruction) | 14.1 / 2.4 | **1.2 / 1.4** |
| Issue-slot use | 9% | 35% |

Two fixes landed in one commit. The intended one moved `S` out of local memory. The accidental one: full unrolling
let the compiler keep the Q row in registers again, which undid stage 2. The stall data shows which mattered:
shared-memory stalls fell by 12.9 cycles per instruction, local-memory stalls by 0.9.

**Lesson.** Attribute a speedup with stall data, not with the commit message.

**Left for later:** registers grow with B_c (B_c = 64 needs 254 of the 255 allowed); still one thread per row.

</details>

## 6 · Warp partitioning

Doubling the threads per row doubled occupancy and made four heads **11% slower**. **5.11 ms (B).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** Two adjacent threads share each row. For QKᵀ each computes half of every dot product and they
combine with a shuffle; for P·V each owns half the output columns.

```cpp
int row_half = threadIdx.x % 2;
for (int k = row_half * (D_K / 2); k < row_half * (D_K / 2) + D_K / 2; ++k) { /* half the dot product */ }
S[col] += __shfl_xor_sync(__activemask(), S[col], 1);   // add the partner's half
```

**Numbers** (B, 128×32):

| | stage 5 | stage 6 |
|---|---:|---:|
| Achieved occupancy | 15.2% | **28.4%** |
| Issue-slot use | 34.5% | 33.1% |
| Bank-conflict rate | 17.3% | **53.0%** |
| Shared-memory queue full (cycles/instruction) | 0.38 | **4.08** |
| Time | 4.60 ms | **5.11 ms** |


**Why.** The two threads' halves of a row are 32 floats apart. 32 floats is 128 bytes, exactly one lap of the 32
shared-memory banks, so both halves map to the same bank and what used to be a free broadcast became a 2-way
conflict. The extra warps then queued on the same shared-memory pipe. It did help where stage 5 had half-empty warps:
16×16 went from 26.7 to 13.4 ms.

**Lesson.** More occupancy doesn't help if the extra warps can't issue.

</details>

## 7 · fp16 storage

Half-precision storage helped, and not for the reason you'd guess: it fixed the bank conflicts. **3.83 ms (B), 1.33×.**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** Q, K and V are stored as `__half`; all math and accumulation stay fp32. The scale also absorbed
log₂e so `expf` could become the faster `exp2f`.

```cpp
float scale = rsqrtf((float)D_K) * 1.4426950408889634f;   // 1/√d and log2(e) in one multiply
acc += __half2float(Qs[row_idx * D_K + k]) * __half2float(Ks[col * D_K + k]);
float P = exp2f(S[col] - m_new);
```

**What the profiler showed** (B, 128×32): conflicts 53% → **16%**, shared-memory queue stalls 4.08 → 0.04, issue-slot
use 33% → **71%**. In fp16 a half-row is 64 bytes, so stage 6's two halves now land 16 banks apart. DRAM traffic
halved too, but DRAM was never above 3% busy, so that didn't matter. Instruction count actually rose, from the
half → float conversions.

**Precision.** About 1e-3 against true fp32, all of it from rounding the inputs.

**Lesson.** fp16 helped through the bank layout, not bandwidth.

</details>

## 8 · Double buffering

Loading the next tile while computing this one hid global-memory latency almost completely. **2.86 ms (B),
1.03 ms (A).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** Two K/V buffers in shared memory. Each iteration starts an asynchronous copy (`cp.async`) of tile
i+1 into the other buffer, then waits only for tile i.

```cpp
__pipeline_memcpy_async(&Ks[(iter + 1) % 2][row * D_K + col], &K[g_row * stride_n_qk + col], 16);
__pipeline_commit();
__pipeline_wait_prior(1);   // everything but the newest copy has landed: tile i is ready
```

**What the profiler showed** (B, 64×16): stalls waiting on global memory fell from 1.26 to 0.055 cycles per
instruction (−96%), and the schedulers issued in **81%** of cycles, the highest of the scalar kernels. One head gained
most (2.1×), because it had the fewest warps to hide latency with.

**Bug the counters found.** Tile i+1 was prefetched *before* the skip check, so causal blocks loaded every tile: on
four heads exactly 268,435,456 bytes of copies, twice what's needed. Fixed in stage 11.

**Lesson.** Double buffering worked exactly as designed; after this stage every bottleneck is on-chip.

</details>

## 9 · WMMA tensor cores for QKᵀ

Tensor cores halved the arithmetic and bought **5%** on four heads, within run-to-run noise. **2.73 ms (B),
0.83 ms (A).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** QKᵀ runs on tensor cores through the `wmma` API, 16×16×16 at a time; each warp owns 16 query rows.
WMMA doesn't say which thread holds which result, so S is written to shared memory before the scalar softmax and P·V.

```cpp
wmma::load_matrix_sync(k_frag, &Ks[iter % 2][i * 16 * D_K + k], D_K);   // col-major: Kᵀ for free
wmma::mma_sync(s_frag[i], q_frag, k_frag, s_frag[i]);
wmma::store_matrix_sync(&S_smem[warp_row_base * B_c + i * 16], s_frag[i], B_c, wmma::mem_row_major);
```

**The race.** The first version dropped the end-of-loop `__syncthreads()`, so with more than one warp per block the
next tile's copy overwrote K/V that slower warps were still reading (error up to 0.29). Profiling surfaced the wrong
output; `compute-sanitizer --tool racecheck` confirmed about 10,000 hazards. Only the fixed version is benchmarked.

**Numbers** (B, 32×16):

| | stage 8 | stage 9 |
|---|---:|---:|
| FMAs executed | 4.34 G | **2.17 G** |
| Tensor-pipe use | 0% | 3.7% |
| Bank-conflict rate | 25% | **61%** |

**Why so little.** P·V, the other half of the work, was still scalar, and every score now made a round trip through
shared memory with conflicting row reads.

**Lesson.** Speeding up half the work can't beat the half you left alone.

</details>

## 10 · mma.sync: both matmuls on tensor cores

Both matmuls on tensor cores, the softmax on the accumulator registers, and S never leaves registers.
**1.07 ms (B), 0.351 ms (A): 2.6× and 2.4×**, the second-biggest step in the ladder.

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** `mma.sync.m16n8k16` is the PTX instruction underneath WMMA, and unlike WMMA its register layout is
documented: lane L holds rows L/4 and L/4 + 8, columns 2·(L%4) and +1. Built in gated steps:

1. A one-warp layout test against a CPU reference, to pin the register layout down.
2. QKᵀ on `mma.sync`, S still stored for the old softmax.
3. Q fragments loaded into registers once, before the K/V loop.
4. Masking and the row max on the accumulators: a row is spread over 4 lanes (a "quad"), so its max takes two
   shuffles, and ℓ stays a per-lane partial sum until one reduction at the end.
5. P·V on `mma.sync`: two adjacent S tiles have exactly the register layout of one P fragment, so P is packed to fp16
   in place and fed straight into the second matmul.


```cpp
// P fragment for keys 16kc..16kc+15: already in this lane's registers (C layout == A layout)
p[0] = pack_f2h2(S_acc[2 * kc][0],     S_acc[2 * kc][1]);       // row g,     keys 2t, 2t+1
p[1] = pack_f2h2(S_acc[2 * kc][2],     S_acc[2 * kc][3]);       // row g + 8
p[2] = pack_f2h2(S_acc[2 * kc + 1][0], S_acc[2 * kc + 1][1]);   // row g,     keys 2t+8, 2t+9
p[3] = pack_f2h2(S_acc[2 * kc + 1][2], S_acc[2 * kc + 1][3]);   // row g + 8
mma_16816(O_acc[v], p, b0, b1);
```

**Precision.** Rounding P to fp16 for the second matmul (as FA2 does) costs up to 2.8e-4 by itself; the gate
tolerance is twice that, measured per fixture.

**Numbers** (B; stage 9 at its best tile 32×16, stage 10 at its best tile 64×64):

| | stage 9 | stage 10 |
|---|---:|---:|
| Instructions executed | 232 M | **44 M** |
| fp32 FMAs | 2.17 G | **7.4 M** |
| Tensor-pipe use | 3.7% | **18.2%** |
| Shared-memory load instructions | 21.6 M | **8.0 M** |
| Bank-conflict rate | 61% | **75%** |
| Issue-slot use | 51% | **24%** |
| Top stall: shared-memory queue full (cycles/instruction) | 0.85 | **3.37** |
| Time | 2.73 ms | **1.07 ms** |

5× fewer instructions bought 2.6×, not 5×. The schedulers now issue in only a quarter of cycles, and the biggest
stall is the shared-memory queue. Each K fragment load has 8 lanes reading the same column of 8 different rows, and
with 64 halves per row the rows are 128 bytes apart, one full lap of the banks, so the 8 lanes hit one bank (the V
gather is 4-way for the same reason). On average a shared load takes 4.3 passes where a conflict-free one takes 1. It's 29% of the card's fp16 tensor peak.

The best tile also grew back, from 32×16 to 64×64. S in mma fragments costs a fixed number of registers per 8 keys
(126 at 64×64), not the per-row arrays that made B_c = 64 spill in the scalar stages, and a bigger tile reloads K/V
fewer times.

**Lesson.** Moving the math to tensor cores moves the bottleneck to feeding them. The fragment loads are the next
target, and `ldmatrix` and a swizzled layout (stages 13–14) are the standard fix.

</details>

## 11 · Skip-aware prefetch

Causal blocks stop at the diagonal, so tiles that would be skipped are never loaded. Half the K/V copies, **5%
faster on four heads**. **1.01 ms (B), 0.342 ms (A).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** Fully masked tiles are always at the end of a block's loop, because keys only grow. So the loop
bound does the skipping, and the prefetch uses the same bound:

```cpp
int n_tiles = causal ? min(T_c, highest_qidx / B_c + 1) : T_c;
for (int iter = 0; iter < n_tiles; ++iter) {
    if (iter + 1 < n_tiles) { /* prefetch tile iter + 1 */ }
```

Output is bit-identical to stage 10. The prediction to check: causal K/V traffic halves, and the time drops only if
stage 10 was still waiting on loads.

**Numbers** (B, 64×64):

| | stage 10 | stage 11 |
|---|---:|---:|
| `cp.async` bytes | 268,435,456 | **136,314,880** |
| L2 traffic | 279 MB | **147 MB** |
| Instructions executed | 44.1 M | **35.3 M** |
| Waiting on global memory (cycles/instruction) | 0.66 | 0.68 |
| Time | 1.066 ms | **1.009 ms** |

The copies dropped to 65/128 of stage 10's: block i now loads tiles 0 to i, and the diagonal tile is still loaded.
That fixes the bug stage 8's counters found. Waiting on global memory didn't change, so stage 10 wasn't stalled on
those loads; the gain is the instructions and L2 traffic they cost. One head gained 2.6%. Non-causal (A0) didn't
change (0.438 → 0.439 ms), which it shouldn't: there's nothing to skip.

**Lesson.** A load whose latency is already hidden still costs instructions and bandwidth.

</details>

## 12 · Diagonal-only masking

Only tiles that cross the diagonal, or run past the end of the sequence, pay for the per-element mask. 8% fewer
instructions and **no measurable speedup**. **0.995 ms (B), 0.340 ms (A).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** Since stage 2, every tile computed a key index, two compares and a select for every score, even
though only the diagonal tile can contain a masked score. One block-uniform check per tile now picks the masked loop
or a scale-only loop:

```cpp
bool needs_mask = ((iter + 1) * B_c > N)                                   // ragged last tile
               || (causal && (iter + 1) * B_c - 1 > blockIdx.x * B_r);    // tile's last key past the block's first query
```

FlashAttention-2 does this; this kernel didn't for ten stages, because the output was always right.

**Numbers** (64×64):

| | stage 11 | stage 12 |
|---|---:|---:|
| Instructions executed, B | 35.3 M | **32.5 M** |
| Issue-slot use, B | 20.8% | 19.1% |
| Shared-memory queue full, B (cycles/instruction) | 4.71 | 5.05 |
| Time, B | 1.009 ms | 0.995 ms |
| Time, A | 0.342 ms | 0.342 ms |
| Time, A0 (non-causal) | 0.439 ms | 0.441 ms |

Output is bit-identical to stage 11 on all 84 checks. The instructions went away (−8% causal, −6.5% non-causal,
where only the ragged last tile needs the bounds check now), but the time moved by about 1%, within noise either
way. The schedulers were issuing in only a fifth of cycles, so they had room for those instructions; the warps were
queued on shared memory, and that queue got slightly longer.

**Lesson.** Cutting instructions only helps when issuing them is the bottleneck. Here it's the shared-memory pipe,
which is what stages 13–14 go after.

</details>

---

## The library version

[`kernels/fa2.cuh`](../kernels/fa2.cuh) is stage 12 made general: runtime head count and softmax scale, head dims
32 / 64 / 128, fp16 and bf16 inputs, and output in the input dtype. It's what the `fa2` PyTorch extension builds, and
what [`benchmarks/compare_sdpa.py`](../benchmarks/compare_sdpa.py) and
[`benchmarks/n_sweep.py`](../benchmarks/n_sweep.py) compare against PyTorch. No configuration spills registers; d = 128
peaks at 166 per thread.

<details>
<summary>Against PyTorch SDPA's FlashAttention-2 (same process, same tensors)</summary>

B = 1, H = 8; the ratio is SDPA's time over ours (below 1 means SDPA is faster). From `results/sdpa_compare.csv`.

| head dim | causal | fp16, N = 1024 | fp16, N = 4096 | bf16, N = 1024 | bf16, N = 4096 |
|---|---|---:|---:|---:|---:|
| 32 | no | 1.08 | 0.72 | 1.32 | 0.72 |
| 32 | yes | 1.53 | 0.77 | 1.48 | 0.77 |
| 64 | no | 0.78 | 0.50 | 0.78 | 0.51 |
| 64 | yes | 0.82 | 0.56 | 0.81 | 0.56 |
| 128 | no | 0.52 | 0.49 | 0.57 | 0.49 |
| 128 | yes | 0.54 | 0.46 | 0.52 | 0.47 |

SDPA is faster everywhere except head dim 32 at N = 1024, the smallest problem here, where both take under 0.1 ms.
Errors against fp64 match SDPA's to within rounding in every configuration. The gap grows with head dim, because the
fragment loads from shared memory grow with it, and those are what `ldmatrix` and swizzling address.

</details>

<details>
<summary>At real model sizes (GPT-2 small, Llama-2 7B attention shapes)</summary>

fp16, same method as above. From `results/model_shapes.csv` (`benchmarks/model_shapes.py`).

| Model shape | Causal | This kernel | SDPA | SDPA / ours |
|---|---|---:|---:|---:|
| GPT-2 small: batch 8, 12 heads, d = 64, N = 1024 | yes | 0.91 ms (14.1 TF) | 0.48 ms (26.7 TF) | 0.53 |
| GPT-2 small: batch 8, 12 heads, d = 64, N = 1024 | no | 1.56 ms (16.5 TF) | 0.79 ms (32.5 TF) | 0.51 |
| GPT-2 small: batch 8, 12 heads, d = 64, N = 2048 | yes | 3.27 ms (15.8 TF) | 1.66 ms (31.1 TF) | 0.51 |
| GPT-2 small: batch 8, 12 heads, d = 64, N = 2048 | no | 6.05 ms (17.0 TF) | 2.99 ms (34.5 TF) | 0.49 |
| Llama-2 7B: batch 2, 32 heads, d = 128, N = 2048 | yes | 4.56 ms (15.1 TF) | 2.10 ms (32.8 TF) | 0.46 |
| Llama-2 7B: batch 2, 32 heads, d = 128, N = 2048 | no | 8.16 ms (16.8 TF) | 3.95 ms (34.8 TF) | 0.48 |
| Llama-2 7B: batch 1, 32 heads, d = 128, N = 4096 | yes | 9.04 ms (15.2 TF) | 4.15 ms (33.1 TF) | 0.46 |
| Llama-2 7B: batch 1, 32 heads, d = 128, N = 4096 | no | 16.11 ms (17.1 TF) | 7.90 ms (34.8 TF) | 0.49 |

At 12–32 heads the GPU has many more blocks to schedule than on the 4-head ladder workload, and the ratio barely
moves (0.46–0.53×), so the gap isn't a small-workload artifact.

</details>

## Tile sweeps

ncu ms for every B_r × B_c. — means not run (over 48 KB of shared memory, or not applicable).

<details>
<summary>A0: 1 head, non-causal</summary>

| Stage | 16×16 | 16×32 | 16×64 | 32×16 | 32×32 | 32×64 | 64×16 | 64×32 | 64×64 | 128×16 | 128×32 | 128×64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 14.41 | 28.10 | 55.10 | 8.26 | 8.08 | 15.97 | 5.02 | 4.89 | 4.82 | 3.65 | **3.43** | — |
| 2 | 14.48 | 28.12 | 55.28 | 8.27 | 8.11 | 16.01 | 5.04 | 4.90 | 4.85 | 3.67 | **3.45** | — |
| 3 | 14.45 | 28.05 | 53.30 | 8.24 | 8.10 | 15.92 | 5.03 | 4.89 | 4.84 | 3.66 | **3.44** | — |
| 4 | 14.52 | 28.24 | 53.96 | 8.32 | 8.17 | 16.09 | 5.07 | 4.93 | 4.87 | 3.68 | **3.47** | — |
| 5 | 14.57 | 24.40 | 48.18 | 7.93 | 7.79 | 16.85 | 4.55 | 4.47 | 5.69 | 3.14 | **2.92** | — |
| 6 | 7.52 | 11.90 | 21.47 | 4.48 | 4.26 | 7.49 | 2.88 | **2.69** | 2.75 | 2.94 | 2.74 | — |
| 7 | 7.01 | 6.94 | 14.80 | 4.01 | 3.94 | 5.40 | 2.55 | 2.43 | 3.79 | 2.28 | **2.13** | 3.10 |
| 8 | 1.53 | 2.46 | 9.47 | 1.48 | 1.33 | 4.76 | 1.47 | 1.31 | 2.36 | 1.54 | **1.31** | 2.42 |
| 9 | **1.185** | 1.902 | 3.530 | 1.189 | 1.423 | 2.347 | 1.186 | 1.384 | — | 1.293 | 1.441 | — |
| 10 | 0.552 | 0.817 | 1.239 | 0.504 | 0.490 | 0.571 | 0.481 | 0.459 | 0.456 | 0.497 | 0.457 | **0.438** |
| 11 | 0.554 | 0.817 | 1.239 | 0.503 | 0.489 | 0.571 | 0.481 | 0.460 | 0.457 | 0.497 | 0.456 | **0.439** |
| 12 | 0.554 | 0.834 | 1.240 | 0.502 | 0.491 | 0.566 | 0.480 | 0.457 | 0.462 | 0.498 | 0.456 | **0.441** |

</details>

<details>
<summary>A: 1 head, causal</summary>

| Stage | 16×16 | 16×32 | 16×64 | 32×16 | 32×32 | 32×64 | 64×16 | 64×32 | 64×64 | 128×16 | 128×32 | 128×64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 18.11 | 31.81 | 58.98 | 12.02 | 12.00 | 21.48 | 9.12 | 9.33 | 9.82 | 8.86 | **8.83** | — |
| 3 | 15.95 | 16.69 | 24.19 | 10.65 | 10.60 | 12.18 | 7.46 | **7.40** | 7.51 | 8.85 | 8.79 | — |
| 4 | 17.47 | 18.58 | 26.39 | 11.14 | 11.12 | 13.46 | 7.70 | **7.65** | 7.80 | 8.98 | 9.58 | — |
| 5 | 14.19 | 15.31 | 24.41 | 7.75 | 7.90 | 9.75 | 4.50 | 4.55 | 5.65 | 3.07 | **3.07** | — |
| 6 | 7.16 | 7.94 | 11.46 | 4.06 | 4.20 | 4.71 | **2.72** | 2.76 | 2.75 | 2.93 | 2.83 | — |
| 7 | 7.06 | 7.38 | 8.19 | 4.07 | 4.19 | 5.91 | 2.62 | 2.54 | 3.78 | 2.31 | **2.16** | 3.08 |
| 8 | 1.208 | 1.869 | 5.523 | **1.032** | 1.248 | 3.337 | 1.054 | 1.274 | 2.283 | 1.376 | 1.338 | 2.389 |
| 9 | 0.949 | 1.379 | 2.389 | **0.831** | 0.958 | 1.727 | 0.950 | 1.085 | — | 1.299 | 1.470 | — |
| 10 | 0.499 | 0.678 | 1.001 | 0.419 | 0.360 | 0.451 | 0.415 | 0.370 | **0.351** | 0.521 | 0.462 | 0.438 |
| 11 | 0.483 | 0.523 | 0.728 | 0.404 | 0.343 | 0.401 | 0.412 | 0.362 | **0.342** | 0.524 | 0.462 | 0.439 |
| 12 | 0.476 | 0.523 | 0.729 | 0.396 | **0.340** | 0.406 | 0.401 | 0.354 | 0.342 | 0.517 | 0.451 | 0.444 |

</details>

<details>
<summary>B: 4 heads, causal</summary>

| Stage | 16×16 | 16×32 | 16×64 | 32×16 | 32×32 | 32×64 | 64×16 | 64×32 | 64×64 | 128×16 | 128×32 | 128×64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 35.72 | 49.60 | 85.47 | 23.33 | 25.49 | 35.31 | 21.13 | 20.20 | 21.24 | 21.77 | **18.19** | — |
| 5 | 26.72 | 40.59 | 75.86 | 12.55 | 14.07 | 27.10 | 5.99 | 7.00 | 10.34 | 4.67 | **4.60** | — |
| 6 | 13.42 | 20.55 | 36.76 | 6.98 | 7.77 | 13.07 | 5.79 | 6.24 | 5.79 | 5.69 | **5.11** | — |
| 7 | 9.46 | 12.50 | 20.58 | 4.86 | 6.08 | 9.76 | **3.83** | 4.47 | 5.72 | 4.15 | 4.10 | 6.52 |
| 8 | 3.53 | 4.84 | 18.15 | 3.08 | 3.30 | 9.49 | **2.86** | 3.03 | 5.41 | 3.58 | 2.93 | 5.58 |
| 9 | 3.10 | 4.43 | 7.96 | **2.73** | 3.19 | 4.73 | 2.80 | 3.26 | — | 3.20 | 3.55 | — |
| 10 | 1.525 | 1.911 | 3.390 | 1.122 | 1.176 | 1.426 | 1.095 | 1.073 | **1.066** | 1.232 | 1.121 | 1.152 |
| 11 | 1.251 | 1.525 | 2.406 | 1.033 | 1.037 | 1.150 | 1.033 | 1.037 | **1.009** | 1.267 | 1.089 | 1.072 |
| 12 | 1.229 | 1.491 | 2.374 | 1.061 | 1.048 | 1.169 | 1.059 | 1.050 | **0.995** | 1.268 | 1.075 | 1.055 |

</details>

<details>
<summary>Precision per stage</summary>

| Stages | Inputs | Max error against its reference | Against true fp32 |
|---|---|---:|---:|
| 1–6 | fp32 | ≤ 6.0e-7 | ≤ 6.0e-7 |
| 7–9 | fp16 | ≤ 8.4e-7 | ~1.0e-3 (input rounding) |
| 10–12 | fp16, P rounded to fp16 | ≤ 2.8e-4 | ~1.0e-3 |

From `benchmarks/results/precision.csv`.

</details>

<details>
<summary>The best tile shrinks, then grows back</summary>

128×32 wins in the scalar stages, then 32×16 or 64×16 by stages 7–9. Once each tile is cheap, more blocks (and so
better load balance across the causal triangle) matter more than reuse per block, and B_c = 64 isn't competitive in
the scalar stages because the per-row score array needs too many registers. With `mma.sync` (stages 10–12) the scores
live in fixed-size fragments, registers stop growing with B_c, and 64×64 wins on causal (128×64 non-causal): fewer
K/V reloads per query, half the L2 traffic of 32×32.

</details>
