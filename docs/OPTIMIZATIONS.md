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
- **TFLOPS** count useful work only: 4·N²·d·H, halved for causal.
- **Tiles.** B_r ∈ {16, 32, 64, 128} × B_c ∈ {16, 32, 64}, minus anything over 48 KB of static shared memory.

</details>

## Summary

| # | Stage | What it does | A: 1 head, causal | B: 4 heads, causal |
|---|---|---|---:|---:|
| 1 | [Tiled](#1--tiled) | The first correct kernel: online softmax, one thread per query row | 3.42 ms¹ | — |
| 2 | [Causal mask](#2--causal-mask) | Hide future keys | 8.82 ms | — |
| 3 | [Tile skipping](#3--tile-skipping) | Don't compute tiles that are entirely in the future | 7.39 ms | — |
| 4 | [Multi-head](#4--multi-head) | Run every head and batch in one launch | 7.64 ms | 18.20 ms |
| 5 | [S in registers](#5--s-in-registers) | Keep the scores in registers instead of local memory | 3.05 ms | 4.55 ms |
| 6 | [Warp partitioning](#6--warp-partitioning) | Two threads per row instead of one | 2.70 ms | 5.26 ms |
| 7 | [fp16 storage](#7--fp16-storage) | Store Q, K, V in half precision | 2.16 ms | 3.80 ms |
| 8 | [Double buffering](#8--double-buffering) | Load the next tile while computing this one | 1.02 ms | 2.74 ms |
| 9 | [WMMA](#9--wmma-tensor-cores-for-qkᵀ) | First matmul on tensor cores | 0.82 ms | 2.66 ms |
| 10 | [mma.sync](#10--mmasync-both-matmuls-on-tensor-cores) | Both matmuls on tensor cores, softmax in registers | ² | ² |
| 11 | [Skip-aware prefetch](#11--skip-aware-prefetch) | Never load a tile that will be skipped | ² | ² |
| 12 | [Diagonal-only masking](#12--diagonal-only-masking) | Only mask the tiles that cross the diagonal | ² | ² |

¹ Stage 1 has no causal mask; this is A0 (non-causal). ² Profiled in the current run; filled in when it finishes.

---

## 1 · Tiled

The first complete FlashAttention-2 forward: correct, and leaving almost the whole GPU idle. **3.42 ms (A0).**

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
134 MB of local-memory traffic, because the score array `S[]` didn't fit in registers. DRAM read only 3.2 MB, which
is Q, K and V once; everything else came from L2.

- 4,096 threads on a chip that holds about 58,000.
- B_r is the thread count, so B_r = 16 means half-empty warps.

**Lesson.** Correct first, then find out how idle the GPU is.

**Left for later:** causal masking; `S[]` in local memory; one head only; fp32 storage; synchronous loads.

</details>

## 2 · Causal mask

Hiding future keys made the kernel **2.6× slower**, and the mask itself wasn't the reason. **8.82 ms (A).**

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
**7.39 ms (A), 1.19× at a smaller tile.**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** A K/V tile is skipped when its first key comes after the block's last query. Every thread in the
block agrees, so there's no divergence.


```cpp
int lowest_kidx = B_c * iter;
bool skip = causal && lowest_kidx > highest_qidx;
if (skip) continue;
```

**What the profiler showed.** Instructions and FMAs halved, but at 128×32 the time didn't move (8.82 → 8.78 ms).
There are 32 blocks for 38 SMs, so every block has its own SM, and the last block (the bottom rows) needs every tile
anyway. The kernel ends when its slowest block does. At 64×32 there are 64 blocks, some SMs run two, and the shorter
blocks finally help: −20%.

**Lesson.** Halving the work doesn't halve the time if the slowest block still does all of it. Causal speedups come
from many small blocks.

**Left for later:** the stage-2 Q reloads.

</details>

## 4 · Multi-head

One launch now covers every head and batch, which made this the real baseline. **18.20 ms (B).**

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

The biggest jump in the ladder, **4.0×**, and mostly by accident. **4.55 ms (B).**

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

Doubling the threads per row doubled occupancy and made four heads **16% slower**. **5.26 ms (B).**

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
| Achieved occupancy | 15.3% | **28.6%** |
| Issue-slot use | 34.6% | 33.1% |
| Bank-conflict rate | 17.3% | **53.0%** |
| Shared-memory queue full (cycles/instruction) | 0.37 | **4.08** |
| Time | 4.55 ms | **5.26 ms** |


**Why.** The two threads' halves of a row are 32 floats apart. 32 floats is 128 bytes, exactly one lap of the 32
shared-memory banks, so both halves map to the same bank and what used to be a free broadcast became a 2-way
conflict. The extra warps then queued on the same shared-memory pipe. It did help where stage 5 had half-empty warps:
16×16 went from 26.6 to 13.3 ms.

**Lesson.** More occupancy doesn't help if the extra warps can't issue.

</details>

## 7 · fp16 storage

Half-precision storage helped, and not for the reason you'd guess: it fixed the bank conflicts. **3.80 ms (B), 1.38×.**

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
use 33% → **72%**. In fp16 a half-row is 64 bytes, so stage 6's two halves now land 16 banks apart. DRAM traffic
halved too, but DRAM was never above 3% busy, so that didn't matter. Instruction count actually rose, from the
half → float conversions.

**Precision.** About 1e-3 against true fp32, all of it from rounding the inputs.

**Lesson.** fp16 helped through the bank layout, not bandwidth.

</details>

## 8 · Double buffering

Loading the next tile while computing this one hid global-memory latency almost completely. **2.74 ms (B),
1.02 ms (A).**

<details>
<summary>Profile, change, numbers, lesson</summary>

**What changed.** Two K/V buffers in shared memory. Each iteration starts an asynchronous copy (`cp.async`) of tile
i+1 into the other buffer, then waits only for tile i.

```cpp
__pipeline_memcpy_async(&Ks[(iter + 1) % 2][row * D_K + col], &K[g_row * stride_n_qk + col], 16);
__pipeline_commit();
__pipeline_wait_prior(1);   // everything but the newest copy has landed: tile i is ready
```

**What the profiler showed** (B, 64×16): stalls waiting on global memory fell from 1.27 to 0.055 cycles per
instruction (−96%), and the schedulers issued in **81%** of cycles, the highest of the scalar kernels. One head gained
most (2.1×), because it had the fewest warps to hide latency with.

**Bug the counters found.** Tile i+1 was prefetched *before* the skip check, so causal blocks loaded every tile: on
four heads exactly 268,435,456 bytes of copies, twice what's needed. Fixed in stage 11.

**Lesson.** Double buffering worked exactly as designed; after this stage every bottleneck is on-chip.

</details>

## 9 · WMMA tensor cores for QKᵀ

Tensor cores halved the arithmetic and bought **3%**. **2.66 ms (B), 0.82 ms (A).**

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
| Tensor-pipe use | 0% | 3.6% |
| Bank-conflict rate | 25% | **61%** |

**Why so little.** P·V, the other half of the work, was still scalar, and every score now made a round trip through
shared memory with conflicting row reads.

**Lesson.** Speeding up half the work can't beat the half you left alone.

</details>

## 10 · mma.sync: both matmuls on tensor cores

Both matmuls on tensor cores, the softmax on the accumulator registers, and S never leaves registers. *(numbers from
the current profile run)*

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

**Numbers / lesson:** *(from the current profile run)*

</details>

## 11 · Skip-aware prefetch

Causal blocks stop at the diagonal, so tiles that would be skipped are never loaded. *(numbers from the current
profile run)*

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

**Numbers / lesson:** *(from the current profile run)*

</details>

## 12 · Diagonal-only masking

Only tiles that cross the diagonal, or run past the end of the sequence, pay for the per-element mask. *(numbers from
the current profile run)*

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

**Numbers / lesson:** *(from the current profile run)*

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

B = 1, H = 8; ratio is SDPA's time over ours (below 1 means SDPA is faster). From `results/sdpa_compare.csv`.

| head dim | dtype | causal | N = 1024 | N = 4096 |
|---|---|---|---:|---:|
| 32 | fp16 | no | 0.93 | 0.69 |
| 32 | fp16 | yes | 0.98 | 0.74 |
| 64 | fp16 | no | 0.79 | 0.51 |
| 64 | fp16 | yes | 0.70 | 0.54 |
| 128 | fp16 | no | 0.50 | 0.49 |
| 128 | fp16 | yes | 0.51 | 0.46 |
| 64 | bf16 | yes | 0.80 | 0.57 |

Errors against fp64 match SDPA's to within rounding in every configuration. The gap grows with head dim; it's the
shared-memory fragment loads that `ldmatrix` and swizzling address.

</details>

## Tile sweeps

ncu ms for every B_r × B_c. — means not run (over 48 KB of shared memory, or not applicable).

<details>
<summary>A0: 1 head, non-causal</summary>

| Stage | 16×16 | 16×32 | 16×64 | 32×16 | 32×32 | 32×64 | 64×16 | 64×32 | 64×64 | 128×16 | 128×32 | 128×64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 14.37 | 27.96 | 53.45 | 8.22 | 8.06 | 15.93 | 5.01 | 4.88 | 4.81 | 3.64 | **3.42** | — |
| 2 | 14.41 | 28.03 | 53.17 | 8.25 | 8.57 | 15.98 | 5.03 | 4.89 | 4.84 | 3.66 | **3.44** | — |

</details>

<details>
<summary>A: 1 head, causal</summary>

| Stage | 16×16 | 16×32 | 16×64 | 32×16 | 32×32 | 32×64 | 64×16 | 64×32 | 64×64 | 128×16 | 128×32 | 128×64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 18.02 | 31.67 | 58.93 | 11.99 | 11.98 | 21.43 | 9.11 | 9.27 | 9.81 | 8.85 | **8.82** | — |
| 3 | 15.91 | 16.62 | 24.13 | 10.62 | 10.58 | 12.14 | 7.44 | **7.39** | 7.47 | 8.84 | 8.78 | — |
| 4 | 16.93 | 18.02 | 26.23 | 11.11 | 11.07 | 12.83 | 7.68 | **7.64** | 7.74 | 8.96 | 8.95 | — |
| 5 | 14.13 | 15.26 | 23.66 | 7.73 | 7.90 | 9.74 | 4.48 | 4.53 | 5.64 | 3.07 | **3.05** | — |
| 6 | 7.13 | 7.91 | 11.43 | 4.04 | 4.19 | 4.69 | **2.70** | 2.75 | 2.73 | 2.91 | 2.81 | — |
| 7 | 7.03 | 7.35 | 8.14 | 4.05 | 4.17 | 5.37 | 2.61 | 2.54 | 3.76 | 2.30 | **2.15** | 3.07 |
| 8 | 1.18 | 1.85 | 5.50 | **1.02** | 1.23 | 3.30 | 1.05 | 1.26 | 2.27 | 1.37 | 1.33 | 2.37 |
| 9 | 0.93 | 1.36 | 2.39 | **0.82** | 0.95 | 1.71 | 0.94 | 1.07 | — | 1.28 | 1.45 | — |

</details>

<details>
<summary>B: 4 heads, causal</summary>

| Stage | 16×16 | 16×32 | 16×64 | 32×16 | 32×32 | 32×64 | 64×16 | 64×32 | 64×64 | 128×16 | 128×32 | 128×64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 34.53 | 48.35 | 83.60 | 23.11 | 23.86 | 35.52 | 19.00 | 18.55 | 21.04 | 21.19 | **18.20** | — |
| 5 | 26.56 | 39.49 | 75.69 | 12.51 | 13.96 | 25.78 | 5.94 | 6.92 | 10.32 | 4.62 | **4.55** | — |
| 6 | 13.30 | 20.38 | 36.54 | 6.95 | 7.76 | 12.83 | 5.76 | 5.65 | 5.77 | 5.60 | **5.26** | — |
| 7 | 9.43 | 12.51 | 20.44 | 4.75 | 6.14 | 9.65 | **3.80** | 4.40 | 5.64 | 4.08 | 4.03 | 6.45 |
| 8 | 3.43 | 4.77 | 17.95 | 3.11 | 3.28 | 9.34 | **2.73** | 2.97 | 5.37 | 3.52 | 2.93 | 5.53 |
| 9 | 3.06 | 4.38 | 7.95 | **2.66** | 3.12 | 4.67 | 2.73 | 3.19 | — | 3.18 | 3.80 | — |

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
<summary>The best tile shrinks as the kernel improves</summary>

128×32 wins in the early stages; 32×16 or 64×16 at the end. Once each tile is cheap, more blocks (and so better load
balance across the causal triangle) matter more than reuse per block. B_c = 64 is never competitive after stage 5
because of register pressure.

</details>
