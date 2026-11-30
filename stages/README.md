# Stages

Every rung of the optimisation ladder, as the exact kernel that was benchmarked. Each `kernel.cuh` is extracted verbatim
from the commit that finished the stage (`benchmarks/extract_stages.sh`; stages 10–12 have their TODO comments stripped), so diffing two neighbouring stages shows exactly
what that optimisation changed:

```bash
diff stages/04_multihead/kernel.cuh stages/05_s_registers/kernel.cuh
```

Times are Nsight Compute durations (clocks locked to base), causal, N = 4096, d = 64, best tile per stage.
Full write-ups with profiler data: [`docs/OPTIMIZATIONS.md`](../docs/OPTIMIZATIONS.md).

| # | Stage | Commit | What changed | 1 head | 4 heads | What profiling showed |
|---|---|---|---|---|---|---|
| 1 | [`01_tiled`](01_tiled/kernel.cuh) | `c4ad580` | Tiled FA2 forward, online softmax, one thread per row, fp32 | 3.43 ms¹ | — | 8% occupancy; `S[]` spilled to local memory |
| 2 | [`02_causal_mask`](02_causal_mask/kernel.cuh) | `7de13d3` | Per-element causal mask, NaN-safe fully-masked rows | 8.83 ms | — | 2.6× slower, but not because of the mask: registers 156 → 94, so Q is re-read from smem for every key |
| 3 | [`03_tile_skipping`](03_tile_skipping/kernel.cuh) | `81bc58e` | Skip K/V tiles entirely above the diagonal | 7.40 ms | — | Half the work, 0% faster at 128×32: the last block still needs every tile |
| 4 | [`04_multihead`](04_multihead/kernel.cuh) | `3249aeb` | Grid `(⌈N/B_r⌉, H, B)` over a `[B, N, H, D]` layout | 7.65 ms | 18.19 ms | The 4-head baseline: 14.1 of 20.4 cycles/inst waiting on shared memory |
| 5 | [`05_s_registers`](05_s_registers/kernel.cuh) | `b890554` | Compile-time loop bounds + full unroll | 3.07 ms | 4.60 ms | **4×**. Local memory gone, and unrolling also put Q back in registers (undoing stage 2) |
| 6 | [`06_warp_partitioning`](06_warp_partitioning/kernel.cuh) | `bde48e3` | Two threads per row, `__shfl_xor_sync` reduction | 2.72 ms | 5.11 ms | Occupancy doubled, 4 heads got slower: 128 B half-row offset → 2-way bank conflicts |
| 7 | [`07_fp16_smem`](07_fp16_smem/kernel.cuh) | `5687ebd` | fp16 Q/K/V, fp32 accumulation, `exp2f` with folded log₂e | 2.16 ms | 3.83 ms | Conflicts 53% → 16%: 64 B half-rows land 16 banks apart |
| 8 | [`08_double_buffering`](08_double_buffering/kernel.cuh) | `c2d1ecf` | `cp.async` double-buffered K/V | 1.03 ms | 2.86 ms | Long-scoreboard stalls −96%, 81% issue-slot use. Prefetches skipped tiles too (2× bytes) |
| 9 | [`09_wmma_qk`](09_wmma_qk/kernel.cuh) | `9f657c5` | WMMA tensor cores for `QKᵀ` | 0.831 ms | 2.73 ms | 5%: P·V still scalar, S round-trips through smem (61% conflicts) |
| 10 | [`10_mma`](10_mma/kernel.cuh) | `a623565` | `mma.sync` PTX for `QKᵀ` and P·V; softmax on the accumulators, S / P never leave registers | 0.351 ms | 1.07 ms | **2.6×** on 5× fewer instructions; now waiting on shared memory (75% conflicts, 8-way on K fragment loads) |
| 11 | [`11_skip_prefetch`](11_skip_prefetch/kernel.cuh) | `d4ce342` | Skip-aware prefetch: causal blocks stop at their last unmasked tile, so masked tiles are never loaded | 0.342 ms | 1.01 ms | `cp.async` bytes halved (65/128), instructions −20%, 1.06×; global-memory stalls unchanged, so the loads were already hidden |
| 12 | [`12_diagonal_mask`](12_diagonal_mask/kernel.cuh) | `e7f72a2` | Only tiles that cross the diagonal or run past N run the per-element mask | 0.340 ms | 0.995 ms | Instructions −8%, time within noise: issue wasn't the limit, the shared-memory pipe is |

¹ Stage 1 is non-causal.

**Stage 9's history.** The first WMMA commit (`5959273`) dropped the end-of-loop `__syncthreads()`, so with more than
one warp per block the next tile's `cp.async` overwrote K/V that slower warps were still reading. Profiling surfaced the
wrong output and `compute-sanitizer --tool racecheck` confirmed it. Only the fixed `9f657c5` is benchmarked.

[`kernels/`](../kernels) holds the three milestones: `fa2_scalar.cuh` is the finished scalar kernel (stage 8, with
tidied comments), `fa2_mma.cuh` is the tensor-core kernel as profiled (stage 12), and `fa2.cuh` is the final
general version behind the `fa2` Python package (runtime H, d = 32 / 64 / 128, fp16 and bf16).
