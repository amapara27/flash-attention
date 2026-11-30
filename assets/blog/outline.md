# Blog outline: FlashAttention-2 from scratch on a 3060 Ti

One long post. Audience: people who know roughly what attention is and have written *some* CUDA, but haven't taken a
kernel from correct to fast.

**Recurring device:** before each kernel's numbers, say what you expected, then show what Nsight Compute said. Several
of the best moments in this project are predictions that were wrong.

**Per-kernel template** (section 4): *what changed* → *code snippet* → *why it should help* → *what the profiler said*
→ *one headline number* → *what it left on the table*. Keep full tables out of the post and link to
`docs/OPTIMIZATIONS.md`.

**Assets in the repo:** `benchmarks/charts/{progression,stalls,tiles}_{light,dark}.png` (regenerate after the stage 10–11
profile), the SVG diagrams in `assets/diagrams/` (dataflow, verification, ladder), `stages/*/kernel.cuh` for snippets
(diff neighbouring stages to find them), `benchmarks/results/{summary,correctness}.csv`.

---

## 0. TL;DR and scope (top of the post)

- One paragraph: the final number, the GPU, the speedup over the first causal kernel, and the SDPA comparison.
- Scope box: FA2 **forward**, **prefill**, causal, fp16 in / fp32 accumulate, d = 64. Not covered: backward pass,
  decode, Hopper features (TMA, wgmma), multi-GPU.

## 1. What is attention

*Hook:* at N = 4096, one head's attention matrix is 64 MB that only exists to be thrown away.

- Queries, keys, values in one paragraph; S = QKᵀ/√d, P = softmax(S), O = PV.
- Causal masking: token i only sees keys ≤ i.
- Prefill vs decode: this post is prefill (all N queries at once).
- Why the naive version is memory-bound: S and P are N × N, the math per element is tiny.

*Snippet:* `reference/attention.py`, the whole thing (it's ~10 lines).
*Figure:* none needed, or a small N × N grid showing the causal triangle.

## 2. FlashAttention and FA2's optimizations

*Hook:* you can compute softmax without ever seeing the whole row.

1. **Tiling + fusion:** a block of S lives on-chip, is consumed into O, and is discarded. HBM traffic stops scaling
   with N².
2. **Online softmax:** running max m, running sum ℓ, unnormalised O_acc; the one multiply `exp(m_old − m_new)` that
   re-bases every earlier term. Worked example with a max that moves mid-row.
3. **What FA2 changes over FA1:**
   - split-Q: each block and warp owns query rows and streams all of K/V, so warps never reduce partial results with
     each other;
   - fewer non-matmul FLOPs: divide by ℓ once at the end;
   - parallelism over sequence length, not just batch × heads.
4. How it maps onto a GPU: HBM → shared memory → registers.

*Snippet:* the loop body of `reference/flash_attention.py` (the m_new / corr / ell / O_acc lines).
*Figure:* the dataflow diagram (`assets/diagrams/dataflow`).
*Figure (new measurement):* scaling with N, for the **final kernel only**: N = 512 → ~16k, time and peak memory,
next to naive PyTorch attention until it runs out of the 8 GB. This shows the memory argument instead of stating it.

## 3. My setup

- **GPU:** RTX 3060 Ti (Ampere, CC 8.6), 38 SMs, 8 GB, 48 warps / SM, 64 K registers / SM, up to 100 KB smem / SM.
  Why a consumer card: most FA write-ups assume A100/H100 memory and smem budgets.
- **Constraints:** no cuBLAS / cuDNN / PyTorch in the kernel layer. N = 4096, d = 64, causal; 1 head and 4 heads.
- **Verification before speed:** PyTorch reference checked against SDPA; per-tile traces of (m, ℓ, O_acc); adversarial
  rows ×25 so the rescale path runs; fp16 stages compared against references built from the *same fp16-rounded inputs*
  (tol 1e-4).
- **Measurement:** one harness for every stage, clocks locked, caches flushed, 69 Nsight Compute metrics, median of 5;
  every stage re-extracted from its commit and re-run with the same method.

*Figure:* the verification-pipeline diagram (`assets/diagrams/verification`).
*Sidebar: reading a profile.* One paragraph each: short scoreboard (waiting on smem), long scoreboard (waiting on
global/local memory), MIO throttle (smem queue full), issue-slot utilisation (is the SM busy). Every later claim uses
these.
*Reproducibility:* link the repo, the reproduce steps in `benchmarks/README.md`, and the `diff stages/0N stages/0N+1`
trick for reading any stage's change.

## 4. The kernels, naive → final

Open with the progression chart so the reader knows where it ends.

### 4.1 Tiled: the first correct kernel (stage 1)
- *Changed:* one block per B_r query rows, one thread per row; Q tile loaded once, every K/V tile streamed through
  smem; online softmax per thread.
- *Snippet:* the per-thread `(m, ell, O_acc)` declarations and the corr / rescale lines.
- *Profiler:* 8.3% occupancy, 0.42 waves, `S[]` in local memory (134 MB of local loads).
- *Number:* 3.42 ms, non-causal. *Left on the table:* almost the whole GPU.

### 4.2 Causal mask, and the slowdown that wasn't the mask (stage 2)
- *Changed:* `k_idx > q_idx → −∞`, plus the `masked_out` guard against `exp(−∞ − −∞) = NaN`.
- *Snippet:* the mask condition and the NaN guard.
- *Prediction vs result:* a cheap compare per element; the kernel got 2.6× slower.
- *Profiler:* registers 156 → 94; shared loads 1,040 → 1,536, exactly one Q re-read per key column. Show the SASS.
- *Number:* 8.82 ms. *Left:* the register-allocation problem (fixed in 4.5).

### 4.3 Tile skipping (stage 3)
- *Changed:* skip a K/V tile when its lowest key > the block's highest query; block-uniform, so no divergence.
- *Snippet:* the `skip` condition and `continue`.
- *Result:* half the FLOPs, 0% faster at 128×32. Waves and the tail effect: 32 blocks on 38 SMs, the last block needs
  every tile. 64×32 gets −20%.
- *Figure:* causal tile grid (full / diagonal / skipped).
- *Number:* 7.39 ms.

### 4.4 Batched multi-head (stage 4)
- *Changed:* grid `(⌈N/B_r⌉, H, B)` over `[B, N, H, D]`, pointer offsets and strides.
- *Snippet:* the `qk_off` / `vo_off` / `stride_n` lines.
- *Profiler:* the 4-head baseline: 14.1 of 20.4 cycles/inst waiting on shared memory, 9% issue-slot use.
- *Number:* 18.20 ms (4 heads).

### 4.5 S in registers: the accidental 4× (stage 5)
- *Changed:* compile-time loop bounds + `#pragma unroll`; ragged tiles zero-padded and masked instead.
- *Snippet:* before / after of the `S[col]` loop (`col < cols` → `col < B_c`).
- *Profiler:* local memory 277 MB → 0 (the goal), *and* Q back in registers (the accident); short-scoreboard
  14.1 → 1.2. The stall data says which mattered.
- *Number:* 18.20 → 4.55 ms (4.0×).

### 4.6 Warp partitioning: more occupancy, less speed (stage 6)
- *Changed:* two threads per row, partial dot products combined with `__shfl_xor_sync(…, 1)`.
- *Snippet:* the half-row split and the shuffle.
- *Explainer:* bank conflicts from first principles, `bank = (addr / 4) mod 32`, broadcast vs conflict.
- *Profiler:* occupancy 15% → 29%, conflicts 17% → 53%, MIO throttle 0.4 → 4.1. The 128 B half-row offset is one full
  lap of the banks.
- *Number:* 5.26 ms (slower). *Figure:* the stalls chart.

### 4.7 fp16 storage: a bank fix in disguise (stage 7)
- *Changed:* `__half` Q/K/V, fp32 math; `exp2f` with log₂e folded into the scale.
- *Snippet:* the `scale` line and a `__half2float` FMA.
- *Profiler:* not bandwidth (DRAM < 3%): 64 B half-rows land 16 banks apart, conflicts 53% → 16%, issue-slot use
  33% → 72%.
- *Number:* 3.80 ms. *Precision aside:* ~1e-3 vs fp32, all input rounding.

### 4.8 cp.async double buffering (stage 8)
- *Changed:* two K/V buffers, prefetch tile i+1 while tile i computes.
- *Snippet:* `__pipeline_memcpy_async` + `commit` + `wait_prior(1)` and the `iter % 2` indexing.
- *Profiler:* long-scoreboard 1.27 → 0.055 cycles/inst (−96%), 81% issue-slot use. Also: prefetch before the skip check
  loads every tile (exactly 2× the bytes).
- *Number:* 2.74 ms (4 heads), 1.02 ms (1 head). *Figure:* the iteration sequence diagram.
- *This is the final scalar kernel* (`kernels/fa2_scalar.cuh`).

### 4.9 WMMA tensor cores for QKᵀ (stage 9)
- *Changed:* `QKᵀ` with `wmma::mma_sync` 16×16×16 fragments; K loaded col-major for a free transpose; S stored to smem.
- *Snippet:* the `load_matrix_sync` / `mma_sync` / `store_matrix_sync` block.
- *The race:* a dropped end-of-loop `__syncthreads()`; wrong only with > 1 warp per block; racecheck confirmed.
- *Profiler:* FFMAs halved, tensor pipe 3.6%, conflicts 61% on the S round trip. Amdahl's law.
- *Number:* 2.66 ms (1.03×).

### 4.10 mma.sync: both matmuls on tensor cores, S and P in registers (stage 10)
- *Changed:* PTX `mma.sync.m16n8k16`, whose register layout is documented, for `QKᵀ` *and* P·V; the online softmax runs
  on the accumulators; `S_smem` is gone.
- *Built in small gated steps* (worth a short "how I de-risked it" paragraph): layout test → `QKᵀ` on mma with S still
  stored → Q fragments loaded once → mask in registers → softmax in registers with a temporary handoff to the scalar
  P·V → P·V on mma. Each step passed the gate before the next.
- *Snippets:* the `mma_16816` asm wrapper; the Q fragment loads; the mask using `q_rows[e / 2]` and `8j + 2t + e % 2`;
  the two-shuffle quad max; the safe-base update (`m_use`); the four `pack_f2h2` lines that turn two S tiles into one
  P fragment; the V gather.
- *Explainers:*
  - the lane seating chart (g = lane / 4, t = lane % 4) and why rows are g and g + 8 (16 rows, 8 quads)
  - counting registers per lane; half2 packing
  - the one-warp layout test (`the one-warp layout test (local)`) and the bugs it caught
  - a row lives in one quad → 2 shuffles for the max; why ℓ can stay a partial sum until the epilogue (same corr
    across the quad, linearity)
  - the safe exponent base instead of a branch (mma needs every lane)
  - the FA2 trick: C layout of two S tiles = A layout of one P slice, so P never moves between lanes
  - why V needs a gather (k = key is a row of V, unlike Kᵀ)
- *Precision:* P is rounded to fp16 for the second mma, as in FA2. Measured cost alone: up to 2.8e-4; gate tolerance
  2× that, per fixture. Error vs fp32 is still dominated by fp16 inputs (~1e-3).
- *Profiler / numbers:* fill in after profiling (expect: S round-trip conflicts gone, tensor-pipe use up, FFMAs down).

### 4.11 Skip-aware prefetch (stage 11)
- *Changed:* the loop bound becomes `min(T_c, highest_qidx / B_c + 1)` for causal blocks, so the prefetch never issues a
  masked tile. Masked tiles are a suffix of the loop because keys only grow.
- *Snippet:* the `n_tiles` line and the `iter + 1 < n_tiles` prefetch condition.
- *Prediction vs result:* half the K/V bytes for causal. Whether it shows up in time depends on whether stage 10 was
  waiting on loads at all; DRAM was under 3% through stage 9. Output bit-identical to stage 10.
- *Profiler / numbers:* fill in after profiling.

### 4.12 Diagonal-only masking (stage 12)
- *Changed:* one block-uniform check per tile, `needs_mask`. Only tiles that cross the diagonal (or run past N) run
  the per-element mask; fully visible tiles just scale.
- *The admission:* FA2 masks only the diagonal; this kernel had masked every tile since stage 2, and nobody noticed
  because the output was always right. Good "what didn't work / what I missed" material.
- *Snippet:* the `needs_mask` condition.
- *Prediction vs result:* a small gain (the mask is cheap ALU work next to the shared-memory loads); fill in after
  profiling.

### 4.13 Against production
- PyTorch SDPA's FA2 backend on the same workloads (`benchmarks/sdpa_baseline.py`).
- % of peak: tensor-core fp16 for stages 9–11, FP32 for the scalar stages, so the TFLOPS mean something.
- Precision table: max error per stage, fp32 → fp16 → tensor cores with fp16 P, against the matching reference.

## 5. Conclusion and what's next

- **What didn't work** (a box): the predictions that were wrong, each with the counter that showed it.
  - Causal mask, expected free, cost 2.6× (registers 156 → 94, Q re-read per key).
  - Tile skipping, expected ~2×, saved 0% at 128×32 (the slowest block sets the time).
  - Warp partitioning, expected faster from 2× occupancy, was 16% slower on 4 heads (2-way bank conflicts).
  - WMMA, expected a big jump, gave 3% (Amdahl: P·V still scalar), and the first version had a race.
- **What generalised:** profile before guessing; count instructions; read the SASS; keep every stage; separate rounding
  from bugs; occupancy and bandwidth were never the bottleneck here.
- **Where this kernel goes next** (future work, not done): `ldmatrix` / `ldmatrix.trans` (one instruction per fragment,
  hardware transpose for V); swizzled shared memory for the 8-way K fragment conflicts and the V gather conflicts;
  `cp.async` for the Q tile.
- **Next projects:** *(your call; fill in)* — 1–2 sentences each on what and why.

---

## Open items before drafting

Needs the GPU:
- [ ] Profile stages 10–11 (`run_ncu.py 10 11`), then `summarize.py` and `make_charts.py`
- [ ] Optional: re-profile stages 1–9 so every number comes from one run
- [ ] SDPA baseline on the same workloads (`benchmarks/sdpa_baseline.py`)
- [ ] N-scaling sweep for the final kernel + naive PyTorch memory (§2) — needs fixtures at each N

No GPU needed (once the numbers exist):
- [ ] Stage 10–11 numbers into README, `stages/README.md`, the ladder diagram and §4.10–4.11
- [ ] % of peak for each stage (§4.12)
- [ ] Precision table across stages (§4.12) — from `results/correctness.csv`
- [ ] Next projects for §5
- [ ] Rewrite every "lesson" line in your own voice; the ones in the repo are notes, not prose
