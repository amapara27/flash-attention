# Benchmarks

Every optimisation stage of the kernel, re-extracted from the commit that finished it and benchmarked with one harness,
one Nsight Compute metric set, and one methodology. Per-stage write-ups, the summary and full tile sweeps: [`../docs/OPTIMIZATIONS.md`](../docs/OPTIMIZATIONS.md).

## Stages

The stage kernels live in [`../stages/`](../stages), each extracted verbatim from the commit that finished it; the
index there lists commits, changes and what profiling showed. The library version of the final kernel,
[`../kernels/fa2.cuh`](../kernels/fa2.cuh), is benchmarked through the `fa2` extension (`n_sweep.py`, `compare_sdpa.py`, `model_shapes.py`).

## Methodology

- **Correctness gate first.** Every stage × workload × tile is checked against fp64 CPU references (`make_refs.cu`) before it's
  profiled. fp16 stages are compared against a reference computed from the *same fp16-rounded inputs* (tol 1e-4; from
  stage 10, twice the measured cost of rounding P to fp16), so kernel bugs aren't hidden by storage-rounding error. Configs that fail are recorded and not profiled.
- **Profiling:** Nsight Compute with clocks locked to base, caches flushed, 1 warmup launch skipped, median of 5 profiled launches,
  the same 69 metrics (`metrics.txt`) for every config, plus per-line source counters.
- **Wall time:** cudaEvent at boost clocks, 3 separate processes × median of 50 launches, median of the three.
- **Workloads:** A0 = 1 head, N = 4096, d = 64, non-causal · A = same, causal · B = 4 heads, causal. Every stage
  runs every workload it supports: A0 and A from stage 2, B from stage 4.
- **Tiles:** B_r ∈ {16, 32, 64, 128} × B_c ∈ {16, 32, 64}, minus configs over 48 KB of static shared memory.

## Reproducing

Requirements: an sm_86 GPU (change `-arch` in `build_all.sh` for others), CUDA 12.x, Nsight Compute, and Python 3.
The harness scripts use only the standard library; the fixture step needs PyTorch and NumPy, and `make_charts.py`
needs matplotlib.

```bash
(cd reference && python dump_trace.py) # 1. PyTorch fixtures -> matrices/ (run from reference/: paths are relative)
bash benchmarks/make_fixtures.sh       # 2. copy inputs + fp64 references -> benchmarks/fixtures
bash benchmarks/extract_stages.sh      # 3. (re)extract each stage's kernel from git -> stages/*/kernel.cuh
bash benchmarks/build_all.sh           # 4. one binary per stage (parallel; ~6-10 min)
python benchmarks/run_gate.py          # 5. correctness gate -> results/correctness.csv
python benchmarks/run_ncu.py           # 6. profile + time every passing config -> results/raw/, results/timing.csv
python benchmarks/summarize.py         # 7. -> results/summary.csv
python benchmarks/make_charts.py       # 8. -> charts/*.png
```

Step 3 is only needed to regenerate `stages/` from git history; the extracted kernels are committed.

**Linux / WSL** (what it runs on now)
- `nvcc` and `ncu` come from `/usr/local/cuda/bin`; `run_ncu.py` reads `NCU` if `ncu` isn't on `PATH`.
- Step 6 needs access to GPU performance counters. On native Linux, run as root or load the driver with
  `NVreg_RestrictProfilingToAdminUsers=0`. On WSL the Windows driver controls it: *NVIDIA Control Panel → Desktop →
  Enable Developer Settings → Developer → Manage GPU Performance Counters → Allow access to all users*, then
  `wsl --shutdown`.

**Windows** (the original setup)
- `nvcc` needs MSVC: run from a *x64 Native Tools Command Prompt for VS 2022*, or call `vcvars64.bat` first. Run the
  `.sh` scripts from Git Bash, and set `NCU` to the path of `ncu.exe`.
- Step 6: run from an administrator terminal, or enable *Manage GPU Performance Counters → Allow access to all users*
  as above.

**Notes**
- `run_ncu.py` reuses existing reports unless `--force`. `summarize.py` refuses to overwrite `summary.csv` if any stage
  has no reports (`--allow-missing` to override), so profile everything before summarising.
- `make_charts.py` uses Segoe UI on Windows and falls back to DejaVu Sans elsewhere, so charts regenerated on Linux use a
  different font.
- `sass_stats.py <stage> [name filter]` prints static SASS instruction counts per kernel instantiation (`LDS` widths,
  `LDL`/`STL`, `FFMA`, `HMMA`, …). It was used to confirm the register-allocation findings in stages 2 and 5.

## Layout

```
benchmarks/
├── bench.cu            # harness: one binary per stage (-DSTAGE=n), modes check / profile / time
├── make_refs.cu        # fp64 CPU attention references (fp32 and fp16-rounded inputs, causal and non-causal)
├── extract_stages.sh   # stage kernels from git history -> ../stages
├── make_fixtures.sh    # fixtures from ../matrices + make_refs
├── build_all.sh        # parallel build of every stage
├── matrix.py           # which stages run which workloads and tiles
├── metrics.txt         # the Nsight Compute metric set
├── run_gate.py         # correctness gate
├── run_ncu.py          # profiling + wall-time
├── summarize.py        # ncu CSVs -> results/summary.csv
├── sass_stats.py       # static SASS counts
├── make_charts.py      # summary.csv -> charts/ (light + dark)
├── sdpa_baseline.py    # PyTorch SDPA (FA2 backend) and naive PyTorch on the ladder workloads
├── compare_sdpa.py     # fa2 extension vs SDPA: head dim x dtype x causal x N, same process
├── model_shapes.py     # fa2 extension vs SDPA at GPT-2 small / Llama-2 7B attention shapes
├── n_sweep.py          # fa2 vs SDPA vs naive PyTorch, N = 512 ... 32k: time, memory, error
├── analysis.py         # % of peak and per-stage precision tables
├── env_capture.py      # GPU / driver / CUDA / commit / binary hashes / clock range -> results/env.json
├── run_all.sh          # everything above in order (make all)
└── results/            # correctness.csv, summary.csv, timing.csv
```

Generated and not committed: `bin/`, `fixtures/`, `results/raw/`.
