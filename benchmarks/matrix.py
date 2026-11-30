"""Benchmark matrix: which stages run which workloads at which tile sizes."""

STAGES = {   # stage id (STAGE macro) -> stage name
    1: "01_tiled",
    2: "02_causal_mask",
    3: "03_tile_skipping",
    4: "04_multihead",
    5: "05_s_registers",
    6: "06_warp_partitioning",
    7: "07_fp16_smem",
    8: "08_double_buffering",
    9: "09_wmma_qk",
    10: "10_mma",
    11: "11_skip_prefetch",
    12: "12_diagonal_mask",
}

WORKLOADS = {   # id -> (fixture, causal)
    "A0": ("single_4096", 0),   # B=1 H=1 N=4096, non-causal
    "A":  ("single_4096", 1),   # B=1 H=1 N=4096, causal
    "B":  ("batch4_4096", 1),   # B=1 H=4 N=4096, causal
}

# every stage runs the same workloads, so the ladder reads as one table: 1 head non-causal (A0) and causal (A) from
# stage 2 (stage 1 has no mask), and 4 heads (B) from stage 4 (stages 1-3 are single-head)
STAGE_WORKLOADS = {
    1: ["A0"],
    **{s: ["A0", "A"] for s in (2, 3)},
    **{s: ["A0", "A", "B"] for s in (4, 5, 6, 7, 8, 9, 10, 11, 12)},
}

# every stage is offered the full grid; the harness reports UNSUPPORTED for configs over 48 KB smem
TILES = [(br, bc) for br in (16, 32, 64, 128) for bc in (16, 32, 64)]

# ragged-shape correctness checks (bench_s<n>_odd, built with -DODD_SHAPES), not profiled
ODD_FIXTURES = ["large_odd", "batch_odd"]
ODD_STAGES = [8, 10, 11, 12]


def binary(stage):
    return f"bin/bench_s{stage}"
