#!/usr/bin/env bash
# Writes each stage's kernel to ../stages/<stage>/kernel.cuh, straight from the commit that finished it.
# Stages 1-3 lived in a single .cu with main(); only the kernel (the first N lines) is taken.
cd "$(dirname "$0")"

extract() {   # extract <stage dir> <commit> <path> [first N lines]
    mkdir -p "../stages/$1"
    if [[ -n "$4" ]]; then
        git show "$2:$3" | head -n "$4" > "../stages/$1/kernel.cuh"
    else
        git show "$2:$3" > "../stages/$1/kernel.cuh"
    fi
    echo "$1  <-  $2:$3${4:+ (first $4 lines)}"
}

snapshot() {   # snapshot <stage dir> <path> - copies the working tree (a stage not committed yet)
    mkdir -p "../stages/$1"
    cp "../$2" "../stages/$1/kernel.cuh"
    echo "$1  <-  working tree:$2 (uncommitted - switch to extract <commit> once committed)"
}

strip_todos() {   # strip_todos <stage dir> - drops TODO comments (and their indented continuation lines) from a snapshot
    awk '/\/\/ (TODO|future) \(|\/\/ TODO\(/ {skip=1; next} skip && /^[[:space:]]*\/\/[[:space:]]{8,}/ {next} {skip=0; print}' \
        "../stages/$1/kernel.cuh" > "../stages/$1/kernel.tmp" && mv "../stages/$1/kernel.tmp" "../stages/$1/kernel.cuh"
    echo "$1  (TODO comments stripped - they point at later stages)"
}

extract 01_tiled             c4ad580 kernels/flash-attention.cu  155
extract 02_causal_mask       7de13d3 kernels/flash-attention.cu  169
extract 03_tile_skipping     81bc58e kernels/flash-attention.cu  180
extract 04_multihead         3249aeb kernels/flash-attention.cuh
extract 05_s_registers       b890554 kernels/flash-attention.cuh
extract 06_warp_partitioning bde48e3 kernels/flash-attention.cuh
extract 07_fp16_smem         5687ebd kernels/flash-attention.cuh
extract 08_double_buffering  c2d1ecf kernels/flash-attention.cuh
extract 09_wmma_qk           9f657c5 kernels/flash_attention_wmma.cuh   # race fix; 5959273 had the race
extract 10_mma               a623565 kernels/flash_attention_mma.cuh
strip_todos 10_mma
extract 11_skip_prefetch     d4ce342 kernels/flash_attention_mma.cuh
strip_todos 11_skip_prefetch
snapshot    12_diagonal_mask kernels/fa2_mma.cuh   # TODO: extract from the stage 12 commit
strip_todos 12_diagonal_mask
