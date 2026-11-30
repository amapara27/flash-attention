// Tile dispatch for the PyTorch extension: (B_r, B_c) chosen at runtime from a fixed compiled set.
// Each (head dim, dtype) pair is instantiated in its own .cu file so the build compiles them in parallel.
#pragma once

#include <cuda_runtime.h>
#include "../../kernels/fa2.cuh"

namespace fa2 {

struct Args {
    const void *q, *k, *v;
    void *o;
    int B, N, H;
    float scale;
    cudaStream_t stream;
};

// the compiled tile set; tiles over the 48 KB static shared-memory limit are skipped per head dim
constexpr int TILES[][2] = {{32, 16}, {32, 32}, {64, 16}, {64, 32}, {64, 64}, {128, 32}};

template <int BR, int BC, int D>
constexpr bool fits() { return 2 * (BR * D + 2 * BC * D + 2 * BC * D) <= 48 * 1024; }

template <int BR, int BC, int D, bool CAUSAL, typename T>
void launch(const Args &a) {
    dim3 grid(CEIL_DIV(a.N, BR), a.H, a.B);
    flash_attention_mma<BR, BC, D, D, CAUSAL, T, T><<<grid, 2 * BR, 0, a.stream>>>(
        static_cast<const T *>(a.q), static_cast<const T *>(a.k), static_cast<const T *>(a.v),
        static_cast<T *>(a.o), a.N, a.H, a.scale);
}

// returns false if (br, bc) isn't compiled for this head dim
template <int D, typename T>
bool dispatch(int br, int bc, bool causal, const Args &a) {
    bool done = false;
    auto try_tile = [&](auto br_c, auto bc_c) {
        constexpr int BR = decltype(br_c)::value, BC = decltype(bc_c)::value;
        if constexpr (fits<BR, BC, D>()) {
            if (!done && br == BR && bc == BC) {
                causal ? launch<BR, BC, D, true, T>(a) : launch<BR, BC, D, false, T>(a);
                done = true;
            }
        }
    };
    try_tile(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{});
    try_tile(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{});
    try_tile(std::integral_constant<int, 64>{}, std::integral_constant<int, 16>{});
    try_tile(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{});
    try_tile(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{});
    try_tile(std::integral_constant<int, 128>{}, std::integral_constant<int, 32>{});
    return done;
}

// which compiled tiles fit for head dim d
inline bool tile_fits(int br, int bc, int d) { return 2 * (br * d + 4 * bc * d) <= 48 * 1024; }

// one declaration per instantiated (D, T); definitions live in fa2_d<D>_<dtype>.cu
bool dispatch_d32_fp16(int, int, bool, const Args &);
bool dispatch_d64_fp16(int, int, bool, const Args &);
bool dispatch_d128_fp16(int, int, bool, const Args &);
bool dispatch_d32_bf16(int, int, bool, const Args &);
bool dispatch_d64_bf16(int, int, bool, const Args &);
bool dispatch_d128_bf16(int, int, bool, const Args &);

}  // namespace fa2
