#pragma once

#include <cassert>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cstdint>

#define CEIL_DIV(A, B) (((A) + (B) - 1) / (B))

// stage 10 - QK^T on tensor cores via mma.sync (PTX) m16n8k16, fragments in the documented register layout
// S still goes through S_smem for the scalar softmax and P @ V
// TODO(10d-e) - remaining steps, TODO(fa2) - later fixes

// mma wrapper - d = a * b + d, accumulates in place ("+f" = read and write)
// a, b are packed half2 regs ("r"), d is fp32 ("f")
__device__ __forceinline__ void mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// pack two fp32 vals into one half2 reg for an mma operand - lo goes in the low 16 bits (lower k index)
// used for P: two adjacent C layout vals -> one A frag reg
__device__ __forceinline__ uint32_t pack_f2h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// pack two halves into one half2 reg - used for the V gather (the pair is two rows apart in smem)
__device__ __forceinline__ uint32_t pack_h2(__half lo, __half hi) {
    __half2 h = __halves2half2(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// FA2 forward - one block per B_r query rows, streams all K/V tiles, grid y / z = head / batch
// B_r - query rows a single block owns, B_c keys per tile
template <int H, int B_r, int B_c, int D_K, int D_V, bool causal, typename T = __half>
__global__ void flash_attention_mma(T *Q, T *K, T *V, float *O, int N) {
    // matrix dims: [Batches (B), Sequence Length (N), Attention Head (H), Dimensionality (D)]                                                                                                                                                                                                                          

    // warp indexing vals
    int warp_id = threadIdx.x / 32;
    int warp_row_base = warp_id * 16; // each warp does 16 rows of B_r (B_r / 16 warps per block)

    // per thread row indexing - still used for the scalar P @ V and the write
    // warp partitioning: two threads per row
    // TODO(10e): local_row, row_half, row_idx, q_idx, v_start are the 2 threads per row scheme - they go once
    //            P @ V and O move onto the mma layout (each lane owns rows g and g + 8)
    int lane = threadIdx.x % 32;
    int local_row = lane / 2; 
    int row_half = lane % 2; // which half the lane starts at

    // mma fragment layout - g picks rows g and g + 8, t picks the col pair 2t, 2t + 1
    int g = lane / 4;  // 0..7
    int t = lane % 4; // 0..3

    // col of O the lane starts at
    int v_start = row_half * (D_V / 2);

    int row_idx = warp_row_base + local_row; // row of the warp + the local row of the lane
    int q_idx = blockIdx.x * B_r + row_idx; // global row idx of Q

    // query rows each lane owns
    int q_rows[2];
    q_rows[0] = blockIdx.x * B_r + warp_row_base + g; // row g
    q_rows[1] = blockIdx.x * B_r + warp_row_base + g + 8; // row g + 8

    // ensures that no extra threads are active if N / B_r isn't a whole number
    // allows for variety of dimensions
    bool active = q_idx < N;

    // ensure dims are correct 
    assert (blockDim.x / 32 == B_r / 16);
    // P @ V takes 16 keys per mma (k16) and O tiles are 8 wide
    static_assert(B_c % 16 == 0 && D_V % 8 == 0, "B_c must be a multiple of 16 and D_V a multiple of 8");

    // highest query row idx within block
    int highest_qidx = blockIdx.x * B_r + B_r - 1;

    // block and head dims correspond to y, z
    const int h = blockIdx.y;
    const int b = blockIdx.z;

    // pointer offsets to locate correct batch and head within Q, K, V, O
    const size_t qk_off = ((size_t) b * (N * H * D_K)) + h * D_K;
    const size_t vo_off = ((size_t) b * (N * H * D_V)) + h * D_V;

    // size of each (H, D) slice within N
    const int stride_n_qk = H * D_K;
    const int stride_n_vo = H * D_V;

    // shift pointers
    Q += qk_off;
    K += qk_off;
    V += vo_off;
    O += vo_off;

    // O register accumulators - D_V / 8 tiles of 16 x 8 (C layout, rows g and g + 8)
    // 16 x 8 = 128 elements per warp - 128 / 32 = 4 elements per lane
    float O_acc[D_V / 8][4] = {0.0f};

    // running max and sum per row - each lane keeps max for the two rows it owns (g, g + 8)
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float ell[2] = {0.0f, 0.0f}; // partial sum - for the cols this lane owns

    // scale val for attention - enable exp2f
    float scale = rsqrtf((float)D_K) * 1.4426950408889634f; 

    // smem tiles
    // aligned - Q frags are read as 32 bit words
    __align__(16) __shared__ __half Qs[B_r * D_K];
    // two arrays for double buffering
    // align to 16 bytes - casting later
    __align__(16) __shared__ __half Ks[2][B_c * D_K];
    __align__(16) __shared__ __half Vs[2][B_c * D_V];

    // holds P (not S) for the scalar P @ V - S itself never touches smem now
    // TODO(10e): delete S_smem - P stays in the s regs (this is the round trip that cost 61% bank conflicts)
    __shared__ float S_smem[B_r * B_c];

    // temporary smem storage - will be removed after completion: hands corr and ell to the later stages
    // per row
    __shared__ float corr_smem[B_r];
    __shared__ float ell_smem[B_r];

    // S register accumulators - B_c / 8 tiles of 16 x 8
    // 16 x 8 = 128 elements per warp - 128 / 32 = 4 elements per lane
    float S_acc[B_c / 8][4] = {0.0f};
    
    // Q fragments - D_K / 16 tiles of 16 x 16
    // 16 x 16 = 256 elements per warp - 256 / 32 = 8 halves per lane = 4 registers (half2)
    uint32_t Q_frag[D_K / 16][4];

    // load Q into sram - threads stride through the tile (idx += blockDim.x)
    // loads are now indexed by block-local threads
    for (int idx = threadIdx.x; idx < B_r * D_K; idx += blockDim.x) {
        // multi block indexing
        int row = idx / D_K;
        int col = idx % D_K;

        // global row = curr block * block row size + row of loop
        int g_row = blockIdx.x * B_r + row;

        Qs[idx] = (g_row < N) ? __float2half(Q[g_row * stride_n_qk + col]) : __float2half(0.0f);
    }

    __syncthreads();  

    // TODO(fa2): Q load is still synchronous (plain loads + __float2half) - could go through cp.async like K/V

    // load Q fragments - once, before the K/V loop - Q never changes
    // warp_row_base + g (row), 16 * kk (starting col - chunk of d), 2 * t (adjacent col pair), row stride D_K
    #pragma unroll
    for(int kk = 0; kk < D_K / 16; ++kk) {
        Q_frag[kk][0] = *(const uint32_t*)&Qs[(warp_row_base + g) * D_K + 16 * kk + 2 * t + 0];  // Q[g][2t..2t+1]
        Q_frag[kk][1] = *(const uint32_t*)&Qs[(warp_row_base + 8 + g) * D_K + 16 * kk + 2 * t + 0];  // Q[8+g][2t..2t+1]
        Q_frag[kk][2] = *(const uint32_t*)&Qs[(warp_row_base + g) * D_K + 16 * kk + 2 * t + 8];  // Q[g][2t+8..2t+9]
        Q_frag[kk][3] = *(const uint32_t*)&Qs[(warp_row_base + 8 + g) * D_K + 16 * kk + 2 * t + 8];  // Q[8+g][2t+8..2t+9]
    }

    // prologue - async loads of the first tiles of K, V
    // async loads require 4, 8, or 16 bytes - using 16 here
    // iterating 8 - 8 * 2 = 16 bytes
    for (int idx = threadIdx.x; idx < B_c * (D_K / 8); idx += blockDim.x) {
        // % D_K / 8 gives you the chunk, * 8 is starting column
        // D_K / 8 chunks per row, 8 elements per chunk
        int col = idx % (D_K / 8) * 8;

        // (D_K / 8 chunks per row - width)
        int row = idx / (D_K / 8);

        // global row = local row for first tile (iter = 0)
        int g_row = row;

        // padding for uneven dims and async loads
        // stride_n_qk * g_row is only 16 byte aligned if D_K * H * 2 is a multiple of 16
        if (g_row < N) {
            __pipeline_memcpy_async(reinterpret_cast<float4*>(&Ks[0][row * D_K + col]),
                reinterpret_cast<const float4*>(&K[g_row * stride_n_qk + col]), sizeof(float4));
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                Ks[0][row * D_K + col + i] = __float2half(0.0f);
            }
        }
    }

    // idx indexes a 16 byte (8 element chunk), D_V / 8 chunks
    for (int idx = threadIdx.x; idx < B_c * (D_V / 8); idx += blockDim.x) {
        // % D_V / 8 gives you the chunk, * 8 is starting column
        // D_V / 8 chunks per row, 8 elements per chunk
        int col = idx % (D_V / 8) * 8;

        // (D_V / 8 chunks per row - width)
        int row = idx / (D_V / 8);

        // global row = local row for first tile (iter = 0)
        int g_row = row;

        // padding for uneven dims and async loads
        // float4 - 16 bytes
        if (g_row < N) {
            __pipeline_memcpy_async(reinterpret_cast<float4*>(&Vs[0][row * D_V + col]),
                reinterpret_cast<const float4*>(&V[g_row * stride_n_vo + col]), sizeof(float4));
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                Vs[0][row * D_V + col + i] = __float2half(0.0f);
            }
        }
    }

    __pipeline_commit();

    // tile amount
    int T_c = CEIL_DIV(N, B_c); 

    for (int iter = 0; iter < T_c; ++iter) {
        // zero the s accumulators - new 16 x B_c calculation each tile
        #pragma unroll
        for (int j = 0; j < B_c / 8; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                S_acc[j][e] = 0.0f;
            }
        }

        // load K and V into sram - per thread
        // coalesced - each consecutive thread accesses adjacent elements per iter
        // double buffering - must ensure next batch is within tile amount
        // TODO(fa2): known issue - prefetches tile iter + 1 before checking if it gets skipped, so every block
        //            loads every tile (2x the cp.async bytes) - stop the loop at the last non-skipped tile
        if (iter + 1 < T_c) {
            for (int idx = threadIdx.x; idx < B_c * (D_K / 8); idx += blockDim.x) {
                int col = idx % (D_K / 8) * 8;
                int row = idx / (D_K / 8);

                // global row
                int g_row = (iter + 1) * B_c + row;

                // padding to allow various dim sizes
                // double buffering - 16 bytes, cast to float4
                if (g_row < N) {
                    __pipeline_memcpy_async(reinterpret_cast<float4*>(&Ks[(iter + 1) % 2][row * D_K + col]),
                        reinterpret_cast<const float4*>(&K[g_row * stride_n_qk + col]), sizeof(float4));
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        Ks[(iter + 1) % 2][row * D_K + col + i] = __float2half(0.0f);
                    }   
                }
            }

            for (int idx = threadIdx.x; idx < B_c * (D_V / 8); idx += blockDim.x) {
                int col = idx % (D_V / 8) * 8;
                int row = idx / (D_V / 8);

                // global row
                int g_row = (iter + 1) * B_c + row;

                // padding to allow various dim sizes
                // raw 16 byte copy - inputs are already fp16
                if (g_row < N) {
                    __pipeline_memcpy_async(reinterpret_cast<float4*>(&Vs[(iter + 1) % 2][row * D_V + col]),
                        reinterpret_cast<const float4*>(&V[g_row * stride_n_vo + col]), sizeof(float4));
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        Vs[(iter + 1) % 2][row * D_V + col + i] = __float2half(0.0f);
                    }
                }
            }

            __pipeline_commit();

            // two commits - only want the oldest one
            __pipeline_wait_prior(1);
        }

        else {
            // no prefetch - only 1 commit left
            __pipeline_wait_prior(0);
        }

        __syncthreads();

        // tile skipping - entire tile is masked if the highest query index is less than the lowest key index
        int lowest_kidx = B_c * iter;
        bool skip = causal && lowest_kidx > highest_qidx; // only skip if kernel is actually using causal masking and condition is met

        // this is safe because threads won't diverge as this is a block-level check
        // need to check skip condition before prefetched loads (will optimize soon) - no point in loading if vals get skipped
        if (skip) continue;


        // First matmul: S matrix calculation - Q @ K.T on mma.sync
        // j - which 8 key piece of S, kk - which 16 wide chunk of d
        #pragma unroll
        for (int j = 0; j < B_c / 8; ++j) {
            #pragma unroll
            for (int kk = 0; kk < D_K / 16; ++kk) {
                // matmul: 16 x 16 * 16 x 8 = 16 x 8

                // K frags (B operand) - a row of K is a col of K^T, so the d pair is adjacent
                // 8 * j + g (key), 16 * kk (starting col), 2 * t (adjacent col pair of K, one row apart in K^T), row stride D_K
                // double buffering: iter % 2
                uint32_t b0 = *(const uint32_t*)&Ks[iter % 2][(8 * j + g) * D_K + 16 * kk + 2 * t + 0];  // K[key g][2t..2t+1]
                uint32_t b1 = *(const uint32_t*)&Ks[iter % 2][(8 * j + g) * D_K + 16 * kk + 2 * t + 8];  // K[key g][2t+8..2t+9]

                // accumulates chunk kk into piece j
                mma_16816(S_acc[j], Q_frag[kk], b0, b1);
            }
        }

        // local row_max across the cols this lane owns
        float m_tile[2] = {-CUDART_INF_F, -CUDART_INF_F};

        // masking in registers + local row max
        // B_c / 8 pieces of 8 keys - each mma output is 8 cols wide
        #pragma unroll
        for (int j = 0; j < B_c / 8; ++j) {
            // 4 elements per lane: e / 2 determines the row, e % 2 determines which col of the pair
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int row = q_rows[e / 2]; // row g or g + 8

                // iter * B_c - starting key idx of tile
                // 8 * j - starting key idx of 8 key piece of S
                // 2 * t - col pair, e % 2 - specific col
                int k_idx = iter * B_c + 8 * j + 2 * t + (e % 2); // key index of the element

                // causal masking - k_idx > row indicates key is later than query
                // ragged tiled - k_idx >= N indicates out of bounds
                if (k_idx >= N || (causal && k_idx > row)) {
                    S_acc[j][e] = -CUDART_INF_F;
                } else {
                    S_acc[j][e] *= scale;
                }

                // compare S value to running max between the cols in the rows owned by this lane
                m_tile[e / 2] = fmaxf(m_tile[e / 2], S_acc[j][e]);
            }
        }

        // max across the quad - the four lanes that own the same row (g or g + 8)
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xFFFFFFFF, m_tile[r], 1));
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xFFFFFFFF, m_tile[r], 2));
        }

        // online softmax update
        float m_use[2], corr[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m_new = fmaxf(m[r], m_tile[r]); // new max
            m_use[r] = (m_new == -CUDART_INF_F) ? 0.0f : m_new; // finite base - -inf - 0 = -inf, so exp2 gives 0 (no NaN)
            corr[r] = exp2f(m[r] - m_use[r]); // correction factor update
            m[r] = m_new; // update the running max
        }

        // create P in place and update running sum
        float row_sum[2] = {0.0f, 0.0f};

        #pragma unroll
        for (int j = 0; j < B_c / 8; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                // P = exp2(s - m_use) for row e / 2; masked (-inf) -> 0
                S_acc[j][e] = exp2f(S_acc[j][e] - m_use[e / 2]); // update to the exponentials
                row_sum[e / 2] += S_acc[j][e]; // update the running sum for the row
            }
        }

        // update the running sum ell for the rows this lane owns
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            ell[r] = ell[r] * corr[r] + row_sum[r]; // online update of the running sum
        }

        // scale O by the correction factor for the rows this lane owns
        #pragma unroll
        for (int v = 0; v < D_V / 8; ++v) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                O_acc[v][e] *= corr[e / 2];
            }
        }

        // O = P @ V - P comes from S_acc, V comes from Vs
        // kc - which 16 key chunk of the tile (k dim of the P @ V mma)
        #pragma unroll
        for(int kc = 0; kc < B_c / 16; ++kc) {
            // P frag (A operand) - pack the P regs to half2, already in this lane's regs (C layout == A layout)
            // 16 keys per mma (k16), S tiles are 8 keys wide -> tiles 2kc (keys +0..7) and 2kc + 1 (keys +8..15)
            uint32_t p[4];
            p[0] = pack_f2h2(S_acc[2 * kc][0], S_acc[2 * kc][1]); // P[g][2t..2t+1]
            p[1] = pack_f2h2(S_acc[2 * kc][2], S_acc[2 * kc][3]); // P[g+8][2t..2t+1]
            p[2] = pack_f2h2(S_acc[2 * kc + 1][0], S_acc[2 * kc + 1][1]); // P[g][2t+8..2t+9]
            p[3] = pack_f2h2(S_acc[2 * kc + 1][2], S_acc[2 * kc + 1][3]); // P[g+8][2t+8..2t+9]
            
            #pragma unroll
            for (int v = 0; v < D_V / 8; ++v) {
                // V frag (B operand) - k = key (row of V), n = col 8v + g
                // the pair is two rows apart in smem, so gather with two 16 bit loads + pack
                // double buffering: needs iter % 2 index
                // TODO(stage 11): ldmatrix.trans replaces this gather (transposes V rows into the B layout in hardware)
                // TODO(stage 12): swizzle Vs - the 4 t lanes read rows 2t apart (256 B) -> same bank

                // 16 * kc gets start of 16 key chunk, 2 * t + (0, 1, 8, or 9) gets the key, D_V is row stride, 
                // 8 * v gets the starting col of the O tile, g gets the col within it
                uint32_t b0 = pack_h2(Vs[iter % 2][(16 * kc + 2 * t + 0) * D_V + 8 * v + g], 
                    Vs[iter % 2][(16 * kc + 2 * t + 1) * D_V + 8 * v + g]);
                uint32_t b1 = pack_h2(Vs[iter % 2][(16 * kc + 2 * t + 8) * D_V + 8 * v + g], 
                    Vs[iter % 2][(16 * kc + 2 * t + 9) * D_V + 8 * v + g]);

                mma_16816(O_acc[v], p, b0, b1);
            }
        }

        // write P to S_smem for the scalar P @ V below
        #pragma unroll
        for (int j = 0; j < B_c / 8; ++j) {
            // C layout - [0], [1] on row g, [2], [3] on row g + 8, cols 8 * j + 2 * t and + 1
            S_smem[(warp_row_base + g) * B_c + 8 * j + 2 * t + 0] = S_acc[j][0];
            S_smem[(warp_row_base + g) * B_c + 8 * j + 2 * t + 1] = S_acc[j][1];
            S_smem[(warp_row_base + g + 8) * B_c + 8 * j + 2 * t + 0] = S_acc[j][2];
            S_smem[(warp_row_base + g + 8) * B_c + 8 * j + 2 * t + 1] = S_acc[j][3];
        }

        // write corr to smem to be used in next stage - only one thread needs to write
        if (t == 0) {
            corr_smem[warp_row_base + g] = corr[0];
            corr_smem[warp_row_base + g + 8] = corr[1];
        }

        __syncwarp();

        // rescale O by this row's corr (computed in the C layout softmax above)
        // O_acc is only D_V / 2 wide - each thread owns half of its row of O
        for (int v = 0; v < D_V / 2; ++v) {
            O_acc[v] *= corr_smem[row_idx];
        }

        // Second matmul: compute O - P comes from S_smem (already exponentiated)
        // TODO(10e): P @ V on mma.sync
        //   P - pack the P regs to half2 - two adjacent s tiles = one A frag (C layout == A layout)
        //   V - B operand, k = key so the pair is two rows apart - gather with two 16 bit loads + pack for now
        // TODO(stage 11): ldmatrix(.trans) for the K / V fragment loads
        // TODO(stage 12): swizzle Ks / Vs - the K frag loads are 8-way bank conflicts with 128 B rows
        // fully masked rows run this too - their P is 0, so O is unchanged
        // warp partitioning: each thread uses every key col, writes half of its row of O
        #pragma unroll
        for (int col = 0; col < B_c; ++col) {
            float P = S_smem[row_idx * B_c + col];

            for (int v = 0; v < D_V / 2; ++v) {
                // col * D_V gets row, row_half * D_V / 2 gets starting half, v gets correct col within that half
                // double buffering: needs iter % 2 index
                O_acc[v] += P * __half2float(Vs[iter % 2][col * D_V + v_start + v]);
            }
        }

        __syncthreads();
    }

    __syncthreads();

    // update ell across the quad
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        ell[r] += __shfl_xor_sync(0xFFFFFFFF, ell[r], 1);
        ell[r] += __shfl_xor_sync(0xFFFFFFFF, ell[r], 2);
    }

    // write ell to smem for the next stage - only one thread needs to write
    if (t == 0) {
        ell_smem[warp_row_base + g] = ell[0];
        ell_smem[warp_row_base + g + 8] = ell[1];
    }

    __syncwarp();
     
    // TODO(10e): epilogue - divide by the ell regs, write rows g and g + 8 from the O tiles
    if (active) {
        // normalization and write - per thread
        for (int i = 0; i < D_V / 2; ++i) {
            O_acc[i] = O_acc[i] / ell_smem[row_idx]; // divide by the ell for this row
            // q_idx * stride_n_vo gets row, v_start gets starting half, i gets correct col within that half
            O[q_idx * stride_n_vo + v_start + i] = O_acc[i];
        }
    }
}