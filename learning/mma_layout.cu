// stage 10a - one warp layout test for mma.sync m16n8k16 (f16 in, f32 accumulate)
// build: nvcc -O2 -arch=sm_86 -std=c++17 learning/mma_layout.cu -o learning/mma_layout

// row-major, global memory: A 16 x 16 half, Bt 8 x 16 half (B transposed - same shape as Ks), C 16 x 8 float
// C[m][n] = sum over k of A[m][k] * Bt[n][k]

// probe - C[m][n] = 16m + n, so a misplaced value says which cell it belongs to (only uses k = 0, 1)
// dense - small ints in every k, exact match expected
// unwritten cells stay NaN and show as U

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(x)                                                                    \
    do {                                                                                 \
        cudaError_t err_ = (x);                                                          \
        if (err_ != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_),        \
                    __FILE__, __LINE__);                                                 \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

constexpr int M = 16, N = 8, K = 16;

// mma wrapper - d = a * b + d, accumulates in place ("+f" = read and write)
// a, b are packed half2 regs ("r"), d is fp32 ("f")
__device__ __forceinline__ void mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// one warp only - launched with <<<1, 32>>>
__global__ void mma_layout_kernel(const __half* A, const __half* Bt, float* C) {
    const int lane = threadIdx.x % 32;  // 0..31

    // group (which quad -> rows g, g + 8) and position in the group (which col pair -> 2t, 2t + 1)
    int g = lane >> 2;  // 0..7
    int t = lane & 3; // 0..3

    // A frags - 4 regs, each reg is two adjacent halves so one 32 bit load each
    uint32_t a[4] = {0, 0, 0, 0};
    a[0] = *(const uint32_t*)&A[g * K + 2 * t + 0];  // A[g][2t..2t+1]
    a[1] = *(const uint32_t*)&A[(8 + g) * K + 2 * t + 0];  // A[8+g][2t..2t+1]
    a[2] = *(const uint32_t*)&A[g * K + 2 * t + 8];  // A[g][2t+8..2t+9]
    a[3] = *(const uint32_t*)&A[(8 + g) * K + 2 * t + 8]; // A[8+g][2t+8..2t+9]

    // B frags - Bt row g is col g of B, so the k pair is adjacent in memory
    uint32_t b0 = 0, b1 = 0;
    b0 = *(const uint32_t*)&Bt[g * K + 2 * t + 0];  // Bt[g][2t..2t+1]
    b1 = *(const uint32_t*)&Bt[g * K + 2 * t + 8];  // Bt[g][2t+8..2t+9]

    float d[4] = {0.f, 0.f, 0.f, 0.f};

    mma_16816(d, a, b0, b1);

    // store in C/D layout - d[0], d[1] on row g, d[2], d[3] on row g + 8
    C[g * N + 2 * t + 0] = d[0];  // C[g][2t+0]
    C[g * N + 2 * t + 1] = d[1];  // C[g][2t+1]
    C[(8 + g) * N + 2 * t + 0] = d[2];  // C[8+g][2t+0]
    C[(8 + g) * N + 2 * t + 1] = d[3];  // C[8+g][2t+1]
}

// host harness

// fp64 cpu reference
static void reference(const std::vector<float>& A, const std::vector<float>& Bt, std::vector<float>& C) {
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (double)A[m * K + k] * (double)Bt[n * K + k];
            C[m * N + n] = (float)acc;
        }
}

// which lane / reg the C layout says owns (m, n)
static void c_owner(int m, int n, int& lane, int& e) {
    lane = (m & 7) * 4 + (n >> 1);
    e = 2 * (m >> 3) + (n & 1);
}

static bool run_test(const char* name, const std::vector<float>& hA, const std::vector<float>& hBt, bool probe) {
    std::vector<__half> hA16(M * K), hBt16(N * K);
    for (int i = 0; i < M * K; ++i) hA16[i] = __float2half(hA[i]);
    for (int i = 0; i < N * K; ++i) hBt16[i] = __float2half(hBt[i]);

    std::vector<float> ref(M * N), got(M * N, NAN);
    reference(hA, hBt, ref);

    __half *dA, *dBt;
    float* dC;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dBt, N * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA16.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBt, hBt16.data(), N * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dC, got.data(), M * N * sizeof(float), cudaMemcpyHostToDevice));  // NaN sentinel

    mma_layout_kernel<<<1, 32>>>(dA, dBt, dC);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dA); cudaFree(dBt); cudaFree(dC);

    int bad = 0;
    for (int i = 0; i < M * N; ++i) bad += !(got[i] == ref[i]);

    printf("\n[%s] %s  (%d / %d cells wrong)\n", name, bad ? "FAIL" : "PASS", bad, M * N);
    if (!bad) return true;

    // grid - . = correct, X = wrong value, U = unwritten (still NaN)
    printf("        n: 0 1 2 3 4 5 6 7\n");
    for (int m = 0; m < M; ++m) {
        printf("   m=%2d    ", m);
        for (int n = 0; n < N; ++n) {
            float v = got[m * N + n];
            printf("%c ", std::isnan(v) ? 'U' : (v == ref[m * N + n] ? '.' : 'X'));
        }
        printf("%s\n", m == 7 ? "   <- rows 8-15 below use c2, c3" : "");
    }

    printf("   first mismatches:\n");
    int shown = 0;
    for (int m = 0; m < M && shown < 8; ++m)
        for (int n = 0; n < N && shown < 8; ++n) {
            float v = got[m * N + n], r = ref[m * N + n];
            if (v == r) continue;
            int lane, e;
            c_owner(m, n, lane, e);
            printf("     C[%2d][%d]: got %-8g want %-8g  (layout owner: lane %2d, c%d)", m, n, v, r, lane, e);
            // probe values decode back to the cell they came from
            if (probe && !std::isnan(v) && v >= 0 && v < 256 && v == std::floor(v)) {
                int pm = (int)v / 16, pn = (int)v % 16;
                if (pn < N) printf("  <- this value belongs to C[%d][%d]", pm, pn);
            }
            printf("\n");
            ++shown;
        }
    return false;
}

int main() {
    // test 1 - probe
    std::vector<float> A(M * K, 0.f), Bt(N * K, 0.f);
    for (int m = 0; m < M; ++m) { A[m * K + 0] = (float)m; A[m * K + 1] = 1.f; }
    for (int n = 0; n < N; ++n) { Bt[n * K + 0] = 16.f; Bt[n * K + 1] = (float)n; }
    bool ok1 = run_test("probe: C[m][n] = 16m + n", A, Bt, true);

    // test 2 - dense small ints, every k used
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) A[m * K + k] = (float)(((m * 3 + k * 5) % 7) - 3);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) Bt[n * K + k] = (float)(((n * 5 + k * 3 + 1) % 5) - 2);
    bool ok2 = run_test("dense: all k", A, Bt, false);

    printf("\n%s\n", ok1 && ok2 ? "ALL PASS: layout understood." : "Not yet. Use the grids above to find the pattern.");
    return ok1 && ok2 ? 0 : 1;
}
