// PyTorch binding: fa2._C.forward(q, k, v, causal, softmax_scale, br, bc) -> o
// q, k, v: [B, N, H, D] CUDA tensors, fp16 or bf16, same shape and dtype; o has the same shape and dtype.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>
#include <limits>
#include <vector>

namespace fa2 {
struct Args {
    const void *q, *k, *v;
    void *o;
    int B, N, H;
    float scale;
    cudaStream_t stream;
};
bool dispatch_d32_fp16(int, int, bool, const Args &);
bool dispatch_d64_fp16(int, int, bool, const Args &);
bool dispatch_d128_fp16(int, int, bool, const Args &);
bool dispatch_d32_bf16(int, int, bool, const Args &);
bool dispatch_d64_bf16(int, int, bool, const Args &);
bool dispatch_d128_bf16(int, int, bool, const Args &);
}  // namespace fa2

static const std::vector<std::pair<int, int>> kTiles = {{32, 16}, {32, 32}, {64, 16}, {64, 32}, {64, 64}, {128, 32}};

static bool tile_fits(int br, int bc, int d) { return 2 * (br * d + 4 * bc * d) <= 48 * 1024; }

std::vector<std::pair<int, int>> tiles(int64_t d) {
    std::vector<std::pair<int, int>> out;
    for (auto [br, bc] : kTiles)
        if (tile_fits(br, bc, (int)d)) out.push_back({br, bc});
    return out;
}

torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal, double softmax_scale,
                      int64_t br, int64_t bc) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "fa2: q, k, v must be CUDA tensors");
    TORCH_CHECK(q.dim() == 4, "fa2: expected [B, N, H, D], got ", q.sizes());
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "fa2: q, k, v must have the same shape");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "fa2: q, k, v must have the same dtype");
    const auto dt = q.scalar_type();
    TORCH_CHECK(dt == torch::kHalf || dt == torch::kBFloat16, "fa2: dtype must be float16 or bfloat16, got ", dt);
    const int64_t B = q.size(0), N = q.size(1), H = q.size(2), D = q.size(3);
    TORCH_CHECK(D == 32 || D == 64 || D == 128, "fa2: head dim must be 32, 64 or 128, got ", D);
    TORCH_CHECK(B <= 65535 && H <= 65535, "fa2: B and H must be <= 65535 (grid limits)");
    TORCH_CHECK(N * H * D < std::numeric_limits<int>::max(), "fa2: N * H * D must fit in int32");
    TORCH_CHECK(tile_fits((int)br, (int)bc, (int)D), "fa2: tile ", br, "x", bc, " needs more than 48 KB of shared "
                "memory at head dim ", D, "; see fa2.tiles(", D, ")");

    c10::cuda::CUDAGuard guard(q.device());
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous();
    auto o = torch::empty_like(q);
    if (N == 0 || B == 0 || H == 0) return o;

    fa2::Args a{q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(), (int)B, (int)N, (int)H,
                (float)softmax_scale, at::cuda::getCurrentCUDAStream()};
    const bool half = dt == torch::kHalf;
    bool ok = false;
    switch (D) {
        case 32:  ok = half ? fa2::dispatch_d32_fp16(br, bc, causal, a) : fa2::dispatch_d32_bf16(br, bc, causal, a); break;
        case 64:  ok = half ? fa2::dispatch_d64_fp16(br, bc, causal, a) : fa2::dispatch_d64_bf16(br, bc, causal, a); break;
        case 128: ok = half ? fa2::dispatch_d128_fp16(br, bc, causal, a) : fa2::dispatch_d128_bf16(br, bc, causal, a); break;
    }
    TORCH_CHECK(ok, "fa2: tile ", br, "x", bc, " is not compiled; see fa2.tiles(", D, ")");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "FlashAttention-2 forward (mma.sync)");
    m.def("tiles", &tiles, "compiled (B_r, B_c) tiles that fit for a head dim");
}
