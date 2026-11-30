// generated pattern: one (head dim, dtype) instantiation per file, compiled in parallel
#include "launch.cuh"

namespace fa2 {
bool dispatch_d128_bf16(int br, int bc, bool causal, const Args &a) { return dispatch<128, __nv_bfloat16>(br, bc, causal, a); }
}  // namespace fa2
