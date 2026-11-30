// generated pattern: one (head dim, dtype) instantiation per file, compiled in parallel
#include "launch.cuh"

namespace fa2 {
bool dispatch_d64_bf16(int br, int bc, bool causal, const Args &a) { return dispatch<64, __nv_bfloat16>(br, bc, causal, a); }
}  // namespace fa2
