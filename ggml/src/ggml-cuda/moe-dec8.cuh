#pragma once
#include "common.cuh"

// one-token MoE down projection of every used expert, weighted and summed, in one launch, see moe-dec8.cu
struct ggml_cuda_moe_dec8_args {
    const ggml_tensor * glu;        // f32 [M, n_used], the SWIGLU output, one token
    const ggml_tensor * ids;        // i32 [n_used]
    const ggml_tensor * weights;    // f32 [n_used], router weights
    const ggml_tensor * down_exps;  // q8_0 [M, N, n_expert]
    ggml_tensor *       dst;        // f32 [N], the weighted sum over the used experts
};
bool ggml_cuda_moe_dec8_supported(int cc, const ggml_cuda_moe_dec8_args & a);
void ggml_cuda_moe_dec8(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_dec8_args & a);
