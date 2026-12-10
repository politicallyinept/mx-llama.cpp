#pragma once

#include "common.cuh"

// GDN decode gate chain fusion (ported from CV hc-dec.cu): MUL_MAT(alpha) -> RESHAPE -> ADD(dt) -> SOFTPLUS -> MUL(A)
// and MUL_MAT(beta) -> RESHAPE -> SIGMOID in one kernel. Env gate GGML_CUDA_GDN_AB_DEC (default OFF here, ON in CV).
bool ggml_cuda_gdn_ab_dec_supported(int cc, const ggml_tensor * mm_a, const ggml_tensor * add, const ggml_tensor * sp,
                                    const ggml_tensor * mul, const ggml_tensor * mm_b, const ggml_tensor * sig);
void ggml_cuda_gdn_ab_dec(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_a, const ggml_tensor * add, const ggml_tensor * mm_b,
                          ggml_tensor * gate, ggml_tensor * sig);

// GDN decode convolution chain for one token: CONCAT(state, x) -> CPY(new state), SSM_CONV -> SILU, and the l2 norms of the q and k heads
// (RMS_NORM -> SCALE), one launch of one block per 128-wide head. Env gate GGML_CUDA_GDN_CONV_DEC, default OFF.
struct ggml_cuda_gdn_conv_dec_match {
    const ggml_tensor * cat, * x, * store, * conv, * silu, * norm[2], * out[2];
    int last; // node index of the last fused node
};
bool ggml_cuda_gdn_conv_dec_find(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_dec_match & m); // graph shape only
bool ggml_cuda_gdn_conv_dec_supported(int cc, const ggml_cuda_gdn_conv_dec_match & m);
void ggml_cuda_gdn_conv_dec(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_dec_match & m);
