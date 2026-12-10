#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// decode fusion of the hyper-connection entry, see dsv4-hc.cu
bool ggml_cuda_hc_up_mix1_supported(int cc, const ggml_tensor * scale, const ggml_tensor * silu, const ggml_tensor * mm, const ggml_tensor * pre);
void ggml_cuda_hc_up_mix1(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * mm, ggml_tensor * pre);
