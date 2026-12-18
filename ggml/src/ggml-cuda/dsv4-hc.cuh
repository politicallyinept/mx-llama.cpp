#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// decode fusion of the hyper-connection entry, see dsv4-hc.cu
bool ggml_cuda_hc_up_mix1_supported(int cc, const ggml_tensor * scale, const ggml_tensor * silu, const ggml_tensor * mm, const ggml_tensor * pre);
// q8: optional q8_1 copy of pre for a following matvec (bit-equal to quantize_q8_1), see ggml_cuda_hc_up_mix1_q8_ok
void ggml_cuda_hc_up_mix1(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * silu, const ggml_tensor * mm, ggml_tensor * pre, void * q8 = nullptr);
bool ggml_cuda_hc_up_mix1_q8_ok(const ggml_tensor * mm, const ggml_tensor * pre);

// decode: hc_down + hc_inject on one vector, and the same behind HC_POST -> RMS_NORM -> MUL, see dsv4-hc.cu
bool ggml_cuda_hc_down_inject_supported(int cc, const ggml_tensor * down, const ggml_tensor * inject);
void ggml_cuda_hc_down_inject(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * inject);
bool ggml_cuda_hc_post_entry_supported(const ggml_tensor * post_w, const ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul);
void ggml_cuda_hc_post_entry(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in, const ggml_tensor * scale_out, const ggml_tensor * post,
        const ggml_tensor * norm, const ggml_tensor * mul, const ggml_tensor * down, const ggml_tensor * inject);

// gated HC_POST -> RMS_NORM -> MUL
bool ggml_cuda_hc_post_norm_supported(int cc, const ggml_tensor * post_w, const ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul);
void ggml_cuda_hc_post_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in, const ggml_tensor * post_w, const ggml_tensor * scale_out,
        const ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul, void * q8 = nullptr);
