#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// ruquant: ADD, RMS_NORM and MUL (by a weight row) in one launch
bool ggml_cuda_add_rms_norm_mul_supported(const ggml_tensor * add, const ggml_tensor * rms_norm, const ggml_tensor * mul);

void ggml_cuda_op_add_rms_norm_mul_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm,
                                        ggml_tensor * mul);

// ruquant: RMS_NORM, MUL (weight), then UNARY silu (gate) and MUL, in one launch
bool ggml_cuda_rms_norm_mul_silu_gate_supported(const ggml_tensor * rms_norm, const ggml_tensor * mul_w,
                                               const ggml_tensor * silu, const ggml_tensor * mul_gate);

void ggml_cuda_op_rms_norm_mul_silu_gate_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul_w,
                                              ggml_tensor * silu, ggml_tensor * mul_gate);

// ruquant: two RMS_NORM + SCALE pairs of one shape (l2 norms of q and k) in one launch
bool ggml_cuda_rms_norm_scale_pair_supported(const ggml_tensor * norm0, const ggml_tensor * scale0, const ggml_tensor * norm1,
                                            const ggml_tensor * scale1);

void ggml_cuda_op_rms_norm_scale_pair_fused(ggml_backend_cuda_context & ctx, ggml_tensor * norm0, ggml_tensor * scale0,
                                           ggml_tensor * norm1, ggml_tensor * scale1);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
