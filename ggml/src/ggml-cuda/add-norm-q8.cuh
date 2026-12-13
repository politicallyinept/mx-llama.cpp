#pragma once

#include "common.cuh"

// One-launch decode prologue of a sublayer: s = a + b (the residual sum, kept for the next residual add),
// y = rms_norm(s) * w (f32, for the consumers that read it as is) and, when q is given, y as q8_1 in the plain row
// layout of quantize_q8_1 (the q8_1 cache entry of the next quantized mat-vec). Replaces ADD, RMS_NORM+MUL and the
// consumer's quantize (GGML_CUDA_ADD_NORM_Q8).
bool ggml_cuda_add_norm_q8_supported(const ggml_tensor * add, const ggml_tensor * norm, const ggml_tensor * mul);
void ggml_cuda_add_norm_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * add, const ggml_tensor * norm, const ggml_tensor * mul,
                           void * q8_1);
