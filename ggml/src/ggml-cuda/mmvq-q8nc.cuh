#pragma once

#include "common.cuh"

// Canonical Q8_0 mat-vec at 2-4 columns (the dense MTP verify) on gfx906: every column's q8_1 activations staged in
// LDS per block, 16 lanes to a row, 64 (or 32) rows to a block; optionally the fused gate + SwiGLU/GeGLU. The stock
// mmvq reads each column's activation blocks from global memory per weight block, and 3 columns of a 5120-wide row
// spill the 16 KB L1. Returns false when the shape does not qualify. Opt-in (GGML_CUDA_MMVQ_Q8NC=1): no faster than
// the stock mmvq on Qwen3.8-27B Q8_0, see the .cu.
bool ggml_cuda_mmvq_q8nc(const void * vx, const void * vy, float * dst, const void * vgate, ggml_glu_op glu_op,
                         int ncols_x, int nrows_x, int ncols_dst, int stride_row_x, int stride_col_y, int stride_col_dst,
                         cudaStream_t stream);
