#pragma once

#include "common.cuh"

// E1: Q8_0 mat-vec for GCN at 1..5 columns with one arithmetic for every width (see mmvq-q8w.cu). Returns false when it
// does not take the shape; the decision reads the matrix shape only, never ncols_dst.
bool ggml_cuda_mmvq_q8w(const void * vx, const void * vy, float * dst, const void * vgate, ggml_glu_op glu_op, float out_scale,
                        int ncols_x, int nrows_x, int ncols_dst, int stride_row_x, int stride_col_y, int stride_col_dst,
                        cudaStream_t stream);
