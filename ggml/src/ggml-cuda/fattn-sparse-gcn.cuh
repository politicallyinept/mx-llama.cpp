#pragma once

#include "common.cuh"

// Sparse decode / MTP-verify flash attention for GCN: reads only the K/V rows the mask leaves visible (union over the
// query rows), then runs the tile kernel on them. GGML_CUDA_FA_SPARSE_GCN=1 (default off). See fattn-sparse-gcn.cu.
bool ggml_cuda_flash_attn_sparse_gcn_supported(const ggml_tensor * dst);
void ggml_cuda_flash_attn_sparse_gcn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
