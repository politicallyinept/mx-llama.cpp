#pragma once

#include "common.cuh"

// Exact sparse QSA prefill attention for gfx906 (see fattn-qsa-gcn.cu). fa = a FLASH_ATTN_EXT whose mask is a
// TOP_K_MASK. Returns true when it computed fa (the dense attention must not run), false when the path does not apply.
// GGML_CUDA_FA_QSA=1 enables it (default off); GGML_CUDA_FA_QSA_MIN_T (16), GGML_CUDA_FA_QSA_MIN_KV (2304),
// GGML_CUDA_FA_QSA_NSEG (0 = auto), GGML_CUDA_FA_QSA_STATS=1 (per call, syncs: debug only).
bool ggml_cuda_flash_attn_qsa(ggml_backend_cuda_context & ctx, ggml_tensor * fa);
