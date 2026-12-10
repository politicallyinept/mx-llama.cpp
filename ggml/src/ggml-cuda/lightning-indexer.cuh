#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// FLASH_ATTN_EXT of one query that reads only the KV rows its mask selects; false: not taken
bool ggml_cuda_flash_attn_sel(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
