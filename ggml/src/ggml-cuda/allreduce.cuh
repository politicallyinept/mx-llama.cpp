#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// Fused-epilogue wire (GGML_CUDA_AR_P2P_FUSED): arm the next AllReduce on `lane` for a producer
// whose output tensor data is `dst` with `ne` elements. Enqueues the ring-reuse wait on `stream`,
// and returns the lane's own bf16 partial slot and its inbox slot (written remotely by the peer's
// producer) via part/inbox. The producer's epilogue double-stores its bf16 partial there; the next
// ggml_cuda_ar_allreduce for this tensor runs only the event-ordered local combine.
bool ggml_cuda_ar_fuse_arm(
    ggml_cuda_ar_pipeline * pipeline, int lane, cudaStream_t stream,
    void * dst, int64_t ne, void ** part, void ** inbox);

// Clear any armed fused-epilogue state without combining.
void ggml_cuda_ar_fuse_disarm(ggml_cuda_ar_pipeline * pipeline);

