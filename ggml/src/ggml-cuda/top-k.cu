#include "argsort.cuh"
#include "top-k.cuh"

#include <cstdlib>

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

// Count, prefix and gather in a fixed block/thread order. The previous atomic
// gather returned the right set in a launch-order-dependent permutation, which
// changes downstream floating-point reductions when TOP_K feeds sparse attention.
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_count(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_counts,
        int ncols,
        int blocks_per_row) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const top_k_radix_state state = states[row];
    __shared__ int counts[2][BLOCK_SIZE];

    int greater = 0;
    int equal = 0;

    for (int64_t col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        greater += key > state.prefix;
        equal += key == state.prefix;
    }

    counts[0][tid] = greater;
    counts[1][tid] = equal;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            counts[0][tid] += counts[0][tid + stride];
            counts[1][tid] += counts[1][tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        block_counts[offset + 0] = counts[0][0];
        block_counts[offset + 1] = counts[1][0];
    }
}

template<int RADIX_BITS>
static __global__ void top_k_radix_offsets(
        int * __restrict__ block_counts,
        int blocks_per_row) {
    constexpr int NBINS = 1 << RADIX_BITS;
    const int row = blockIdx.x;
    int greater_offset = 0;
    int equal_offset = 0;

    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        const int greater = block_counts[offset + 0];
        const int equal = block_counts[offset + 1];
        block_counts[offset + 0] = greater_offset;
        block_counts[offset + 1] = equal_offset;
        greater_offset += greater;
        equal_offset += equal;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const top_k_radix_state * __restrict__ states,
        const int * __restrict__ block_offsets,
        int ncols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    const top_k_radix_state state = states[row];
    __shared__ int counts[2][BLOCK_SIZE];

    int greater = 0;
    int equal = 0;
    for (int col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        greater += key > state.prefix;
        equal += key == state.prefix;
    }

    counts[0][tid] = greater;
    counts[1][tid] = equal;
    __syncthreads();
    for (int stride = 1; stride < BLOCK_SIZE; stride <<= 1) {
        int add_greater = 0;
        int add_equal = 0;
        if (tid >= stride) {
            add_greater = counts[0][tid - stride];
            add_equal = counts[1][tid - stride];
        }
        __syncthreads();
        counts[0][tid] += add_greater;
        counts[1][tid] += add_equal;
        __syncthreads();
    }

    const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
    int greater_pos = block_offsets[offset + 0] + counts[0][tid] - greater;
    int equal_pos = block_offsets[offset + 1] + counts[1][tid] - equal;

    for (int col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > state.prefix) {
            row_dst[greater_pos++] = col;
        } else if (key == state.prefix) {
            if (equal_pos < state.rank) {
                row_dst[k - state.rank + equal_pos] = col;
            }
            ++equal_pos;
        }
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);

    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_count<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, states, histograms, ncols, blocks_per_row);
        top_k_radix_offsets<RADIX_BITS>
            <<<iter_nrows, 1, 0, stream>>>(histograms, blocks_per_row);
        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, states, histograms, ncols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// ---- one row of up to 8192 values in one block (gfx906): bisection for the k-th largest key, then the ids in index order ----
// GGML_CUDA_TOP_K_ONE=1, default off. The ids are not sorted by value, equal values go to the lower index first.
#define TOP_K_ONE_NT 512
#define TOP_K_ONE_J  16

__launch_bounds__(TOP_K_ONE_NT)
static __global__ void top_k_one_row(const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k) {
    constexpr int NW = TOP_K_ONE_NT/64;
    // one block per row (contiguous rows of src and dst)
    src += (int64_t) blockIdx.x*ncols;
    dst += (int64_t) blockIdx.x*k;
    __shared__ int cnt[2][NW];
    __shared__ int cg[TOP_K_ONE_J][NW];
    __shared__ int ce[TOP_K_ONE_J][NW];
    const int tid  = threadIdx.x;
    const int lane = tid % 64;
    const int wave = tid / 64;
    const int nj   = (ncols + TOP_K_ONE_NT - 1)/TOP_K_ONE_NT;
    uint32_t key[TOP_K_ONE_J];
    for (int j = 0; j < nj; ++j) {
        const int i = tid + j*TOP_K_ONE_NT;
        key[j] = 0; // never selected
        if (i < ncols) {
            const uint32_t u = __float_as_uint(src[i]);
            key[j] = max(1u, u & 0x80000000u ? ~u : u | 0x80000000u); // larger value, larger key
        }
    }
    // the largest t with at least k keys >= t
    uint32_t t = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = t | (1u << bit);
        int c = 0;
        for (int j = 0; j < nj; ++j) {
            c += __popcll(__ballot(key[j] >= cand));
        }
        // two buffers: one is read while the other is written
        if (lane == 0) {
            cnt[bit & 1][wave] = c;
        }
        __syncthreads();
        int total = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            total += cnt[bit & 1][w];
        }
        if (total >= k) {
            t = cand;
        }
    }
    for (int j = 0; j < nj; ++j) {
        const unsigned long long g = __ballot(key[j] > t), e = __ballot(key[j] == t);
        if (lane == 0) {
            cg[j][wave] = __popcll(g);
            ce[j][wave] = __popcll(e);
        }
    }
    __syncthreads();
    int ng = 0; // keys above t
    for (int j = 0; j < nj; ++j) {
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            ng += cg[j][w];
        }
    }
    int pg = 0, pe = ng;
    for (int j = 0; j < nj; ++j) {
        for (int w = 0; w < wave; ++w) {
            pg += cg[j][w];
            pe += ce[j][w];
        }
        const unsigned long long g = __ballot(key[j] > t), e = __ballot(key[j] == t), below = (1ull << lane) - 1;
        if (key[j] > t) {
            dst[pg + __popcll(g & below)] = tid + j*TOP_K_ONE_NT;
        } else if (key[j] == t) {
            const int o = pe + __popcll(e & below);
            if (o < k) {
                dst[o] = tid + j*TOP_K_ONE_NT;
            }
        }
        for (int w = wave; w < NW; ++w) {
            pg += cg[j][w];
            pe += ce[j][w];
        }
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

    static const bool one_row = [] { const char * e = getenv("GGML_CUDA_TOP_K_ONE"); return e && atoi(e) != 0; }();
    // GGML_CUDA_TOP_K_ONE_ROWS (default 16): up to this many rows run as one block each (decode / MTP verify widths: the
    // QSA indexer's selection otherwise takes the 6-kernel radix path, ~0.3 ms per token at 20K context on Qwen4)
    static const int one_rows = [] { const char * e = getenv("GGML_CUDA_TOP_K_ONE_ROWS"); return e ? atoi(e) : 16; }();
    if (one_row && nrows >= 1 && nrows <= std::max(1, one_rows) && dst->nb[1] == (size_t) k*sizeof(int) && ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC && ncols <= TOP_K_ONE_NT*TOP_K_ONE_J && k <= ncols &&
            GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[device].cc)) {
        top_k_one_row<<<(unsigned) nrows, TOP_K_ONE_NT, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
