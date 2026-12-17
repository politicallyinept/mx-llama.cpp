#include "common.cuh"
#include "mmid.cuh"

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

template <bool increment_nex_prev, bool write_to_store>
static __device__ __forceinline__ void check_experts(
        mm_ids_helper_store * store, int & nex_prev, int & it_compact,
        const int expert, const int it, const int iex, const int expert_found) {
    if (increment_nex_prev) {
        nex_prev += expert_found < expert;
    }

    if (write_to_store) {
        const ggml_cuda_thread_mask_t iex_used = ggml_cuda_ballot(expert_found == expert);
        const ggml_cuda_thread_mask_t mask = (ggml_cuda_thread_mask_t(1) << threadIdx.x) - 1;
        const int it_compact_offset = ggml_cuda_popc(iex_used & mask);

        if (expert_found == expert) {
            store[it_compact + it_compact_offset] = mm_ids_helper_store(it, iex);
        }

        it_compact += ggml_cuda_popc(iex_used);
    }
}

static __device__ __forceinline__ void dump_store(
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_expert_used, const int nchannels_y, const int sis1, const bool write_inverse,
        const mm_ids_helper_store * __restrict__ store, const int nex_prev, int & n_dumped, const int it_compact) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + n_dumped + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + n_dumped + itc;
        } else {
            ids_src1[nex_prev + n_dumped + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }
    n_dumped += it_compact;
}

constexpr int n_unroll = 4; // Manually unroll this many loop iterations for better performance.

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The first (n_tokens*n_expert_used + J - 1) / tile_width elements of tile_spec contain the specication for
//   matrix multiplication tiles at token positions which are exactly divided by tile_width.
// Additionally the following n_expert elements of tile_spec may contain additional tiles that fall between these seams.
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const uint3 tile_width,
        const int si1, const int sis1, const bool write_inverse, const int ne_store) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    const int expert = blockIdx.x; // The expert this CUDA block handles.

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int n_dumped   = 0; // Number of data values that have been dumped to output buffers.
    int it_compact = 0; // Running index for the compact slice of this expert.

    // Step 1:   Iterate over n_tokens, increment nex_prev to determine the output indices, fill up store.
    // Step 1.5: If the store does not have enough space to hold all values, iterate over the rest of the tokens just to increment nex_prev.
    // Step 2:   Dump the stored values using nex_prev to get the correct output indices.
    // Step 3:   If we were not able to process all values, resume at the index up to which we were able to dump the output and re-do.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        int it = 0;
        for (; it < n_tokens && it_compact + max(warp_size, n_expert_used) <= ne_store; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it_dumped = it;
        for (; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (int it = it_dumped; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + max(warp_size, n_expert_used) >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.

        int it0 = 0;
        for (; it0 < n_tokens && it_compact + n_unroll*warp_size <= ne_store; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it0_dumped = it0;
        for (; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (it0 = it0_dumped; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + warp_size >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    int col_low  = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_dumped);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    while (col_high > fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width)]
            = {expert, col_low, col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    tile_spec[fastdiv(n_tokens*n_expert_used + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);

    const uint3 tile_width_fd = init_fastdiv_values(tile_width);

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t ne_shared_pad = n_expert_used_template == 0 ? std::max(n_expert_used_var, warp_size) : n_unroll*warp_size;
    const size_t nbytes_store_core = std::min(smpbo - ne_shared_pad * sizeof(mm_ids_helper_store), n_tokens * sizeof(mm_ids_helper_store));
    const size_t nbytes_shared = nbytes_store_core + ne_shared_pad * sizeof(mm_ids_helper_store);
    const size_t ne_store = nbytes_shared / sizeof(mm_ids_helper_store);
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, tile_spec, n_tokens, n_expert_used_var, nchannels_y, tile_width_fd, si1, sis1, write_inverse, ne_store);
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
    }
}

// ---------------------------------------------------------------------------
// CV expert-bounds ids helper (legacy API for the CV MoE vec / GCN GEMM paths)
// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_bounds_store {
    uint32_t data;

    __device__ mm_ids_bounds_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_bounds_store) == 4, "unexpected size for mm_ids_bounds_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_bounds_pow2 { static constexpr int value = 2*mm_ids_bounds_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_bounds_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_bounds_pow2<0> { static constexpr int value = 1; };

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The upper and lower bounds for the ith expert in the compact src1 tensor are stored in expert_bounds[i:i+1].
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_bounds_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert = blockIdx.x;

    // token slots per warp lane group, padded to a power of 2 so a warp divides evenly
    constexpr int neu_padded = mm_ids_bounds_pow2<n_expert_used_template>::value;
    static_assert(n_expert_used_template == 0 || (neu_padded <= warp_size && warp_size % neu_padded == 0), "bad n_expert_used");
    // lanes walk the slots token-major, slot-minor: the generic path one token per step (n_expert_used lanes, in
    // groups of warp_size), the specialized one warp_size/neu_padded tokens per step
    constexpr int tok_per_step = n_expert_used_template == 0 ? 1 : warp_size/neu_padded;
    const int n_iex_steps = n_expert_used_template == 0 ? (n_expert_used + warp_size - 1)/warp_size : 1;
    auto slot_expert = [&](const int it0, const int s, int & it, int & iex) {
        if constexpr (n_expert_used_template == 0) {
            it  = it0;
            iex = s*warp_size + threadIdx.x;
            return iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;
        } else {
            it  = it0 + threadIdx.x / neu_padded;
            iex = threadIdx.x % neu_padded;
            return (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ? ids[it*si1 + iex] : INT_MAX;
        }
    };

    // Pass 1: slots of lower experts (the start of this expert's compact range).
    int nex_prev = 0;
    for (int it0 = 0; it0 < n_tokens; it0 += tok_per_step) {
        for (int s = 0; s < n_iex_steps; ++s) {
            int it, iex;
            nex_prev += slot_expert(it0, s, it, iex) < expert;
        }
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);

    // Pass 2: every slot that uses this expert, in slot order. A token may list the same expert more than once (the op
    // allows it; a router's top-k does not): each such slot gets its own compact row. (Previously the slots were staged
    // in shared memory at one entry per token, so repeated ids left rows of the range unwritten.)
    int it_compact = 0;
    const int lane = threadIdx.x;
    for (int it0 = 0; it0 < n_tokens; it0 += tok_per_step) {
        for (int s = 0; s < n_iex_steps; ++s) {
            int it, iex;
            const bool used = slot_expert(it0, s, it, iex) == expert;
            const ggml_cuda_thread_mask_t m = ggml_cuda_ballot(used);
            if (used) {
                const int itc = it_compact + ggml_cuda_popc(m & ((((ggml_cuda_thread_mask_t) 1) << lane) - 1));
                ids_dst[nex_prev + itc] = it*n_expert_used + iex;
                // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
                if (write_inverse) {
                    ids_src1[it*n_expert_used + iex] = nex_prev + itc;
                } else {
                    ids_src1[nex_prev + itc] = it*sis1 + iex % nchannels_y;
                }
            }
            it_compact += ggml_cuda_popc(m);
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    expert_bounds[expert] = nex_prev;

    if (expert < static_cast<int>(gridDim.x) - 1) {
        return;
    }

    expert_bounds[gridDim.x] = nex_prev + it_compact;
}

template <int n_expert_used_template>
static void mm_ids_bounds_launch(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_bounds_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_bounds_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    GGML_UNUSED(smpbo);
    mm_ids_bounds_helper<n_expert_used_template><<<num_blocks, block_size, 0, stream>>>
        (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse);
}

// Stable counting sort: tokens are split into chunks of MM_IDS_BOUNDS_CHUNK. Pass 1 counts slots per (chunk, expert),
// pass 2 turns the counts into per-(chunk, expert) write offsets and the expert bounds, pass 3 walks each chunk's
// tokens in order and scatters. Repeated experts within one token are ranked by slot (see mm_ids_bounds_scatter).
static constexpr int MM_IDS_BOUNDS_CHUNK = 64;

static __global__ void mm_ids_bounds_count(const int32_t * __restrict__ ids, int32_t * __restrict__ counts,
        const int n_experts, const int n_tokens, const int n_expert_used, const int si1) {
    extern __shared__ int cnt[];
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        cnt[e] = 0;
    }
    __syncthreads();
    const int it0 = blockIdx.x*MM_IDS_BOUNDS_CHUNK;
    const int it1 = min(it0 + MM_IDS_BOUNDS_CHUNK, n_tokens);
    for (int s = threadIdx.x; s < (it1 - it0)*n_expert_used; s += blockDim.x) {
        const int it  = it0 + s / n_expert_used;
        const int iex = s % n_expert_used;
        atomicAdd(&cnt[ids[it*si1 + iex]], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        counts[blockIdx.x*n_experts + e] = cnt[e];
    }
}

// one block, one thread per expert (n_experts <= 1024)
static __global__ void mm_ids_bounds_offsets(int32_t * __restrict__ counts, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_chunks) {
    extern __shared__ int scan[];
    const int e = threadIdx.x;
    int total = 0;
    if (e < n_experts) {
        for (int c = 0; c < n_chunks; ++c) {
            total += counts[c*n_experts + e];
        }
    }
    scan[e] = total;
    __syncthreads();
    for (int off = 1; off < (int) blockDim.x; off *= 2) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    if (e >= n_experts) {
        return;
    }
    int pos = scan[e] - total; // exclusive prefix over experts
    expert_bounds[e] = pos;
    if (e == n_experts - 1) {
        expert_bounds[n_experts] = scan[e];
    }
    for (int c = 0; c < n_chunks; ++c) { // counts -> write offsets, in place
        const int n = counts[c*n_experts + e];
        counts[c*n_experts + e] = pos;
        pos += n;
    }
}

static __global__ void mm_ids_bounds_scatter(const int32_t * __restrict__ ids, const int32_t * __restrict__ offsets,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1,
        const bool write_inverse) {
    extern __shared__ int off[];
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        off[e] = offsets[blockIdx.x*n_experts + e];
    }
    __syncthreads();
    const int it0 = blockIdx.x*MM_IDS_BOUNDS_CHUNK;
    const int it1 = min(it0 + MM_IDS_BOUNDS_CHUNK, n_tokens);
    // does any token of this chunk repeat an expert? (never for a router's top-k: then the single-pass loop below)
    __shared__ int any_dup;
    if (threadIdx.x == 0) {
        any_dup = 0;
    }
    __syncthreads();
    // one thread per token, its ids in registers (n_expert_used <= 16; more: assume repeats, take the ranked path)
    for (int it = it0 + threadIdx.x; it < it1; it += blockDim.x) {
        if (n_expert_used > 16) {
            any_dup = 1;
            break;
        }
        int v[16];
        bool dup = false;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < n_expert_used) {
                v[i] = ids[it*si1 + i];
#pragma unroll
                for (int j = 0; j < i; ++j) {
                    dup = dup || v[j] == v[i];
                }
            }
        }
        if (dup) {
            any_dup = 1;
        }
    }
    __syncthreads();
    if (!any_dup) {
        for (int it = it0; it < it1; ++it) {
            for (int iex = threadIdx.x; iex < n_expert_used; iex += blockDim.x) {
                const int pos = off[ids[it*si1 + iex]]++;
                ids_dst[pos] = it*n_expert_used + iex;
                if (write_inverse) {
                    ids_src1[it*n_expert_used + iex] = pos;
                } else {
                    ids_src1[pos] = it*sis1 + iex % nchannels_y;
                }
            }
            __syncthreads(); // the next token may use the same experts
        }
        return;
    }
    for (int it = it0; it < it1; ++it) {
        const int32_t * id = ids + it*si1;
        // a token may list an expert more than once (the op allows it; a router's top-k does not): slot iex takes the
        // position after its earlier repeats, and the first occurrence advances the expert's offset by the repeat count
        // (a plain off[e]++ from several lanes would race)
        for (int iex = threadIdx.x; iex < n_expert_used; iex += blockDim.x) {
            const int e = id[iex];
            int rank = 0;
            for (int j = 0; j < iex; ++j) {
                rank += id[j] == e;
            }
            const int pos = off[e] + rank;
            ids_dst[pos] = it*n_expert_used + iex;
            if (write_inverse) {
                ids_src1[it*n_expert_used + iex] = pos;
            } else {
                ids_src1[pos] = it*sis1 + iex % nchannels_y;
            }
        }
        __syncthreads(); // every lane has read off[] for this token
        for (int iex = threadIdx.x; iex < n_expert_used; iex += blockDim.x) {
            const int e = id[iex];
            bool first = true;
            int  cnt   = 0;
            for (int j = 0; j < n_expert_used; ++j) {
                first = first && !(j < iex && id[j] == e);
                cnt  += id[j] == e;
            }
            if (first) {
                off[e] += cnt;
            }
        }
        __syncthreads(); // the next token may use the same experts
    }
}

void ggml_cuda_launch_mm_ids_helper_bounds(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream,
        ggml_cuda_pool * pool) {
    static const bool no_sort = [] { const char * e = getenv("GGML_MM_IDS_NO_SORT"); return e && atoi(e) != 0; }();
    static bool sort_banner_done = false;
    if (no_sort && !sort_banner_done) {
        sort_banner_done = true;
        fprintf(stderr, "[mmids] parallel counting sort DISABLED (GGML_MM_IDS_NO_SORT)\n");
    }
    if (pool && !no_sort && n_tokens >= 2*MM_IDS_BOUNDS_CHUNK && n_experts <= 1024 && n_expert_used <= 1024) {
        static bool sort_active = false;
        if (!sort_active) {
            sort_active = true;
            fprintf(stderr, "[mmids] parallel counting-sort path ACTIVE: mm_ids_bounds_count/mm_ids_bounds_offsets/mm_ids_bounds_scatter "
                            "(n_tokens=%d n_experts=%d n_expert_used=%d)\n", n_tokens, n_experts, n_expert_used);
        }
        const int n_chunks = (n_tokens + MM_IDS_BOUNDS_CHUNK - 1) / MM_IDS_BOUNDS_CHUNK;
        ggml_cuda_pool_alloc<int32_t> counts(*pool, (size_t) n_chunks*n_experts);
        const size_t smem = n_experts*sizeof(int);
        mm_ids_bounds_count<<<n_chunks, 256, smem, stream>>>(ids, counts.get(), n_experts, n_tokens, n_expert_used, si1);
        const int threads = std::max(32, 1 << (32 - __builtin_clz(std::max(n_experts - 1, 1))));
        mm_ids_bounds_offsets<<<1, threads, threads*sizeof(int), stream>>>(counts.get(), expert_bounds, n_experts, n_chunks);
        const int scatter_threads = n_expert_used <= 32 ? 32 : 64;
        mm_ids_bounds_scatter<<<n_chunks, scatter_threads, smem, stream>>>(ids, counts.get(), ids_src1, ids_dst,
            n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse);
        return;
    }
    switch (n_expert_used) {
        case  2:
            mm_ids_bounds_launch< 2>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  4:
            mm_ids_bounds_launch< 4>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  6:
            mm_ids_bounds_launch< 6>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  8:
            mm_ids_bounds_launch< 8>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 10:
            mm_ids_bounds_launch<10>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 16:
            mm_ids_bounds_launch<16>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 32:
            mm_ids_bounds_launch<32>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        default:
            mm_ids_bounds_launch< 0>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
    }
}
