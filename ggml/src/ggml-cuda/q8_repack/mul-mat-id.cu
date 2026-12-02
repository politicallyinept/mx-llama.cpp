// MoE entry point (mul_mat_id) for repacked Q8_0 weights: route tokens to their
// experts, then run the mat-vec (single token) or tiled GEMM (multi-token) path.
#include "repack.cuh"
#include "repack-common.cuh"
#include "repack-kernels.cuh"
#include "gcn-u4-gemm.cuh"   // Tier-3.7b: GGML_CUDA_REPACK_Q4_0_TILED tiled GEMM
#include "w4a4-profile.h"   // GGML_CUDA_W4A4_PROFILE: resolved int4-knob presets
#include "../quantize.cuh"
#include "../mmq.cuh"
#include "../mmid.cuh"
#include "../w4a4_skip.cuh"   // Lever 2: GGML_CUDA_W4A4_SKIP prefix exclusion

// MTP parity lever 1 gates (see mul_mat_vec_repacked_coal in repack-kernels.cuh).
// Witness-enforced: the first coal launch logs one [MOE-COAL-REPACK] banner line.
static bool rp_moe_coal_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_RP_MOE_COAL");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static bool rp_moe_coal_type_ok(const ggml_tensor * src0) {
    return src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K;
}

static int rp_moe_coal_lpr(const ggml_tensor * src0, bool glu) {
    static const int env = [] { const char * e = getenv("GGML_CUDA_RP_MOE_COAL_LPR"); return e ? atoi(e) : 0; }();
    if (env == 8 || env == 16 || env == 32) {
        return env;
    }
    if (glu) {
        return src0->ne[0] >= 4096 ? 32 : 16;   // CV default: wide-K gate/up pairs take 32
    }
    return src0->ne[0] <= 1024 ? 8 : 16;        // CV default: short-K downs take 8
}

static int rp_moe_coal_rg() {
    static const int rg = [] { const char * e = getenv("GGML_CUDA_RP_MOE_COAL_RG"); return (e && atoi(e) >= 4) ? 4 : 1; }();
    return rg;
}

static void rp_moe_coal_launch(cudaStream_t stream, const ggml_tensor * src0,
        const uint8_t * w, const uint8_t * w_gate, const block_q8_1 * xq, float * dst_d,
        const int32_t * ids_src1, const int32_t * ids_dst, const int32_t * expert_bounds,
        int64_t ne00, int64_t ne01, int64_t ne02, size_t expert_stride,
        int64_t x_stride, uint32_t dst_s1, int64_t n_assign, int64_t n_tokens,
        const float * x_bias, const float * gate_bias, ggml_glu_op glu_op) {
    const bool glu = w_gate != nullptr;
    const bool q5  = src0->type == GGML_TYPE_Q5_K;
    const int  lpr = rp_moe_coal_lpr(src0, glu);
    const int  rg  = rp_moe_coal_rg();
    const size_t shm = (size_t) (GGML_PAD(ne00, MATRIX_ROW_PADDING) / QK8_1) * sizeof(block_q8_1);
    static bool witnessed = false;
    if (!witnessed) {
        witnessed = true;
        GGML_LOG_WARN("[MOE-COAL-REPACK] repacked long-span coal kernel engaged (type=%d glu=%d n_tokens=%lld LPR=%d RG=%d)\n",
                      (int) src0->type, (int) glu, (long long) n_tokens, lpr, rg);
    }
    const int rows_pb = (256 / lpr) * rg;
    const dim3 grid((unsigned) ((ne01 + rows_pb - 1) / rows_pb), (unsigned) n_assign, 1);
    auto go = [&](auto kern) {
        kern<<<grid, 256, shm, stream>>>(w, w_gate, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
            ids_src1, ids_dst, expert_bounds, (uint32_t) ne02, expert_stride,
            (uint32_t) x_stride, dst_s1, x_bias, gate_bias, glu_op);
    };
#define RP_COAL_L(Q5V, GLUV) \
    switch (rg) { \
        case 4: switch (lpr) { case 8:  go(mul_mat_vec_repacked_coal<Q5V, GLUV, 8,  4>); break; \
                               case 32: go(mul_mat_vec_repacked_coal<Q5V, GLUV, 32, 4>); break; \
                               default: go(mul_mat_vec_repacked_coal<Q5V, GLUV, 16, 4>); break; } break; \
        default: switch (lpr) { case 8:  go(mul_mat_vec_repacked_coal<Q5V, GLUV, 8,  1>); break; \
                               case 32: go(mul_mat_vec_repacked_coal<Q5V, GLUV, 32, 1>); break; \
                               default: go(mul_mat_vec_repacked_coal<Q5V, GLUV, 16, 1>); break; } break; }
    if (q5) { if (glu) { RP_COAL_L(true,  true)  } else { RP_COAL_L(true,  false) } }
    else    { if (glu) { RP_COAL_L(false, true)  } else { RP_COAL_L(false, false) } }
#undef RP_COAL_L
}
// ---------------------------------------------------------------------------
// Vendored expert-bounds variant of the ids helper (fork feature): the repack
// MoE kernels consume the per-expert prefix bounds the pre-upstream
// mm_ids_helper produced. Upstream replaced that output with tile_spec, so the
// old kernel is kept here (renamed, static) instead of changing the repack
// kernels. Source: fork-side mmid.cu at the merge base.
// ---------------------------------------------------------------------------
// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct rp_mm_ids_helper_store {
    uint32_t data;

    __device__ rp_mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(rp_mm_ids_helper_store) == 4, "unexpected size for rp_mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct rp_mm_ids_pow2 { static constexpr int value = 2*rp_mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct rp_mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct rp_mm_ids_pow2<0> { static constexpr int value = 1; };

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The upper and lower bounds for the ith expert in the compact src1 tensor are stored in expert_bounds[i:i+1].
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void rp_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert = blockIdx.x;

    extern __shared__ char data_rp_mm_ids_helper[];
    rp_mm_ids_helper_store * store = (rp_mm_ids_helper_store *) data_rp_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int it_compact = 0; // Running index for the compact slice of this expert.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        for (int it = 0; it < n_tokens; ++it) {
            int iex_used = -1; // The index at which the expert is used, if any.
            for (int iex = threadIdx.x; iex < n_expert_used; iex += warp_size) {
                const int expert_used = ids[it*si1 + iex];
                nex_prev += expert_used < expert;
                if (expert_used == expert) {
                    iex_used = iex;
                }
            }

            if (iex_used != -1) {
                store[it_compact] = rp_mm_ids_helper_store(it, iex_used);
            }

            if (warp_reduce_any<warp_size>(iex_used != -1)) {
                it_compact++;
            }
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = rp_mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        for (int it0 = 0; it0 < n_tokens; it0 += warp_size/neu_padded) {
            const int it = it0 + threadIdx.x / neu_padded;

            const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.
            const int expert_used = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                ids[it*si1 + iex] : INT_MAX;
            const int iex_used = expert_used == expert ? iex : -1;
            nex_prev += expert_used < expert;

            // Whether the threads at this token position have used the expert:
            const int it_compact_add_self = warp_reduce_any<neu_padded>(iex_used != -1);

            // Do a scan over threads at lower token positions in warp to get the correct index for writing data:
            int it_compact_add_lower = 0;
#pragma unroll
            for (int offset = neu_padded; offset < warp_size; offset += neu_padded) {
                const int tmp = __shfl_up_sync(0xFFFFFFFFull, it_compact_add_self, offset, warp_size);
                if (threadIdx.x >= static_cast<unsigned int>(offset)) {
                    it_compact_add_lower += tmp;
                }
            }

            if (iex_used != -1) {
                store[it_compact + it_compact_add_lower] = rp_mm_ids_helper_store(it, iex_used);
            }

            // The thread with the highest index in the warp always has the sum over the whole warp, use it to increment all threads:
            it_compact += __shfl_sync(0xFFFFFFFFull, it_compact_add_lower + it_compact_add_self, warp_size - 1, warp_size);
        }
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);
    ggml_cuda_syncwarp();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const rp_mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + itc;
        } else {
            ids_src1[nex_prev + itc] = it*sis1 + iex_used % nchannels_y;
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
static void rp_launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in rp_mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in rp_mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(rp_mm_ids_helper<n_expert_used_template>, smpbo);

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t nbytes_shared = n_tokens*sizeof(rp_mm_ids_helper_store);
    GGML_ASSERT(nbytes_shared <= smpbo);
    rp_mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse);
}

static void repack_launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    switch (n_expert_used) {
        case  2:
            rp_launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  4:
            rp_launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  6:
            rp_launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  8:
            rp_launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 10:
            rp_launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 16:
            rp_launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 32:
            rp_launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        default:
            rp_launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
    }
}

void ggml_cuda_mul_mat_id_repacked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(ids->nb[0]  == sizeof(int32_t));
    GGML_ASSERT(src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(src1->nb[2] == src1->nb[1] * src1->ne[1]);
    GGML_ASSERT(dst->nb[2]  == dst->nb[1]  * dst->ne[1]);
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 == ne00);
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t n_assign      = n_expert_used * n_tokens;

    cudaStream_t stream = ctx.stream();

    const uint8_t * w;
    if (src0->view_src != nullptr && ggml_cuda_repack_tensor_supported(src0->view_src)) {
        w = repack_view_get_cached(src0, src0->view_src, stream);
    } else {
        w = (const uint8_t *) src0->data;
    }
    float * dst_d = (float *) dst->data;
    const size_t expert_stride = repack_gcn_nbytes(src0->type, ne00, ne01);
    const uint32_t dst_s1 = dst->nb[1] / sizeof(float);

    // W4A4 milestone 4: MoE decode through the dp8a u4-activation kernels.
    // Same gate as the dense milestone-3 wiring (function-local static, fork
    // pattern). Q4_0 is NOT in the MoE fusion admission set
    // (ggml_cuda_repack_mmv_id_fusion_supported: base Q8_0/MXFP4 + kq
    // Q4_K/Q5_K/Q6_K/IQ4_NL), so a Q4_0 MoE model takes the UNFUSED paths
    // at every decode width -- the fused id1_fused / *_fused epilogues are
    // never reached for Q4_0 and stay untouched. Unset gate = stock q8_1.
    // BATCH-GATE MODE 3 (mirrors the dense gate in q8_repack/mul-mat.cu):
    // W4A4 only when the batch has multiple tokens (n_tokens > 1, i.e.
    // prefill/batch); single-token decode (n_tokens == 1) falls back to the
    // stock q8_1 repack path — W4A4 is ~+7% prefill but -5.4% decode on
    // MoE models because the SUMW recompute per block never amortizes at
    // one token.
    // WIDTH FLOOR (GGML_CUDA_W4A4_MIN_TOKENS, same knob as the dense gate):
    // the always-on modes (1/2/4) additionally require n_tokens >= min_tokens,
    // so narrow-batch calls (decode, MTP verify) fall back to stock q8_1 per
    // call while wide prefill keeps the u4 win. Unset/0 = floor OFF: the added
    // clause is constant-true and behavior is bit-identical to the shipped
    // gates. Mode 3 keeps its own n_tokens > 1 on top (a floor >= 2 subsumes
    // it; the two clauses are independent and harmless together).
    //
    // VALUE SEMANTICS MATCH THE DENSE GATE (q8_repack/mul-mat.cu): unset/0 = stock, 1/2 =
    // always-on, 3 = batch-gated, 4 = SUPERSET of 1 (per-32 Q4_0 u4 always-on,
    // same as mode 1, plus the Q4_1 u4 path which is DENSE-ONLY and never
    // engages here). This used to test `getenv(...) != nullptr`, so the
    // documented OFF value GGML_CUDA_W4A4_DOT8=0 enabled this path (mode 0 passed both the
    // "set at all" test and the `!= 3` test).
    // W4A4 WIDTH FLOOR: same env, same semantics as the dense gate
    // (q8_repack/mul-mat.cu). Unset/0 = floor OFF (constant-true clause).
    static const int64_t w4a4_min_tokens = [] {
        // RESOLVED via the profile helper (same instance as the dense gate):
        // explicit env > profile preset > 0.
        const w4a4_profile_knobs & prof = w4a4_profile();
        const int64_t n = (int64_t) prof.min_tokens;
        if (n > 0) {
            GGML_LOG_WARN("CUDA w4a4 (MoE): GGML_CUDA_W4A4_MIN_TOKENS=%lld floor ACTIVE [%s] (resolved min_tokens=%lld; u4act falls back to stock q8_1 below this batch width)\n",
                          (long long) n, prof.min_tokens_src, (long long) n);
        }
        return n;
    }();
    static const int w4a4_mode = [] {
        // RESOLVED via the profile helper (same instance as the dense gate):
        // explicit env > profile preset > 0.
        const w4a4_profile_knobs & prof = w4a4_profile();
        const int mode = (int) prof.dot8;
        if (mode != 0) {
            // Audit: print the resolved floor AND the resolved source so
            // 'gate ACTIVE' distinguishes explicit-env from PROFILE preset.
            GGML_LOG_WARN("CUDA w4a4 (MoE): GGML_CUDA_W4A4_DOT8=%d gate ACTIVE [%s] (mode 3 = batch-gated, n_tokens>1; mode 4 = superset of mode 1 for Q4_0, Q4_1 u4 is DENSE-ONLY and never engages MoE; GGML_CUDA_W4A4_MIN_TOKENS=%lld [%s])\n",
                          mode, prof.dot8_src, (long long) prof.min_tokens, prof.min_tokens_src);
        }
        return mode;
    }();
    // Lever 2 (GGML_CUDA_W4A4_SKIP): same prefix exclusion as the dense path.
    // Mode 4 joins the always-on set (superset of mode 1): the Q4_0 half of
    // gate 4 runs the same per-32 u4act here as at mode 1. The Q4_1 half never
    // engages: this predicate is Q4_0-only and the U4Q41 MoE variants are
    // asserted out (dense-only).
    const bool u4act = ((w4a4_mode == 1 || w4a4_mode == 2 || w4a4_mode == 3 || w4a4_mode == 4)
            && (w4a4_mode != 3 || n_tokens > 1))
        && src0->type == GGML_TYPE_Q4_0
        && !ggml_cuda_w4a4_skip(src0->name)
        // Width floor: below the floor this call runs the stock q8_1 repack
        // path (see w4a4_min_tokens above). min_tokens<=0 (default) => always
        // true => shipped gate behavior bit-identical.
        && (w4a4_min_tokens <= 0 || n_tokens >= w4a4_min_tokens);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_assign);
    ggml_cuda_pool_alloc<int32_t> ids_dst (ctx.pool(), n_assign);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);
    // The GEMM consumes ids_src1/ids_dst/expert_bounds, the mat-vec reads ids->data
    // directly. Both types now have a repack mat-vec, so the helper is multi-token
    // only again. (History: routing MXFP4 decode through the GEMM without widening
    // this condition handed repack_tile_off uninitialized pool memory as expert
    // bounds - if a type is ever GEMM-routed at one token, widen this with it.)
    if (n_tokens > 1) {
        const int si1  = ids->nb[1] / sizeof(int32_t);
        const int sis1 = src1->nb[2] / src1->nb[1];
        repack_launch_mm_ids_helper((const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, n_tokens, n_expert_used, src1->ne[1], si1, sis1, false, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1;
    const int64_t n_cols      = src1->ne[1] * src1->ne[2];

    const int64_t s11 = src1->nb[1] / sizeof(float);

    // Narrow batch: one mat-vec per assignment in a single launch, instead of a
    // 32-wide tile per active expert. Weight loads go through rp_traits, so
    // every repacked type takes this path.
    if (n_tokens > 1 && n_tokens <= MMQ_RP_Q8_MOE_MMV_MAX_TOKENS) {
        ggml_cuda_pool_alloc<block_q8_1>    src1_q8_1_own;
        ggml_cuda_pool_alloc<block_q8_1_u4> src1_u4_own(ctx.pool());
        block_q8_1 * src1_q8_1_d = nullptr;
        if (u4act) {
            // ALLOC MATH mirrors the dense milestone-3 wiring: block_q8_1_u4
            // is 20 B vs block_q8_1's 36 B but the BLOCK COUNT is identical
            // (ne10_padded/32 per token column = x_stride), so xs keeps its
            // "blocks per token column" meaning and the kernels'
            // `ids_src1[a] * xs` / `c*xs + sb` indexing is unchanged.
            // Bypasses the q8_1 activation cache (variant 0 is the q8_1
            // layout; u4 blocks must not share those entries).
            src1_u4_own.alloc(ctx.pool(), (size_t) (n_cols * x_stride));
            quantize_mmq_q8_1_u4_cuda((const float *) src1->data, src1_u4_own.get(),
                ne10, s11, s11 * n_cols, s11 * n_cols, ne10_padded, n_cols, 1, 1, stream);
            src1_q8_1_d = reinterpret_cast<block_q8_1 *>(src1_u4_own.get());
        } else {
            src1_q8_1_d = repack_quantize_src1_q8_1(ctx, src0, src1, ne10,
                ne10_padded, s11, s11 * n_cols, s11 * n_cols, n_cols, 1, 1,
                (size_t) (n_cols * x_stride), src1_q8_1_own, stream);
        }

        if (rp_moe_coal_on() && rp_moe_coal_type_ok(src0) &&
                (ctx.cgraph_flags & GGML_CGRAPH_FLAG_SPEC_VERIFY)) {
            rp_moe_coal_launch(stream, src0, w, nullptr, src1_q8_1_d, dst_d,
                ids_src1.get(), ids_dst.get(), expert_bounds.get(), ne00, ne01, ne02,
                expert_stride, x_stride, dst_s1, n_assign, n_tokens, nullptr, nullptr, GGML_GLU_OP_REGLU);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        // Four rows per block, two waves. Five geometries were measured at
        // the verify widths and all landed within five percent; this was best.
        const dim3 grid((ne01 + 3) / 4, (unsigned) n_assign, 1);
        switch (src0->type) {
            case GGML_TYPE_Q8_0:
                mul_mat_vec_repacked_id1<4, 2, 2><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_MXFP4:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_MXFP4><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_IQ4_NL:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_IQ4_NL><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q4_0:
                if (u4act) {
                    // SUMW plane gate (GGML_CUDA_W4A4_SUMW): runtime branch
                    // selects the template instantiation (fork pattern).
                    if (repack_sumw_plane_on()) {
                        mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q4_0, true, true><<<grid, 128, 0, stream>>>(
                            w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                            ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                            expert_stride, (uint32_t) x_stride, dst_s1);
                    } else {
                        mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q4_0, true><<<grid, 128, 0, stream>>>(
                            w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                            ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                            expert_stride, (uint32_t) x_stride, dst_s1);
                    }
                } else {
                    mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q4_0><<<grid, 128, 0, stream>>>(
                        w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                        ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                        expert_stride, (uint32_t) x_stride, dst_s1);
                }
                break;
            case GGML_TYPE_Q4_1:
                // Q4_1 (q41-u4-probe): stock repack decode on the MoE path. The
                // u4 (dp8a) variant is dense-only (HAS_IDS && U4Q41 asserted out);
                // DOT8=4 engages the MoE u4act predicate only for Q4_0 (superset
                // of mode 1) — never for Q4_1 weights.
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q4_1><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q5_1:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q5_1><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q5_K:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q5_K><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q4_K:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q4_K><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q6_K:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q6_K><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
        return;
    }

    if (n_tokens == 1) {
        ggml_cuda_pool_alloc<block_q8_1>    src1_q8_1_own;
        ggml_cuda_pool_alloc<block_q8_1_u4> src1_u4_own(ctx.pool());
        const block_q8_1 * xq = nullptr;
        if (u4act) {
            // Same token-major u4 layout as the narrow-batch arm above; the
            // kernel reads `xq + (a % nchannels_y) * xs_id` which indexes
            // the same per-column block runs.
            src1_u4_own.alloc(ctx.pool(), (size_t) (n_cols * x_stride));
            quantize_mmq_q8_1_u4_cuda((const float *) src1->data, src1_u4_own.get(),
                ne10, s11, s11 * n_cols, s11 * n_cols, ne10_padded, n_cols, 1, 1, stream);
            xq = reinterpret_cast<const block_q8_1 *>(src1_u4_own.get());
        } else {
            xq = repack_quantize_src1_q8_1(ctx, src0, src1, ne10,
                ne10_padded, s11, s11 * n_cols, s11 * n_cols, n_cols, 1, 1,
                (size_t) (n_cols * x_stride), src1_q8_1_own, stream);
        }
        const uint32_t nchannels_y = (uint32_t) src1->ne[1];
        const uint32_t xs_id       = (uint32_t) x_stride;
        switch (src0->type) {
            case GGML_TYPE_Q8_0: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                static const bool generic_mmv = getenv("GGML_RP_GENERIC_MMV") != nullptr;
                if (generic_mmv) {
                    mul_mat_vec_rp<GGML_TYPE_Q8_0, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                        (const int32_t *) ids->data, nchannels_y, expert_stride,
                        xs_id, dst_s1);
                    break;
                }
                mul_mat_vec_q8_0_repacked<64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nullptr, nullptr,
                    (uint32_t) ne02, nchannels_y, expert_stride, xs_id, dst_s1,
                    nullptr, nullptr, nullptr, GGML_GLU_OP_REGLU);
            } break;
            case GGML_TYPE_MXFP4: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_MXFP4, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_IQ4_NL: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_IQ4_NL, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q4_0: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                if (u4act) {
                    // SUMW plane gate: runtime branch selects the instantiation.
                    if (repack_sumw_plane_on()) {
                        mul_mat_vec_rp<GGML_TYPE_Q4_0, 64, 16, true, 16, false, true, false, true><<<grid, 1024, 0, stream>>>(
                            w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                            (const int32_t *) ids->data, nchannels_y, expert_stride,
                            xs_id, dst_s1);
                    } else {
                        mul_mat_vec_rp<GGML_TYPE_Q4_0, 64, 16, true, 16, false, true><<<grid, 1024, 0, stream>>>(
                            w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                            (const int32_t *) ids->data, nchannels_y, expert_stride,
                            xs_id, dst_s1);
                    }
                } else {
                    mul_mat_vec_rp<GGML_TYPE_Q4_0, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                        (const int32_t *) ids->data, nchannels_y, expert_stride,
                        xs_id, dst_s1);
                }
            } break;
            case GGML_TYPE_Q4_1: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q4_1, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q5_1: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q5_1, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q5_K: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q5_K, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q4_K: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q4_K, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q6_K: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q6_K, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            default: GGML_ABORT("unsupported repack type");
        }
        return;
    }

    const uint64_t n_groups   = (uint64_t) ne10_padded / (4 * QK8_1);

    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(),
        (size_t) n_cols * n_groups * sizeof(block_q8_1_mmq_h));
    {
        quantize_mmq_q8_1_cuda((const float *) src1->data, src1->type, nullptr, src1_q8_1.get(),
            src0->type, ne10, s11, s11 * n_cols, s11 * n_cols, ne10_padded,
            n_cols, 1, 1, stream);
    }
    const block_q8_1 * xq = (const block_q8_1 *) src1_q8_1.get();

    // The tile token width is baked into repack_tile_off<BN>, so each path gets its
    // own prefix-sum + tile-meta buffers.
    constexpr int BN_ID   = 64 * MMQ_RP_Q8_TN;      // 64-wide tile
    constexpr int BN_W32  = 32 * 1;                 // 32-wide tile, TN==1
    // The 64-wide tile spills 5 VGPR (occupancy 2 against the 32-wide's 3), so it
    // only pays once every expert can fill it twice. Columns come per expert, not
    // per ubatch, which is why the crossover moves with the expert count.
    const bool use_w32 = n_assign < 2 * BN_ID * ne02;

    switch (src0->type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4: {
            const bool is_mx = src0->type == GGML_TYPE_MXFP4;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_MXFP4><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound; the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_MXFP4><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_IQ4_NL: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_IQ4_NL><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_IQ4_NL><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;        case GGML_TYPE_Q4_0: {
            // Tier-3.7b: GGML_CUDA_REPACK_Q4_0_TILED — tiled gcn_u4_gemm with
            // 64-wide expert tiles (repack_tile_off<64>). Tile order changes FP
            // rounding vs the generic MMQ loop: the PINNED epilogue
            // (gcn-u4-gemm.cu) makes the tiled MoE path bit-identical to the
            // shipped generic regime (tier3-tiledfix seal 2026-10-31, 12/12).
            if (ggml_cuda_repack_q4_0_tiled_on()) {
                const int64_t max_tiles = n_assign / 64 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_t (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_t(ctx.pool(), max_tiles);
                repack_tile_off<64><<<1, 1, 0, stream>>>(expert_bounds.get(),
                    tile_off_t.get(), tile_meta_t.get(), ne02);
                ggml_cuda_gcn_u4_gemm_moe(w, (const block_q8_1_mmq_ds_h *) xq, dst_d,
                    (int) ne01, (int) ne00, (int) n_groups, dst_s1,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(),
                    tile_off_t.get(), tile_meta_t.get(), (uint32_t) ne02,
                    expert_stride, (int) max_tiles, (int) n_cols, stream);
                break;
            }
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q4_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q4_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_Q4_1: {
            // Q4_1 (q41-u4-probe): stock repack decode on the MoE tiled path
            // (the u4 variant is dense-only; see the narrow-batch arm above).
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q4_1><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q4_1><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_Q5_1: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q5_1><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q5_1><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_Q5_K: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q5_K><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q5_K><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_Q4_K: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q4_K><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q4_K><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_Q6_K: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q6_K><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 1, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q6_K><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        default: GGML_ABORT("unsupported repack type");
    }
}

// Fused MMV entry for repacked weights (MoE): single-token only, fuses the up
// and gate dot products (shared quantized input, shared expert lookup) plus
// optional biases and the GLU op.
// Dispatch: ggml_cuda_try_fuse `{op,op,GLU}` repack branch.
void ggml_cuda_mul_mat_id_vec_repacked_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(ids->nb[0]  == sizeof(int32_t));
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));
    GGML_ASSERT(dst->ne[3] == 1);
    // Narrow batches take the per-assignment mat-vec; wider ones never reach here.
    GGML_ASSERT(ggml_cuda_repack_mmv_fusion_width_ok(ids->ne[1], true, src0->type));
    GGML_ASSERT(fusion != nullptr && fusion->gate != nullptr);
    GGML_ASSERT(fusion->gate->type == src0->type &&
                (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 == ne00);
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t n_assign      = n_expert_used * n_tokens;

    cudaStream_t stream = ctx.stream();

    const uint8_t * w;
    if (src0->view_src != nullptr && ggml_cuda_repack_tensor_supported(src0->view_src)) {
        w = repack_view_get_cached(src0, src0->view_src, stream);
    } else {
        w = (const uint8_t *) src0->data;
    }

    const ggml_tensor * gate = fusion->gate;
    const uint8_t * w_gate;
    if (gate->view_src != nullptr && ggml_cuda_repack_tensor_supported(gate->view_src)) {
        w_gate = repack_view_get_cached(gate, gate->view_src, stream);
    } else {
        w_gate = (const uint8_t *) gate->data;
    }

    // ADD_ID bias is [ne01, n_expert]; the kernel indexes it as expert*ne01 + row.
    const float * x_bias    = fusion->x_bias    ? (const float *) fusion->x_bias->data    : nullptr;
    const float * gate_bias = fusion->gate_bias ? (const float *) fusion->gate_bias->data : nullptr;

    const size_t   expert_stride = repack_gcn_nbytes(src0->type, ne00, ne01);
    const uint32_t dst_s1        = dst->nb[1] / sizeof(float);
    const int64_t  ne10_padded   = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t  x_stride      = ne10_padded / QK8_1;
    const int64_t  n_cols        = src1->ne[1] * src1->ne[2];
    const int64_t  s11           = src1->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<block_q8_1> src1_q8_1_own;
    block_q8_1 * src1_q8_1_d = repack_quantize_src1_q8_1(ctx, src0, src1, ne10,
        ne10_padded, s11, s11 * n_cols, s11 * n_cols, n_cols, 1, 1,
        (size_t) (n_cols * x_stride), src1_q8_1_own, stream);

    // Eight rows per block, four waves, 32 lanes to a row. Seven geometries
    // were traced at decode and lane width dominates: a 1024-thread workgroup
    // is 16 waves, 4 per SIMD, which caps registers at 64 per lane, and fusion
    // doubles the live weight state. Against up and gate as separate kernels,
    // MoE mat-vec time per token:
    //   <64,16,16> 1024thr  +3.5%      <16,16,64> 1024thr  -6.2%
    //   < 8, 2,16>  128thr -10.1%      < 8, 4,32>  256thr -15.9%
    if (n_tokens > 1) {
        // Narrow batch: one fused mat-vec per assignment in a single launch,
        // routed exactly as the unfused narrow path routes it.
        ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_assign);
        ggml_cuda_pool_alloc<int32_t> ids_dst (ctx.pool(), n_assign);
        ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);
        const int si1  = ids->nb[1] / sizeof(int32_t);
        const int sis1 = src1->nb[2] / src1->nb[1];
        repack_launch_mm_ids_helper((const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, n_tokens, n_expert_used, src1->ne[1], si1, sis1, false, stream);
        CUDA_CHECK(cudaGetLastError());

        if (rp_moe_coal_on() && rp_moe_coal_type_ok(src0) &&
                (ctx.cgraph_flags & GGML_CGRAPH_FLAG_SPEC_VERIFY)) {
            rp_moe_coal_launch(stream, src0, w, w_gate, src1_q8_1_d, (float *) dst->data,
                ids_src1.get(), ids_dst.get(), expert_bounds.get(), ne00, ne01, ne02,
                expert_stride, x_stride, dst_s1, n_assign, n_tokens, x_bias, gate_bias, fusion->glu_op);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        const dim3 grid_nc((ne01 + 3) / 4, (unsigned) n_assign, 1);
        // One row per lane, four waves. Two rows per lane costs a spill and
        // drops occupancy from 6 to 4 once the gate matrix shares the loop.
        switch (src0->type) {
            case GGML_TYPE_Q8_0:
                mul_mat_vec_repacked_id1_fused<4, 4, 1><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_MXFP4:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_MXFP4><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_IQ4_NL:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_IQ4_NL><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_Q4_0:
                // Q4_0 is NOT in the MoE fusion admission set
                // (ggml_cuda_repack_mmv_id_fusion_supported), so this arm is unreachable.
                // Fail loud instead of dispatching: a fused Q4_0 step has no U4ACT variant
                // and would read a 20 B block_q8_1_u4 pool through the q8_1 epilogue.
                GGML_ABORT("Q4_0 is not admitted to the MoE fused repack path");
                break;
            case GGML_TYPE_Q5_K:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_Q5_K><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_Q4_K:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_Q4_K><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_Q6_K:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_Q6_K><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
        return;
    }

    const dim3 grid((ne01 + 7) / 8, (unsigned) n_assign, 1);
    if (src0->type == GGML_TYPE_MXFP4) {
        mul_mat_vec_rp<GGML_TYPE_MXFP4, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    if (src0->type == GGML_TYPE_IQ4_NL) {
        mul_mat_vec_rp<GGML_TYPE_IQ4_NL, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    if (src0->type == GGML_TYPE_Q5_K) {
        mul_mat_vec_rp<GGML_TYPE_Q5_K, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    if (src0->type == GGML_TYPE_Q4_K) {
        mul_mat_vec_rp<GGML_TYPE_Q4_K, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    if (src0->type == GGML_TYPE_Q6_K) {
        mul_mat_vec_rp<GGML_TYPE_Q6_K, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    mul_mat_vec_q8_0_repacked<8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
        w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
        (const int32_t *) ids->data, nullptr, nullptr,
        (uint32_t) ne02, (uint32_t) src1->ne[1], expert_stride,
        (uint32_t) x_stride, dst_s1,
        w_gate, x_bias, gate_bias, fusion->glu_op);
}

