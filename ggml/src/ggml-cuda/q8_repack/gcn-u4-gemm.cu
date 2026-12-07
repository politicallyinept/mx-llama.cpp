// Tier-3.7b: gfx906 tiled GEMM for repacked-u4 (Q4_0) weights — see
// gcn-u4-gemm.cuh for scope and the re-seal note.
//
// Structure follows gcn_q8_gemm / gcn_kq4_gemm (gcn-q8-gemm.cu): a 256-thread
// block computes 128 weight rows x 64 tokens, each thread an 8 x 4 register
// tile (rows rg + 16*i, cols cg + 16*j). Per 32-value block the thread keeps
// one integer dp4a sum and applies the block scales once in the affine Q4_0
// form acc += d_w * (d_x * idot - 8 * sum_x). The per-block fp association is
// PINNED via intrinsics to the generic MMQ loop's ISA-verified contraction
// (dhi = 8*d; t0 = d*dx; t1 = dhi*sx; acc += fma(t0, idot_f, -t1) — clang
// contracts the generic source form to exactly v_mul/v_mul/v_mul/v_fma/v_add
// on gfx906), so tiled output is BIT-IDENTICAL to the generic loop per tile.
// Rows of a thread are interleaved (row group + 16*i) and LDS rows are padded
// to 9 dwords so the 16 row groups of a wave hit 16 different banks. The next
// K step (4 blocks) is fetched into registers while the current one computes
// from LDS. Wave-quantization-aware: launch_bounds(256, 2) puts exactly 2
// blocks per gfx906 CU (64-lane waves), LDS 31744 B/block <= 32 KiB.
//
// Weight side: repacked Q4_0 = de-aliased nibble rows (16 B per 32-value
// block, canonical Q4_0 order: byte j = value j (low nibble) | value j+16
// (high nibble), excess-8 codes) + an f16 scale
// plane (rp_traits<Q4_0> layout). Nibbles are expanded to int8 at LDS store
// (the generic GEMM's expanded-staging lesson: expand-at-consume measured -40%).
// Activation side: the existing block_q8_1_mmq DS4 pool (quantize_mmq_q8_1 with
// DS4 for Q4_0): per (token, 4-block group) { half2 ds4[4] = {d, sum_x}; qs }.
// One K step (4 blocks) is exactly one mmq group: contiguous 144 B per token.
#include "gcn-u4-gemm.cuh"

#include "repack-common.cuh"
#include "repack-kernels.cuh"   // repack_tile_meta
#include "ggml-cuda.h"         // GGML_LOG_WARN for the gate-engagement marker

#include <cstdlib>
#include <cstring>          // strcmp for the auto|on|off env parse

// Resolve GGML_CUDA_REPACK_Q4_0_TILED into a three-state mode
// (taskABC/tiled-model-gate, 2026-12-07):
//   on  (1)  : legacy blanket tiled — dense AND MoE-id fire gcn_u4_gemm.
//   off (-1) : legacy TILED=0 — generic MMQ loop everywhere.
//   auto (0) : default/unset — DENSE keeps tiled (templated-false unchanged);
//              the MoE-id path (templated-true) does NOT engage tiled and
//              degrades to the generic MMQ loop.
// Shape rationale: the MoE-id expert GEMM is a grouped shape (ne02 experts,
// sparse per-expert tokens). Measured on Qwen3.6-35B-A3B / Qwen4-35B-A3B
// (256 experts, 8 used, ub1024 -> ~32 tokens/expert, half the 64-token tile
// width) gcn_u4_gemm<true> runs 6-8x slower per call than the generic MMQ
// loop (pp2048 prefill 1092 vs 2143.6 t/s; taskABC/q36-prefill-regression +
// taskABC/tiled-model-gate matrix). No MoE shape has a measured win, so auto
// never engages it there — it degrades to the generic MMQ loop, the proven
// fast path (+13.1% over master). The dense path (full-batch tokens fill the
// 64-token tile) is a different shape class and is out of this gate's scope.
// Numeric 0/non-zero are preserved for back-compat (0=off, non-zero=on).
int ggml_cuda_repack_q4_0_tiled_mode() {
    static const int s_mode = [] {
        const char * e = getenv("GGML_CUDA_REPACK_Q4_0_TILED");
        int mode = 0; // auto (default)
        if (e != nullptr) {
            if      (strcmp(e, "on")   == 0) mode =  1;
            else if (strcmp(e, "off")  == 0) mode = -1;
            else if (strcmp(e, "auto") == 0) mode =  0;
            else { int v = atoi(e); mode = (v != 0) ? 1 : -1; }
        }
        if (mode == 1) {
            // tier3-adopt: default ON. The zero-divergence seal (tier3-tiledfix
            // rerun 2026-10-31: q40 seal 12/12 bit-identical to promoted
            // baselines, ladder mean 0.003992 <= 0.0044) holds with the
            // ksplit-yield gate + PINNED epilogue.
            GGML_LOG_WARN("CUDA repack: GGML_CUDA_REPACK_Q4_0_TILED=on gate ACTIVE: dense AND MoE-id repacked Q4_0 GEMMs run the gfx906 tiled gcn_u4_gemm (128x64 tiles, LDS-staged). PINNED epilogue + ksplit yield make output bit-identical to the generic MMQ regime (tier3-adopt).\n");
        } else if (mode == 0) {
            GGML_LOG_WARN("CUDA repack: GGML_CUDA_REPACK_Q4_0_TILED=auto (default): dense Q4_0 GEMMs run the tiled gcn_u4_gemm; MoE-id expert GEMMs use the generic MMQ loop (shape-gated: sparse-expert tiled MoE measured 6-8x slower/call, taskABC/tiled-model-gate).\n");
        }
        return mode;
    }();
    return s_mode;
}

bool ggml_cuda_repack_q4_0_tiled_on() {
    // DENSE-path helper: tiled unless explicitly off. auto and on both => true
    // (dense keeps the sealed, adopted tiled path; the gate only restricts MoE).
    return ggml_cuda_repack_q4_0_tiled_mode() != -1;
}

static constexpr int GU4_BM  = 128; // weight rows per block
static constexpr int GU4_BN  = 64;  // tokens per block
static constexpr int GU4_NT  = 256;
static constexpr int GU4_KB  = 4;   // 32-value blocks per K step (= one mmq group)
static constexpr int GU4_PAD = 9;   // dwords per LDS row (8 + 1)

// MOE: MUL_MAT_ID grouped by expert, tiles from repack_tile_off<GU4_BN>.
// blockIdx.x = row tile, blockIdx.y = tile index (loose grid, tile_off guard).
// Dense: blockIdx.x = token tile (fastest, so blocks sharing a weight tile run
// together and all but the first read it from L2), blockIdx.y = row tile.
template <bool MOE>
__launch_bounds__(GU4_NT, 2)
static __global__ void gcn_u4_gemm(const uint8_t * __restrict__ wbase,
        const block_q8_1_mmq_ds_h * __restrict__ xmmq, float * __restrict__ dst,
        const int M, const int N, const int K, const int n_groups, const uint32_t dst_s1,
        const size_t expert_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const repack_tile_meta * __restrict__ tile_meta, const uint32_t n_expert) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    int a_base = 0, ncols = 0;
    if constexpr (MOE) {
        if ((int) blockIdx.y >= tile_off[n_expert]) {
            return;
        }
        const repack_tile_meta meta = tile_meta[blockIdx.y];
        wbase += (size_t) meta.expert * expert_stride;
        a_base = (int) meta.a_base;
        ncols  = expert_bounds[meta.expert + 1] - a_base;
    }
    const int row0 = MOE ? (int) blockIdx.x * GU4_BM : (int) blockIdx.y * GU4_BM;
    const int col0 = MOE ? 0 : (int) blockIdx.x * GU4_BN;

    const int n_sub  = K >> 5;                    // 32-value blocks along K
    const int nstep  = (n_sub + GU4_KB - 1) / GU4_KB;

    __shared__ __align__(16) int    aq[GU4_KB][GU4_BM][GU4_PAD]; // expanded int8 weights
    __shared__             float    ad[GU4_KB][GU4_BM];          // weight f16 scale d
    __shared__ __align__(16) int    bq[GU4_KB][GU4_BN][GU4_PAD]; // activation qs
    __shared__             float2   bd[GU4_KB][GU4_BN];          // activation (d, sum_x)

    const int tid = threadIdx.x;

    // ---- loader roles -------------------------------------------------------
    // A: row tid/2, blocks 2*(tid%2) and +1 of the step: two contiguous 16 B
    //    nibble blocks (one uint4 pair) + the two f16 scales (two u16 loads;
    //    a u32 pair load would need an even n_sub).
    const int  la_row = tid >> 1;
    const int  la_h   = tid & 1;
    const typename rp_traits<GGML_TYPE_Q4_0>::geom wg(K, M);
    const uint4 * const qsp = reinterpret_cast<const uint4 *>(wbase);
    const int   wrow  = min(row0 + la_row, M - 1);
    const uint4 * const wa  = qsp + (size_t) wrow * wg.rs_u4 + 2 * la_h;
    const uint16_t * const wd = reinterpret_cast<const uint16_t *>(wbase + wg.dplane_off)
                              + (size_t) wrow * wg.n_sub + 2 * la_h;
    // B: column tid/4, block tid%4 of the step: one 32 B qs slice (2 uint4,
    //    16 B aligned inside the group) + the 4 B ds4 slot.
    const int  lb_col = tid >> 2;
    const int  lb_kb  = tid & 3;
    int   xrow;
    bool  xvalid;
    if constexpr (MOE) {
        const int a = a_base + lb_col;
        xvalid = a < a_base + ncols;
        xrow   = ids_src1[xvalid ? a : (a_base + ncols - 1)];
    } else {
        xvalid = col0 + lb_col < N;
        xrow   = min(col0 + lb_col, N - 1);
    }
    // The mmq q8_1 pool is GROUP-major: block (group g, token t) = xmmq[g*pool_s + t]
    // (quantize_mmq_q8_1 writes dst[i*ne1 + col]; the generic GEMM strides x_group by
    // n_tok). pool_s = token count of this slice: dense ne11, MoE n_cols (both in N).
    const int pool_s = N;

    // ---- compute roles ------------------------------------------------------
    const int rg = tid % 16;   // rows rg + 16*i
    const int cg = tid / 16;   // cols cg + 16*j

    float acc[8][4] = {};

    int ra[9];   // 8 qs dwords + packed scales (s0 | s1<<16)
    int rb[9];   // ds4 slot + 8 qs dwords
    auto fetch = [&](const int step) {
        const int sb0 = step * GU4_KB + 2 * la_h;
        const uint16_t * const wds = wd + step * GU4_KB;   // scales MUST track the step
        if (sb0 + 1 < n_sub) {
            const uint4 p0 = rp_ldcs_u4(wa + (size_t) step * GU4_KB);
            const uint4 p1 = rp_ldcs_u4(wa + (size_t) step * GU4_KB + 1);
            ra[0] = p0.x; ra[1] = p0.y; ra[2] = p0.z; ra[3] = p0.w;
            ra[4] = p1.x; ra[5] = p1.y; ra[6] = p1.z; ra[7] = p1.w;
            ra[8] = (int) (((uint32_t) wds[1] << 16) | (uint32_t) wds[0]);
        } else if (sb0 < n_sub) {
            const uint4 p0 = rp_ldcs_u4(wa + (size_t) step * GU4_KB);
            ra[0] = p0.x; ra[1] = p0.y; ra[2] = p0.z; ra[3] = p0.w;
            ra[4] = 0; ra[5] = 0; ra[6] = 0; ra[7] = 0;
            ra[8] = (int) (uint32_t) wds[0];
        } else {
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                ra[i] = 0;
            }
        }
        const block_q8_1_mmq_ds_h * const gb = xmmq + (size_t) step * pool_s + xrow;
        if (xvalid && step * GU4_KB + lb_kb < n_sub) {
            rb[0] = (int) *reinterpret_cast<const uint32_t *>(&gb->ds4[lb_kb]);
            const uint4 * pb = reinterpret_cast<const uint4 *>(gb->qs + lb_kb * QK8_1);
            const uint4 q0 = rp_ldcs_u4(pb);
            const uint4 q1 = rp_ldcs_u4(pb + 1);
            rb[1] = q0.x; rb[2] = q0.y; rb[3] = q0.z; rb[4] = q0.w;
            rb[5] = q1.x; rb[6] = q1.y; rb[7] = q1.z; rb[8] = q1.w;
        } else {
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                rb[i] = 0;
            }
        }
    };
    auto store = [&]() {
        // nibble expand: canonical Q4_0 order — byte j holds value j (low
        // nibble) | value j+16 (high nibble). Weight dword slot kk therefore
        // already carries NATURAL consecutive values 4kk..4kk+3: slots 0..3 =
        // low nibbles of bytes 4kk..4kk+3 = values 4kk..4kk+3; slots 4..7 =
        // high nibbles of bytes 4(kk-4)..4(kk-4)+3 = values 16+4(kk-4).. =
        // 4kk..4kk+3. No scramble to match: the activation dwords go in
        // unpermuted (quantize_mmq_q8_1 stores qs[i] = value i, see the
        // yqs4[iqs/4] = q write in quantize.cu).
        const int kb0 = 2 * la_h;
        aq[kb0    ][la_row][0] = ra[0] & 0x0F0F0F0F;
        aq[kb0    ][la_row][1] = ra[1] & 0x0F0F0F0F;
        aq[kb0    ][la_row][2] = ra[2] & 0x0F0F0F0F;
        aq[kb0    ][la_row][3] = ra[3] & 0x0F0F0F0F;
        aq[kb0    ][la_row][4] = (ra[0] >> 4) & 0x0F0F0F0F;
        aq[kb0    ][la_row][5] = (ra[1] >> 4) & 0x0F0F0F0F;
        aq[kb0    ][la_row][6] = (ra[2] >> 4) & 0x0F0F0F0F;
        aq[kb0    ][la_row][7] = (ra[3] >> 4) & 0x0F0F0F0F;
        aq[kb0 + 1][la_row][0] = ra[4] & 0x0F0F0F0F;
        aq[kb0 + 1][la_row][1] = ra[5] & 0x0F0F0F0F;
        aq[kb0 + 1][la_row][2] = ra[6] & 0x0F0F0F0F;
        aq[kb0 + 1][la_row][3] = ra[7] & 0x0F0F0F0F;
        aq[kb0 + 1][la_row][4] = (ra[4] >> 4) & 0x0F0F0F0F;
        aq[kb0 + 1][la_row][5] = (ra[5] >> 4) & 0x0F0F0F0F;
        aq[kb0 + 1][la_row][6] = (ra[6] >> 4) & 0x0F0F0F0F;
        aq[kb0 + 1][la_row][7] = (ra[7] >> 4) & 0x0F0F0F0F;
        ad[kb0    ][la_row] = __half2float(__ushort_as_half((unsigned short) (ra[8] & 0xFFFF)));
        ad[kb0 + 1][la_row] = __half2float(__ushort_as_half((unsigned short) ((uint32_t) ra[8] >> 16)));
        // Activation dwords in NATURAL order (rb[1..8] = pool bytes 0..31 =
        // x0..x31), pairing x(4kk+i) with weight slot kk byte i.
        // PAIRING BUG FIX (tier3-tiledfix 2026-10-30): this used to byte_perm
        // an even/odd split (0x6420/0x7531) assuming the weight dwords were
        // scrambled as {val 2i, val 2i+1} pairs. Canonical Q4_0 is
        // {val j low, val j+16 high} (repack-common.cuh: "the PAIRING is the
        // canonical Q4_0 order ... in every writer"), so the weight side is
        // natural and the permute scrambled ONLY the activations: every dp4a
        // paired w(k) with x(perm(k)). Invisible to the standalone unit tests
        // (their CPU refs mirrored the same wrong assumption — self-consistent
        // bit-exactness); the in-model dual-run vs the generic repack GEMM
        // (TILEDCHK) exposed it: nbad ~= n, maxabs up to 36 nats.
        bq[lb_kb][lb_col][0] = rb[1];
        bq[lb_kb][lb_col][1] = rb[2];
        bq[lb_kb][lb_col][2] = rb[3];
        bq[lb_kb][lb_col][3] = rb[4];
        bq[lb_kb][lb_col][4] = rb[5];
        bq[lb_kb][lb_col][5] = rb[6];
        bq[lb_kb][lb_col][6] = rb[7];
        bq[lb_kb][lb_col][7] = rb[8];
        bd[lb_kb][lb_col] = __half22float2(*reinterpret_cast<const half2 *>(&rb[0]));
    };

    fetch(0);
    for (int step = 0; step < nstep; ++step) {
        store();
        __syncthreads();
        if (step + 1 < nstep) {
            fetch(step + 1);
        }
#pragma unroll
        for (int kb = 0; kb < GU4_KB; ++kb) {
            // rows in two halves of 4: 16 live integer sums instead of 32
            // (fewer VGPRs, more waves), B read twice (gcn_q8_gemm GQ_HALVES).
            float db[4], sxv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = bd[kb][cg + 16*j];
                db[j]  = f.x;
                sxv[j] = f.y;   // sum_x (DS4 slot, fp16-rounded as shipped)
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int s[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        s[i][j] = 0;
                    }
                }
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int a[4], b[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        a[i] = aq[kb][rg + 16*(4*h + i)][kk];
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        b[j] = bq[kb][cg + 16*j][kk];
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            s[i][j] = ggml_cuda_dp4a(a[i], b[j], s[i][j]);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float da  = ad[kb][rg + 16*(4*h + i)];
                    const float da8 = 8.0f * da;   // scale2 dhi = 8*d (exact: power of 2)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        // Bit-match the generic MMQ epilogue (ISA-verified on gfx906):
                        //   t0 = d*dx; t1 = (8*d)*sx; acc += fma(t0, idot_f, -t1)
                        // Intrinsics pin the contraction so later passes cannot
                        // re-fuse it back into the tiled fmaf(da, fmaf(...)) shape.
                        const float t0 = __fmul_rn(da, db[j]);
                        const float t1 = __fmul_rn(da8, sxv[j]);
                        acc[4*h + i][j] = __fadd_rn(acc[4*h + i][j],
                                                    __fmaf_rn(t0, (float) s[i][j], -t1));
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float * colout;
        if constexpr (MOE) {
            const int a = a_base + cg + 16*j;
            if (a >= a_base + ncols) {
                continue;
            }
            colout = dst + (size_t) ids_dst[a] * dst_s1;
        } else {
            const int col = col0 + cg + 16*j;
            if (col >= N) {
                continue;
            }
            colout = dst + (size_t) col * dst_s1;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = row0 + rg + 16*i;
            if (row < M) {
                colout[row] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xmmq, dst, M, N, K, n_groups, dst_s1, expert_stride,
        ids_src1, ids_dst, expert_bounds, tile_off, tile_meta, n_expert);
    NO_DEVICE_CODE;
#endif // gfx906 device body
}

void ggml_cuda_gcn_u4_gemm_dense(const uint8_t * wbase, const block_q8_1_mmq_ds_h * xmmq,
        float * dst, int M, int N, int K, int n_groups, uint32_t dst_s1,
        cudaStream_t stream) {
    const dim3 grid((N + GU4_BN - 1) / GU4_BN, (M + GU4_BM - 1) / GU4_BM, 1);
    gcn_u4_gemm<false><<<grid, GU4_NT, 0, stream>>>(wbase, xmmq, dst, M, N, K, n_groups,
            dst_s1, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
}

void ggml_cuda_gcn_u4_gemm_moe(const uint8_t * wbase, const block_q8_1_mmq_ds_h * xmmq,
        float * dst, int M, int K, int n_groups, uint32_t dst_s1,
        const int32_t * ids_src1, const int32_t * ids_dst, const int32_t * expert_bounds,
        const int32_t * tile_off, const repack_tile_meta * tile_meta, uint32_t n_expert,
        size_t expert_stride, int max_tiles, int n_cols, cudaStream_t stream) {
    const dim3 grid((M + GU4_BM - 1) / GU4_BM, max_tiles, 1);
    gcn_u4_gemm<true><<<grid, GU4_NT, 0, stream>>>(wbase, xmmq, dst, M, n_cols, K, n_groups,
            dst_s1, expert_stride, ids_src1, ids_dst, expert_bounds, tile_off, tile_meta,
            n_expert);
}
