#include "mmvq-q8w.cuh"
#include "unary.cuh"

// E1: Q8_0 mat-vec for GCN at 1..5 columns (GGML_CUDA_MMVQ_Q8W=1). Measured (run/ub/winv/mvbench, one MI50) it only
// beats mul_mat_vec_q on vocabulary-sized row counts (LM head 124160 x 2048: 352 vs 384 us at 1 column, 435 vs 509 at
// 3); on the other Qwen4 shapes it is 10-35% slower, so it takes >= 32768 rows by default (GGML_CUDA_MMVQ_Q8W_MINROWS). The verify batches of MTP run the dense mat-vecs at
// 3 columns, where mul_mat_vec_q cost ~1.8x its 1-column time (every weight block re-loads the activations of each
// column through the vector memory path). Here:
// - LPR lanes share a row, a lane takes pairs of Q8_0 blocks (68 bytes, 4-byte aligned when K % 64 == 0),
// - the lane's first NP pairs are loaded before the activations are staged in LDS (their latency covers the staging),
// - the activations of all columns come from LDS.
// Width invariance: lane mapping, the per-lane order (pairs in order, gate before up) and the shuffle reduction do not
// depend on the column count, so column c of a width-W call is bit-identical to a width-1 call; the shape decision
// (lanes per row, pairs per load step) reads nrows and K only. Width 1 must therefore take this kernel for every shape
// it takes at widths 2..5, which the caller guarantees by gating on the shape alone.

static __device__ __forceinline__ void q8w_load(const int * __restrict__ r, const int p, int * v) {
#pragma unroll
    for (int i = 0; i < 17; ++i) {
        v[i] = r[17*p + i];
    }
}

// pair p of the row (blocks 2p, 2p+1) against the q8_1 column ys
static __device__ __forceinline__ float q8w_dot(const int * v, const block_q8_1 * __restrict__ ys, const int p) {
    const block_q8_1 * y0 = ys + 2*p;
    const block_q8_1 * y1 = y0 + 1;
    const int * q0 = (const int *) y0->qs;
    const int * q1 = (const int *) y1->qs;
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s0 = ggml_cuda_dp4a((int) __builtin_amdgcn_alignbyte(v[i + 1], v[i], 2), q0[i], s0);
        s1 = ggml_cuda_dp4a(v[9 + i], q1[i], s1);
    }
    const float d0 = __half2float(__ushort_as_half((unsigned short) (v[0] & 0xFFFF)));
    const float d1 = __half2float(__ushort_as_half((unsigned short) ((unsigned) v[8] >> 16)));
    return d0*__low2float(y0->ds)*s0 + d1*__low2float(y1->ds)*s1;
}

template <int NC, int LPR, int NP, bool G>
__launch_bounds__(256)
static __global__ void mmvq_q8w(const char * __restrict__ x, const char * __restrict__ xg, const block_q8_1 * __restrict__ y,
                                float * __restrict__ dst, const int K, const int nrows, const int64_t sx, const int sy,
                                const int sd, const ggml_glu_op glu_op, const float out_scale) {
    extern __shared__ int q8w_lds[];
    const int tid  = threadIdx.x;
    const int sub  = tid % LPR;
    const int row  = blockIdx.x*(256/LPR) + tid/LPR;
    const int wrow = min(row, nrows - 1);
    const int * xr  = (const int *) (x + (int64_t) wrow*sx);
    const int * xgr = G ? (const int *) (xg + (int64_t) wrow*sx) : nullptr;
    const int npair = K/64;
    constexpr int STEP = LPR*NP; // pairs of the row per load step

    int v[NP][17], vg[NP][17];
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        if (sub + j*LPR < npair) {
            q8w_load(xr, sub + j*LPR, v[j]);
            if constexpr (G) {
                q8w_load(xgr, sub + j*LPR, vg[j]);
            }
        }
    }
    // stage NC columns of K/32 q8_1 blocks (9 dwords each), column c at c*(K/32) blocks
    const int nb = K/32;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int * src = (const int *) (y + (int64_t) c*sy);
        for (int i = tid; i < nb*9; i += 256) {
            q8w_lds[c*nb*9 + i] = src[i];
        }
    }
    __syncthreads();
    const block_q8_1 * ys = (const block_q8_1 *) q8w_lds;

    float acc[NC], accg[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c]  = 0.0f;
        accg[c] = 0.0f;
    }
    for (int p0 = 0; p0 < npair; p0 += STEP) {
        if (p0 > 0) {
#pragma unroll
            for (int j = 0; j < NP; ++j) {
                if (p0 + sub + j*LPR < npair) {
                    q8w_load(xr, p0 + sub + j*LPR, v[j]);
                    if constexpr (G) {
                        q8w_load(xgr, p0 + sub + j*LPR, vg[j]);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            const int p = p0 + sub + j*LPR;
            if (p < npair) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    acc[c] += q8w_dot(v[j], ys + c*nb, p);
                    if constexpr (G) {
                        accg[c] += q8w_dot(vg[j], ys + c*nb, p);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int off = LPR/2; off > 0; off >>= 1) {
            acc[c] += __shfl_xor(acc[c], off, LPR);
            if constexpr (G) {
                accg[c] += __shfl_xor(accg[c], off, LPR);
            }
        }
    }
    if (sub == 0 && row < nrows) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float r = acc[c];
            if constexpr (G) {
                // the fused form of mul_mat_vec_q: up * act(gate)
                r *= glu_op == GGML_GLU_OP_GEGLU ? ggml_cuda_op_gelu_single(accg[c]) : ggml_cuda_op_silu_single(accg[c]);
            }
            if (out_scale != 1.0f) {
                r *= out_scale; // as mul_mat_vec_q's fused scale (and the SCALE op of an unfused width)
            }
            dst[(int64_t) c*sd + row] = r;
        }
    }
}

// lanes per row from the shape: the fewest (8..64, at most the pairs of a row) that still give 2 blocks per CU
static int q8w_lpr(const int nrows, const int npair, const int nsm) {
    int l = 8;
    while (l < 64 && 2*l <= npair && (int64_t) (nrows + 256/l - 1)/(256/l) < 2*nsm) {
        l *= 2;
    }
    return l;
}

bool ggml_cuda_mmvq_q8w(const void * vx, const void * vy, float * dst, const void * vgate, ggml_glu_op glu_op, float out_scale,
                        int ncols_x, int nrows_x, int ncols_dst, int stride_row_x, int stride_col_y, int stride_col_dst,
                        cudaStream_t stream) {
    static const bool on       = [] { const char * e = getenv("GGML_CUDA_MMVQ_Q8W"); return e != nullptr && atoi(e) != 0; }();
    static const int  min_rows = [] { const char * e = getenv("GGML_CUDA_MMVQ_Q8W_MINROWS"); return e ? atoi(e) : 32768; }();
    static const int  min_k    = [] { const char * e = getenv("GGML_CUDA_MMVQ_Q8W_MINK"); return e ? atoi(e) : 0; }();
    const int device = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[device].cc;
    const int nsm = ggml_cuda_info().devices[device].nsm;
    // shape-only admission (never ncols_dst, except the supported range itself)
    const bool shape_ok = on && GGML_CUDA_CC_IS_GCN(cc) && ncols_x % 64 == 0 && nrows_x >= min_rows &&
        ncols_x >= min_k && (size_t) 5*(ncols_x/32)*sizeof(block_q8_1) <= 60*1024 && (stride_row_x*sizeof(block_q8_0)) % 4 == 0;
    if (!shape_ok || ncols_dst < 1 || ncols_dst > 5 || (vgate && glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU)) {
        return false;
    }
    const int npair = ncols_x/64;
    const int lpr   = q8w_lpr(nrows_x, npair, nsm);
    const int np    = std::min(4, std::max(1, npair/lpr));
    const size_t shm = (size_t) ncols_dst*(ncols_x/32)*sizeof(block_q8_1);
    const char * x  = (const char *) vx;
    const char * xg = (const char *) vgate;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int64_t sx = (int64_t) stride_row_x*sizeof(block_q8_0);
    const dim3 grid((nrows_x + 256/lpr - 1)/(256/lpr));
#define Q8W(NC, L, NP, G) mmvq_q8w<NC, L, NP, G><<<grid, 256, shm, stream>>>(x, xg, y, dst, ncols_x, nrows_x, sx, stride_col_y, stride_col_dst, glu_op, out_scale)
#define Q8W_NP(NC, L, G) switch (np) { case 1: Q8W(NC, L, 1, G); break; case 2: Q8W(NC, L, 2, G); break; default: Q8W(NC, L, 4, G); break; }
#define Q8W_L(NC, G) switch (lpr) { case 8: Q8W_NP(NC, 8, G) break; case 16: Q8W_NP(NC, 16, G) break; case 32: Q8W_NP(NC, 32, G) break; \
        default: Q8W_NP(NC, 64, G) break; }
#define Q8W_C(G) switch (ncols_dst) { case 1: Q8W_L(1, G) break; case 2: Q8W_L(2, G) break; case 3: Q8W_L(3, G) break; \
        case 4: Q8W_L(4, G) break; default: Q8W_L(5, G) break; }
    if (vgate) { Q8W_C(true) } else { Q8W_C(false) }
#undef Q8W_C
#undef Q8W_L
#undef Q8W_NP
#undef Q8W
    CUDA_CHECK(cudaGetLastError());
    return true;
}
