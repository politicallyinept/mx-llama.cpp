#include "moe-dec8.cuh"
#include "unary.cuh"
#include "quantize.cuh"

// One-token MoE down projection on gfx906 (GGML_CUDA_MOE_DEC8=1): the down projection of every used expert, weighted by
// the router and summed over the experts, in one launch. Every block quantizes the SWIGLU output (n_used x M values) to
// q8_1 in shared memory itself, so it replaces the quantize, the down MUL_MAT_ID and the weighted reduction.
// A gate/up kernel along the same lines was slower than mul_mat_vec_q's fused gate/up (47 against 16 us on Qwen4).

#define MOE_DEC8_MAX_YQ 8192 // n_used x M, the quantized SWIGLU output held in shared memory

// block b of a Q8_0 row that starts 4-byte aligned, with 4-byte aligned loads: the quants as 8 dwords and the scale
struct moe_dec8_q8_raw {
    uint32_t a[4], b[4], c;
};

static __device__ __forceinline__ moe_dec8_q8_raw moe_dec8_load(const char * row, const int b) {
    const uint32_t * p = (const uint32_t *) (row + sizeof(block_q8_0)*b - 2*(b & 1));
    moe_dec8_q8_raw r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r.a[i] = p[i];
        r.b[i] = p[4 + i];
    }
    r.c = p[8];
    return r;
}

static __device__ __forceinline__ float moe_dec8_unpack(const moe_dec8_q8_raw & r, const int b, int * q) {
    const uint32_t y[9] = {r.a[0], r.a[1], r.a[2], r.a[3], r.b[0], r.b[1], r.b[2], r.b[3], r.c};
    const bool odd = b & 1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = odd ? (int) y[i + 1] : (int) __builtin_amdgcn_alignbyte(y[i + 1], y[i], 2);
    }
    return __half2float(__ushort_as_half((unsigned short) (odd ? y[0] >> 16 : y[0] & 0xFFFF)));
}

// L lanes per row (a power of two, one Q8_0 block each per step), 64/L rows per wave, 2 waves per block
template <int L, int NU, bool PRE>
__launch_bounds__(128)
static __global__ void moe_dec8_down(
        const block_q8_1 * __restrict__ yg, const float * __restrict__ glu, const int64_t sglu, const int32_t * __restrict__ ids, const float * __restrict__ w,
        const char * __restrict__ wd, float * __restrict__ dst, const int M, const int N, const int64_t sd1, const int64_t sd2) {
    __shared__ int   yq[MOE_DEC8_MAX_YQ/4];
    __shared__ float yd[MOE_DEC8_MAX_YQ/32];
    constexpr int RPW = 64/L;
    const int tid = threadIdx.x;
    const int nb  = M / QK8_0;
    const int lane = tid % 64;
    const int row  = blockIdx.x*(2*RPW) + (tid/64)*RPW + lane/L;
    const int l    = lane % L;
    const char * base = wd + (int64_t) min(row, N - 1)*sd1;
    // E1: the first step's weight loads go out before the activation staging and its barrier
    moe_dec8_q8_raw r0[NU];
    if (l < nb) {
#pragma unroll
        for (int e = 0; e < NU; ++e) {
            r0[e] = moe_dec8_load(base + ids[e]*sd2, l);
        }
    }
    // the SWIGLU output as q8_1, the same rounding as quantize_q8_1 (32 consecutive values of one expert per block)
    // PRE: quantized by a separate launch, every block copies the q8_1 blocks
    if constexpr (PRE) {
        for (int i = tid; i < NU*nb; i += 128) {
            const block_q8_1 b = yg[i];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                yq[8*i + k] = ((const int *) b.qs)[k];
            }
            yd[i] = __low2float(b.ds);
        }
    } else
    for (int i = tid; i < NU*M; i += 128) {
        const float xi   = glu[(i / M)*sglu + i % M];
        const float amax = warp_reduce_max<32>(fabsf(xi));
        const float d    = amax / 127.0f;
        ((int8_t *) yq)[i] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        if (i % 32 == 0) {
            yd[i/32] = __half2float(__float2half(d));
        }
    }
    __syncthreads();
    float acc = 0.0f;
    for (int b = l; b < nb; b += L) {
        moe_dec8_q8_raw r[NU];
#pragma unroll
        for (int e = 0; e < NU; ++e) {
            r[e] = b == l ? r0[e] : moe_dec8_load(base + ids[e]*sd2, b);
        }
#pragma unroll
        for (int e = 0; e < NU; ++e) {
            int q[8], s = 0;
            const float dw = moe_dec8_unpack(r[e], b, q);
            const int * u = yq + 8*(e*nb + b);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s = ggml_cuda_dp4a(q[i], u[i], s);
            }
            acc += w[e] * (dw * yd[e*nb + b] * (float) s);
        }
    }
#pragma unroll
    for (int off = L/2; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 64);
    }
    if (l == 0 && row < N) {
        dst[row] = acc;
    }
}

bool ggml_cuda_moe_dec8_supported(const int cc, const ggml_cuda_moe_dec8_args & a) {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_MOE_DEC8"); return e != nullptr && atoi(e) != 0; }();
    if (!enabled || !GGML_CUDA_CC_IS_GCN(cc)) {
        return false;
    }
    const auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
        return (const char *) p->data < (const char *) q->data + ggml_nbytes(q) && (const char *) q->data < (const char *) p->data + ggml_nbytes(p);
    };
    const int64_t M = a.down_exps->ne[0], N = a.down_exps->ne[1], NU = a.ids->ne[0], nb = M / QK8_0;
    return a.down_exps->type == GGML_TYPE_Q8_0 && M % 32 == 0 && NU*M <= MOE_DEC8_MAX_YQ && (nb == 4 || nb == 8 || nb == 16 || nb >= 32) &&
        (NU == 6 || NU == 8 || NU == 10) && ggml_nrows(a.ids) == 1 && a.ids->type == GGML_TYPE_I32 && a.ids->nb[0] == sizeof(int32_t) &&
        a.glu->type == GGML_TYPE_F32 && a.glu->ne[0] == M && a.glu->ne[1] == NU && a.glu->ne[2] == 1 && a.glu->nb[0] == sizeof(float) &&
        a.glu->nb[1] % sizeof(float) == 0 &&
        a.weights->type == GGML_TYPE_F32 && ggml_is_contiguous(a.weights) && ggml_nelements(a.weights) == NU &&
        a.dst->type == GGML_TYPE_F32 && ggml_is_contiguous(a.dst) && ggml_nelements(a.dst) == N &&
        a.down_exps->nb[1] % 4 == 0 && a.down_exps->nb[2] % 4 == 0 && ((uintptr_t) a.down_exps->data) % 4 == 0 &&
        !overlap(a.dst, a.glu) && !overlap(a.dst, a.ids) && !overlap(a.dst, a.weights);
}

template <int NU, bool PRE>
static void moe_dec8_down_launch(const int L, const block_q8_1 * yg, const float * glu, const int64_t sglu, const int32_t * ids, const float * w, const char * wd,
        float * dst, const int M, const int N, const int64_t sd1, const int64_t sd2, cudaStream_t stream) {
    const auto run = [&](auto kernel, const int rpb) {
        kernel<<<(N + rpb - 1)/rpb, 128, 0, stream>>>(yg, glu, sglu, ids, w, wd, dst, M, N, sd1, sd2);
    };
    switch (L) {
        case 4:  run(moe_dec8_down<4, NU, PRE>, 2*16); break;
        case 8:  run(moe_dec8_down<8, NU, PRE>, 2*8);  break;
        case 16: run(moe_dec8_down<16, NU, PRE>, 2*4);  break;
        default: run(moe_dec8_down<32, NU, PRE>, 2*2);  break;
    }
}

void ggml_cuda_moe_dec8(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_dec8_args & a) {
    const int M = (int) a.down_exps->ne[0], N = (int) a.down_exps->ne[1], NU = (int) a.ids->ne[0];
    const int nb = M/32;
    const int L  = nb >= 32 ? 32 : nb;
    const float * glu = (const float *) a.glu->data;
    const int64_t sglu = a.glu->nb[1]/sizeof(float);
    const int32_t * ids = (const int32_t *) a.ids->data;
    const float * w = (const float *) a.weights->data;
    const char * wd = (const char *) a.down_exps->data;
    float * dst = (float *) a.dst->data;
    const int64_t sd1 = a.down_exps->nb[1], sd2 = a.down_exps->nb[2];
    static const bool pre = [] { const char * e = getenv("GGML_CUDA_MOE_DEC8_PRE"); return e == nullptr || atoi(e) != 0; }();
    ggml_cuda_pool_alloc<block_q8_1> yg(ctx.pool());
    if (pre) {
        yg.alloc((size_t) NU*nb);
        quantize_row_q8_1_cuda(glu, GGML_TYPE_F32, yg.get(), M, sglu, sglu*NU, sglu*NU, M, NU, 1, 1, ctx.stream());
    }
#define MOE_DEC8_LAUNCH(nu) (pre ? moe_dec8_down_launch<nu, true> : moe_dec8_down_launch<nu, false>)(L, yg.get(), glu, sglu, ids, w, wd, dst, M, N, sd1, sd2, ctx.stream())
    switch (NU) {
        case 6:  MOE_DEC8_LAUNCH(6);  break;
        case 10: MOE_DEC8_LAUNCH(10); break;
        default: MOE_DEC8_LAUNCH(8);  break;
    }
#undef MOE_DEC8_LAUNCH
}
