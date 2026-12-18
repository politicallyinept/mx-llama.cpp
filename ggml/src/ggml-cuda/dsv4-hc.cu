#include "common.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = gated ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}

// ---- decode: SCALE -> SILU -> MUL_MAT(Q8_0 hc_up) -> RESHAPE -> gated DSV4_HC_PRE in one launch (gfx906) ----
// Up to 8 tokens. The low-rank row (K = 256 or 320) is scaled, activated and quantized into shared memory by every block, the block then
// computes 64 outputs: wave w holds the gates of stream w. Same per-block integer dots and scales as mul_mat_vec_q on
// quantize_q8_1 input, only the F32 order of the block sums differs.
#define HC_MIX1_IT   4 // iterations per block

typedef uint32_t hc_u32x4 __attribute__((vector_size(16), aligned(2)));
typedef uint32_t hc_u32x4a __attribute__((vector_size(16), aligned(4)));

// block b of a Q8_0 row that starts 4-byte aligned, with 4-byte aligned loads: the quants as 8 dwords and the scale
struct hc_q8_raw {
    hc_u32x4a a, b;
    uint32_t  c;
};

static __device__ __forceinline__ hc_q8_raw hc_q8_load(const char * row, const int b) {
    const uint32_t * p = (const uint32_t *) (row + sizeof(block_q8_0)*b - 2*(b & 1));
    hc_q8_raw r;
    r.a = *(const hc_u32x4a *) p;
    r.b = *(const hc_u32x4a *) (p + 4);
    r.c = p[8];
    return r;
}

static __device__ __forceinline__ float hc_q8_unpack(const hc_q8_raw & r, const int b, int * q) {
    const uint32_t y[9] = {r.a[0], r.a[1], r.a[2], r.a[3], r.b[0], r.b[1], r.b[2], r.b[3], r.c};
    const bool odd = b & 1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = odd ? (int) y[i + 1] : (int) __builtin_amdgcn_alignbyte(y[i + 1], y[i], 2);
    }
    return __half2float(__ushort_as_half((unsigned short) (odd ? y[0] >> 16 : y[0] & 0xFFFF)));
}

// the same for a Q4_0 row: 4 dwords of nibbles, unpacked to 8 dwords of signed bytes in the order of the Q8_0 quants
struct hc_q4_raw {
    hc_u32x4a a;
    uint32_t  c;
};

static __device__ __forceinline__ hc_q4_raw hc_q4_load(const char * row, const int b) {
    const uint32_t * p = (const uint32_t *) (row + sizeof(block_q4_0)*b - 2*(b & 1));
    hc_q4_raw r;
    r.a = *(const hc_u32x4a *) p;
    r.c = p[4];
    return r;
}

static __device__ __forceinline__ float hc_q4_unpack(const hc_q4_raw & r, const int b, int * q) {
    const uint32_t y[5] = {r.a[0], r.a[1], r.a[2], r.a[3], r.c};
    const bool odd = b & 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = odd ? y[i + 1] : __builtin_amdgcn_alignbyte(y[i + 1], y[i], 2);
        q[i + 0] = (int) (((((v >> 0) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
        q[i + 4] = (int) (((((v >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
    }
    return __half2float(__ushort_as_half((unsigned short) (odd ? y[0] >> 16 : y[0] & 0xFFFF)));
}

template <ggml_type type> struct hc_up_traits;
template <> struct hc_up_traits<GGML_TYPE_Q8_0> {
    typedef hc_q8_raw raw;
    static __device__ __forceinline__ raw load(const char * row, const int b) { return hc_q8_load(row, b); }
    static __device__ __forceinline__ float unpack(const raw & r, const int b, int * q) { return hc_q8_unpack(r, b, q); }
};
template <> struct hc_up_traits<GGML_TYPE_Q4_0> {
    typedef hc_q4_raw raw;
    static __device__ __forceinline__ raw load(const char * row, const int b) { return hc_q4_load(row, b); }
    static __device__ __forceinline__ float unpack(const raw & r, const int b, int * q) { return hc_q4_unpack(r, b, q); }
};

// NT tokens per block share the weight loads; blockIdx.y: group of NT tokens
template <ggml_type type, int K, int NT>
__launch_bounds__(256)
static __global__ void hc_up_mix1_f32(
        const float * __restrict__ lo, const char * __restrict__ w, const float * __restrict__ xn, float * __restrict__ dst,
        const int E, const int64_t w_stride, const int64_t sx1, const int64_t sx2, const int64_t slo, const float s_lo, const float s_mix,
        block_q8_1 * __restrict__ q8) {
    lo  += (int64_t) blockIdx.y*NT*slo;
    xn  += (int64_t) blockIdx.y*NT*sx2;
    dst += (int64_t) blockIdx.y*NT*E;
    __shared__ float v [NT][K];
    __shared__ int   qs[NT][K/4];
    __shared__ float ds[NT][K/32];
    __shared__ float red[NT][4][HC_MIX1_IT][64];
    __shared__ float out[NT][4][64];

    const int tid = threadIdx.x;
    // wave ih reads stream ih: one Q8_0 block per lane, so that a wave loads whole consecutive rows
    const int ih   = tid / 64;
    const int lane = tid % 64;
    constexpr int nb = K/32;
    constexpr int nr = 64/nb;          // rows per wave and iteration
    const int r    = lane / nb;
    const int b    = lane % nb;
    constexpr int no = nr*HC_MIX1_IT;  // outputs per block
    const int i_lo = blockIdx.x*no;
    typename hc_up_traits<type>::raw raw[HC_MIX1_IT];
    // all loads first (before the activation staging too, E1), a branch or a use in between would make them wait for
    // each other; unused lanes load a valid block
#pragma unroll
    for (int it = 0; it < HC_MIX1_IT; ++it) {
        const int i0 = min(i_lo + it*nr + min(r, nr - 1), E - 1);
        raw[it] = hc_up_traits<type>::load(w + ((int64_t) ih*E + i0)*w_stride, b);
    }
    for (int i = tid; i < NT*K; i += 256) {
        const float x = s_lo * lo[(i / K)*slo + i % K];
        v[i / K][i % K] = x / (1.0f + expf(-x));
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        for (int i = tid; i < K; i += 256) {
            // threads of one 32-value block share 32 lanes of a wave
            const float xi = v[t][i];
            const float amax = warp_reduce_max<32>(fabsf(xi));
            const float d = amax / 127.0f;
            ((int8_t *) qs[t])[i] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (i % 32 == 0) {
                ds[t][i/32] = (float) (ggml_half) __float2half(d);
            }
        }
    }
    __syncthreads();

    int   wq[HC_MIX1_IT][8];
    float wd[HC_MIX1_IT];
#pragma unroll
    for (int it = 0; it < HC_MIX1_IT; ++it) {
        wd[it] = hc_up_traits<type>::unpack(raw[it], b, wq[it]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int * u = qs[t] + 8*b;
#pragma unroll
        for (int it = 0; it < HC_MIX1_IT; ++it) {
            int si = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                si = ggml_cuda_dp4a(wq[it][i], u[i], si);
            }
            red[t][ih][it][lane] = wd[it] * ds[t][b] * (float) si;
        }
    }
    __syncthreads();
    // lane o of wave ih: the gate of output i_lo + o in stream ih
    const int o = lane;
    if (o < no && i_lo + o < E) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float g = 0.0f;
            const float * rp = &red[t][ih][o / nr][(o % nr)*nb];
#pragma unroll
            for (int k = 0; k < nb; ++k) {
                g += rp[k];
            }
            out[t][ih][o] = xn[t*sx2 + ih*sx1 + i_lo + o] * (1.0f / (1.0f + expf(-g)));
        }
    }
    __syncthreads();
    if (ih == 0 && q8 != nullptr) {
        // q8_1 copy (host guarantees no == 32 and E % 32 == 0: this block's outputs are one q8_1 block), the
        // arithmetic of quantize_q8_1
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const bool ok = o < no && i_lo + o < E;
            const float y = ok ? s_mix * (out[t][0][o] + out[t][1][o] + out[t][2][o] + out[t][3][o]) : 0.0f;
            if (ok) {
                dst[(int64_t) t*E + i_lo + o] = y;
            }
            const float amax = warp_reduce_max<32>(fabsf(y));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(y / d);
            const int sum = warp_reduce_sum<32>((int) q);
            if (o < 32) {
                block_q8_1 * b = q8 + ((int64_t) blockIdx.y*NT + t)*(E/QK8_1) + blockIdx.x;
                b->qs[o] = q;
                if (o == 0) {
                    b->ds = make_half2(d, d * sum);
                }
            }
        }
        return;
    }
    if (ih == 0 && o < no && i_lo + o < E) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            dst[(int64_t) t*E + i_lo + o] = s_mix * (out[t][0][o] + out[t][1][o] + out[t][2][o] + out[t][3][o]);
        }
    }
}

// scale is null when the activation reads the low-rank row directly (qwen4exp with merged hc_down_inject weights, a view then)
bool ggml_cuda_hc_up_mix1_supported(const int cc, const ggml_tensor * scale, const ggml_tensor * silu, const ggml_tensor * mm, const ggml_tensor * pre) {
    const ggml_tensor * lo = scale ? scale->src[0] : silu->src[0];
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * xn = pre->src[0];
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    return GGML_CUDA_CC_IS_GCN(cc) && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && (!scale || (silu->src[0] == scale && ggml_get_op_params_f32(scale, 1) == 0.0f)) && mm->src[1] == silu &&
        lo->type == GGML_TYPE_F32 && lo->nb[0] == sizeof(float) && lo->nb[1] % sizeof(float) == 0 && ggml_is_matrix(lo) && ggml_nrows(lo) <= 8 && ggml_nrows(lo) == xn->ne[2] &&
        lo->ne[0] == w->ne[0] && (lo->ne[0] == 256 || lo->ne[0] == 320) && w->nb[1] % 4 == 0 && ((uintptr_t) w->data) % 4 == 0 && (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q4_0) &&
        w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) && ggml_get_op_params_i32(pre, 1) != 0 &&
        xn->type == GGML_TYPE_F32 && xn->nb[0] == sizeof(float) && xn->ne[1] == 4 && xn->ne[3] == 1 &&
        w->ne[1] == 4*xn->ne[0] && pre->type == GGML_TYPE_F32 && pre->nb[0] == sizeof(float) && pre->ne[0] == xn->ne[0] &&
        ggml_nrows(pre) == ggml_nrows(lo) && ggml_is_contiguous(pre) && !overlaps(pre, xn) && !overlaps(pre, lo);
}

template <ggml_type type>
static auto hc_up_mix1_kernel(const int K, const int NT) {
    const auto k256 = NT == 1 ? hc_up_mix1_f32<type, 256, 1> : NT == 2 ? hc_up_mix1_f32<type, 256, 2> : NT == 3 ? hc_up_mix1_f32<type, 256, 3> : hc_up_mix1_f32<type, 256, 4>;
    const auto k320 = NT == 1 ? hc_up_mix1_f32<type, 320, 1> : NT == 2 ? hc_up_mix1_f32<type, 320, 2> : NT == 3 ? hc_up_mix1_f32<type, 320, 3> : hc_up_mix1_f32<type, 320, 4>;
    return K == 256 ? k256 : k320;
}

bool ggml_cuda_hc_up_mix1_q8_ok(const ggml_tensor * mm, const ggml_tensor * pre) {
    return 64/((int) mm->src[0]->ne[0]/32) * HC_MIX1_IT == QK8_1 && pre->ne[0] % QK8_1 == 0;
}

void ggml_cuda_hc_up_mix1(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * silu, const ggml_tensor * mm, ggml_tensor * pre, void * q8) {
    const ggml_tensor * lo = scale ? scale->src[0] : silu->src[0];
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * xn = pre->src[0];
    const int E = (int) xn->ne[0];
    const int no = 64/((int) w->ne[0]/32) * HC_MIX1_IT; // outputs per block
    const int T  = (int) xn->ne[2];
    const int NT = T <= 4 ? T : 1;
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3((E + no - 1)/no, T/NT, 1), dim3(256, 1, 1), 0, ctx.stream());
    const auto kernel = w->type == GGML_TYPE_Q4_0 ? hc_up_mix1_kernel<GGML_TYPE_Q4_0>((int) w->ne[0], NT) : hc_up_mix1_kernel<GGML_TYPE_Q8_0>((int) w->ne[0], NT);
    ggml_cuda_kernel_launch(kernel, lp, (const float *) lo->data, (const char *) w->data, (const float *) xn->data,
        (float *) pre->data, E, (int64_t) w->nb[1], (int64_t) (xn->nb[1]/sizeof(float)), (int64_t) (xn->nb[2]/sizeof(float)),
        (int64_t) (lo->nb[1]/sizeof(float)), scale ? ggml_get_op_params_f32(scale, 0) : 1.0f, ggml_get_op_params_f32(pre, 0),
        ggml_cuda_hc_up_mix1_q8_ok(mm, pre) ? (block_q8_1 *) q8 : nullptr);
}

// ---- decode: hc_down (Q8_0 or Q4_0, many rows) and hc_inject (F32, 4 rows) on the same vector in one launch (gfx906) ----
// qs/ds: the vector as int8 blocks of 32 and their scales. One row per block.
#define HC_DI_VMAX 5 // streams of 2560 values: 5 float2 per thread, 5 blocks of 64 lanes for the whole vector

// R rows of hc_down per block share the reads of the vector, which cost as much as the weights
// 4 consecutive inject weights as f32: F32, or BF16 (the bf16 bits are the high half of the f32)
template <bool WB>
static __device__ __forceinline__ float4 hc_inject_load4(const void * __restrict__ wi, const int64_t i4) {
    if constexpr (WB) {
        const uint2 b = ((const uint2 *) wi)[i4];
        return make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xFFFF0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xFFFF0000u));
    } else {
        return ((const float4 *) wi)[i4];
    }
}

template <ggml_type WT, bool WB, int NI, int NT, int R>
__launch_bounds__(64*NI)
static __global__ void hc_down_inject_f32(
        const char * __restrict__ w, const void * __restrict__ wi, const int8_t * __restrict__ qs, const float * __restrict__ ds,
        const float * __restrict__ x, float * __restrict__ dst, float * __restrict__ dsti,
        const int M, const int64_t w_stride, const int64_t wi_stride) {
    __shared__ float red[NT*R][NI];
    const int tid = threadIdx.x;
    const int bx  = blockIdx.x;
    // NT tokens share the weight loads; blockIdx.y: group of NT tokens
    constexpr int K = NI*64*32;
    qs   += (int64_t) blockIdx.y*NT*K;
    ds   += (int64_t) blockIdx.y*NT*(K/32);
    x    += (int64_t) blockIdx.y*NT*K;
    dst  += (int64_t) blockIdx.y*NT*M;
    dsti += (int64_t) blockIdx.y*NT*4;
    float acc[NT*R];
#pragma unroll
    for (int t = 0; t < NT*R; ++t) {
        acc[t] = 0.0f;
    }
    if (bx >= 4) {
        // one block of the row per thread
        typename hc_up_traits<WT>::raw raw[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            raw[i] = hc_up_traits<WT>::load(w + min((bx - 4)*R + i, M - 1)*w_stride, tid);
        }
        int4  u0[NT], u1[NT];
        float xd[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            u0[t] = ((const int4 *) (qs + t*K))[2*tid + 0];
            u1[t] = ((const int4 *) (qs + t*K))[2*tid + 1];
            xd[t] = ds[t*(K/32) + tid];
        }
#pragma unroll
        for (int i = 0; i < R; ++i) {
            int q[8];
            const float wd = hc_up_traits<WT>::unpack(raw[i], tid, q);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int s = 0;
                s = ggml_cuda_dp4a(q[0], u0[t].x, s);
                s = ggml_cuda_dp4a(q[1], u0[t].y, s);
                s = ggml_cuda_dp4a(q[2], u0[t].z, s);
                s = ggml_cuda_dp4a(q[3], u0[t].w, s);
                s = ggml_cuda_dp4a(q[4], u1[t].x, s);
                s = ggml_cuda_dp4a(q[5], u1[t].y, s);
                s = ggml_cuda_dp4a(q[6], u1[t].z, s);
                s = ggml_cuda_dp4a(q[7], u1[t].w, s);
                acc[i*NT + t] = wd * xd[t] * (float) s;
            }
        }
    } else {
        // the hc_inject rows first: they are the long blocks
        float4 qv[8], av[NT][8];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            qv[n] = hc_inject_load4<WB>(wi, bx*wi_stride/4 + tid + 64*NI*n);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                av[t][n] = ((const float4 *) (x + t*K))[tid + 64*NI*n];
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc[t] = fmaf(qv[n].x, av[t][n].x, acc[t]);
                acc[t] = fmaf(qv[n].y, av[t][n].y, acc[t]);
                acc[t] = fmaf(qv[n].z, av[t][n].z, acc[t]);
                acc[t] = fmaf(qv[n].w, av[t][n].w, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT*R; ++t) {
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            acc[t] += __shfl_xor(acc[t], off, 64);
        }
        if (tid % 64 == 0) {
            red[t][tid / 64] = acc[t];
        }
    }
    __syncthreads();
    if (tid < (bx >= 4 ? NT*R : NT)) {
        float v = red[tid][0];
#pragma unroll
        for (int n = 1; n < NI; ++n) {
            v += red[tid][n];
        }
        if (bx < 4) {
            dsti[tid*4 + bx] = v;
        } else if ((bx - 4)*R + tid/NT < M) {
            dst[(tid % NT)*M + (bx - 4)*R + tid/NT] = v;
        }
    }
}

// HC_POST (one token, identity comb) -> RMS_NORM -> MUL(gamma) -> quantize. One block per stream.
static __global__ void hc_post_norm_q(
        const float * __restrict__ x, const float * __restrict__ res, const float * __restrict__ post, const float * __restrict__ gamma,
        float * __restrict__ dst, float * __restrict__ xn, int8_t * __restrict__ qs, float * __restrict__ ds,
        const int E, const int64_t sr, const int64_t sp, const int64_t sg, const int64_t sd, const float g_in, const float g_out,
        const int gated, const float eps) {
    __shared__ float red[4];
    const int tid  = threadIdx.x;
    const int lane = tid % 64;
    const int wave = tid / 64;
    const int ih   = blockIdx.x;
    float p = post[ih*sp];
    if (gated) {
        p = g_out * (1.0f / (1.0f + expf(-(g_in * p))));
    }
    float2 v[HC_DI_VMAX], rv[HC_DI_VMAX], m[HC_DI_VMAX];
    // all loads first, so that they do not wait for each other
#pragma unroll
    for (int k = 0; k < HC_DI_VMAX; ++k) {
        const int j = tid + 256*k;
        v [k] = ((const float2 *) x)[j];
        rv[k] = ((const float2 *) (res   + ih*sr))[j];
        m [k] = ((const float2 *) (gamma + ih*sg))[j];
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < HC_DI_VMAX; ++k) {
        v[k].x = v[k].x*p + rv[k].x;
        v[k].y = v[k].y*p + rv[k].y;
        ((float2 *) (dst + ih*sd))[tid + 256*k] = v[k];
        ss += v[k].x*v[k].x + v[k].y*v[k].y;
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off, 64);
    }
    if (lane == 0) {
        red[wave] = ss;
    }
    __syncthreads();
    const float r = rsqrtf((red[0] + red[1] + red[2] + red[3])/E + eps);
#pragma unroll
    for (int k = 0; k < HC_DI_VMAX; ++k) {
        const int j = tid + 256*k;
        const float2 o = make_float2(v[k].x*r*m[k].x, v[k].y*r*m[k].y);
        ((float2 *) (xn + ih*E))[j] = o;
        const float amax = warp_reduce_max<16>(fmaxf(fabsf(o.x), fabsf(o.y)));
        const float d = amax / 127.0f;
        qs[ih*E + 2*j + 0] = amax == 0.0f ? 0 : (int8_t) roundf(o.x / d);
        qs[ih*E + 2*j + 1] = amax == 0.0f ? 0 : (int8_t) roundf(o.y / d);
        if (j % 16 == 0) {
            ds[(ih*E + 2*j)/32] = (float) (ggml_half) __float2half(d);
        }
    }
}

// the same int8 blocks from a vector that is already there
static __global__ void hc_quantize(const float * __restrict__ x, int8_t * __restrict__ qs, float * __restrict__ ds, const int K) {
    const int i = blockIdx.x*256 + threadIdx.x;
    const float xi = i < K ? x[i] : 0.0f;
    const float amax = warp_reduce_max<32>(fabsf(xi));
    const float d = amax / 127.0f;
    if (i < K) {
        qs[i] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        if (i % 32 == 0) {
            ds[i/32] = (float) (ggml_half) __float2half(d);
        }
    }
}

bool ggml_cuda_hc_down_inject_supported(const int cc, const ggml_tensor * down, const ggml_tensor * inject) {
    const ggml_tensor * w = down->src[0], * wi = inject->src[0], * x = down->src[1];
    return GGML_CUDA_CC_IS_GCN(cc) && inject->src[1] == x && (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q4_0) && (wi->type == GGML_TYPE_F32 || wi->type == GGML_TYPE_BF16) && x->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(x) && ggml_nrows(x) <= 8 && ((uintptr_t) x->data) % 16 == 0 && x->ne[0] == HC_DI_VMAX*64*32 &&
        ggml_is_matrix(w) && ggml_is_matrix(wi) && w->ne[0] == x->ne[0] && wi->ne[0] == x->ne[0] && wi->ne[1] == 4 &&
        wi->nb[0] == ggml_type_size(wi->type) && (wi->nb[1]/wi->nb[0]) % 4 == 0 && ((uintptr_t) wi->data) % (4*wi->nb[0]) == 0 &&
        w->nb[1] % 4 == 0 && ((uintptr_t) w->data) % 4 == 0 && down->type == GGML_TYPE_F32 && inject->type == GGML_TYPE_F32 && ggml_is_contiguous(down) && ggml_is_contiguous(inject);
}

static void hc_down_inject_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * inject, const int8_t * qs, const float * ds) {
    const ggml_tensor * w = down->src[0], * wi = inject->src[0];
    const int M = (int) w->ne[1];
    const int T  = (int) ggml_nrows(down);
    const int NT = T <= 4 ? T : 1;
    const int R  = NT == 1 ? 1 : 2;
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3((M + R - 1)/R + 4, T/NT, 1), dim3(64*HC_DI_VMAX, 1, 1), 0, ctx.stream());
    const bool q4 = w->type == GGML_TYPE_Q4_0, wb = wi->type == GGML_TYPE_BF16;
#define HC_DI_K(wt, b) (NT == 1 ? hc_down_inject_f32<wt, b, HC_DI_VMAX, 1, 1> : NT == 2 ? hc_down_inject_f32<wt, b, HC_DI_VMAX, 2, 2> : \
                        NT == 3 ? hc_down_inject_f32<wt, b, HC_DI_VMAX, 3, 2> : hc_down_inject_f32<wt, b, HC_DI_VMAX, 4, 2>)
    const auto kernel = q4 ? (wb ? HC_DI_K(GGML_TYPE_Q4_0, true) : HC_DI_K(GGML_TYPE_Q4_0, false))
                           : (wb ? HC_DI_K(GGML_TYPE_Q8_0, true) : HC_DI_K(GGML_TYPE_Q8_0, false));
#undef HC_DI_K
    ggml_cuda_kernel_launch(kernel, lp, (const char *) w->data, (const void *) wi->data, qs, ds, (const float *) down->src[1]->data,
        (float *) down->data, (float *) inject->data, M, (int64_t) w->nb[1], (int64_t) (wi->nb[1]/wi->nb[0]));
}

void ggml_cuda_hc_down_inject(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * inject) {
    const ggml_tensor * x = down->src[1];
    const int K = (int) ggml_nelements(x); // of all tokens
    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), K + K/32*sizeof(float));
    int8_t * qs = (int8_t *) tmp.get();
    float  * ds = (float *) (tmp.get() + K);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3((K + 255)/256, 1, 1), dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hc_quantize, lp, (const float *) x->data, qs, ds, K);
    hc_down_inject_launch(ctx, down, inject, qs, ds);
}

bool ggml_cuda_hc_post_entry_supported(const ggml_tensor * post_w, const ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul) {
    const ggml_tensor * x = post->src[0], * res = post->src[1], * gamma = mul->src[1];
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    const int64_t E = post->ne[0];
    for (const ggml_tensor * t : { x, res, gamma, post_w, post, (const ggml_tensor *) mul }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || ((uintptr_t) t->data) % 8 != 0 || t->nb[1] % 8 != 0) {
            return false;
        }
    }
    // dst may be the residual itself, anything else must not be overwritten while other blocks still read it
    const bool dst_ok = !overlaps(post, res) || (post->data == res->data && post->nb[1] == res->nb[1]);
    return post->src[3] == nullptr && post->ne[1] == 4 && post->ne[2] == 1 && post->ne[3] == 1 && E == 512*HC_DI_VMAX &&
        ggml_nrows(x) == 1 && x->ne[0] == E && ggml_nelements(post_w) == 4 && ggml_is_contiguous(post_w) &&
        norm->src[0] == post && mul->src[0] == norm && gamma->ne[0] == E && gamma->ne[1] == 4 && ggml_nelements(gamma) == 4*E && ggml_is_contiguous(gamma) &&
        ggml_is_contiguous(mul) && dst_ok && !overlaps(post, x) && !overlaps(post, post_w) &&
        !overlaps(mul, x) && !overlaps(mul, post_w) && !overlaps(mul, res) && !overlaps(mul, post);
}

void ggml_cuda_hc_post_entry(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in, const ggml_tensor * scale_out, const ggml_tensor * post,
        const ggml_tensor * norm, const ggml_tensor * mul, const ggml_tensor * down, const ggml_tensor * inject) {
    const ggml_tensor * x = post->src[0], * res = post->src[1], * gamma = mul->src[1], * post_w = scale_in->src[0];
    const int E = (int) post->ne[0], K = 4*E;
    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), K + K/32*sizeof(float));
    int8_t * qs = (int8_t *) tmp.get();
    float  * ds = (float *) (tmp.get() + K);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(4, 1, 1), dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hc_post_norm_q, lp, (const float *) x->data, (const float *) res->data, (const float *) post_w->data, (const float *) gamma->data,
        (float *) post->data, (float *) mul->data, qs, ds, E, (int64_t) (res->nb[1]/sizeof(float)), (int64_t) 1,
        (int64_t) (gamma->nb[1]/sizeof(float)), (int64_t) (post->nb[1]/sizeof(float)),
        ggml_get_op_params_f32(scale_in, 0), ggml_get_op_params_f32(scale_out, 0), 1, ggml_get_op_params_f32(norm, 0));
    hc_down_inject_launch(ctx, down, inject, qs, ds);
}

// ---- gated HC_POST (identity comb) -> RMS_NORM -> MUL(gamma), one block per stream and token (gfx906) ----
#define HC_PN_IT 3 // float4 per thread: streams of up to 3072 values

static __global__ void hc_post_norm_n(
        const float * __restrict__ x, const float * res, const float * __restrict__ post, const float * __restrict__ gamma,
        float * dst, float * __restrict__ xn, const int E, const int64_t spost, const float g_in, const float g_out, const float eps,
        block_q8_1 * __restrict__ q8) {
    __shared__ float red[4];
    const int tid  = threadIdx.x;
    const int wave = tid / 64;
    const int ih   = blockIdx.x;
    const int64_t t    = blockIdx.y;
    const int64_t base = t*4*E + ih*E;
    const float p = g_out * (1.0f / (1.0f + expf(-(g_in * post[t*spost + ih]))));
    const float4 * x4 = (const float4 *) (x + t*E);
    const float4 * r4 = (const float4 *) (res + base);
    float4 v[HC_PN_IT], r[HC_PN_IT], m[HC_PN_IT];
    // all loads first, threads past the end load the last value again
#pragma unroll
    for (int k = 0; k < HC_PN_IT; ++k) {
        const int j = min(tid + 256*k, E/4 - 1);
        v[k] = x4[j];
        r[k] = r4[j];
        m[k] = ((const float4 *) (gamma + ih*E))[j];
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < HC_PN_IT; ++k) {
        v[k].x = v[k].x*p + r[k].x;
        v[k].y = v[k].y*p + r[k].y;
        v[k].z = v[k].z*p + r[k].z;
        v[k].w = v[k].w*p + r[k].w;
        if (tid + 256*k < E/4) {
            ((float4 *) (dst + base))[tid + 256*k] = v[k];
            ss += v[k].x*v[k].x + v[k].y*v[k].y + v[k].z*v[k].z + v[k].w*v[k].w;
        }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off, 64);
    }
    if (tid % 64 == 0) {
        red[wave] = ss;
    }
    __syncthreads();
    const float n = rsqrtf((red[0] + red[1] + red[2] + red[3])/E + eps);
#pragma unroll
    for (int k = 0; k < HC_PN_IT; ++k) {
        if (tid + 256*k < E/4) {
            ((float4 *) (xn + base))[tid + 256*k] = make_float4(v[k].x*n*m[k].x, v[k].y*n*m[k].y, v[k].z*n*m[k].z, v[k].w*n*m[k].w);
        }
    }
    if (q8 == nullptr) {
        return;
    }
    // and the q8_1 copy a following matvec reads (bit-equal to quantize_q8_1): 8 threads hold a block of 32 values
#pragma unroll
    for (int k = 0; k < HC_PN_IT; ++k) {
        if (256*k >= E/4) {
            break;
        }
        const float y[4] = { v[k].x*n*m[k].x, v[k].y*n*m[k].y, v[k].z*n*m[k].z, v[k].w*n*m[k].w };
        float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 64));
        }
        const float d = amax / 127.0f;
        int q[4], sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = amax == 0.0f ? 0 : (int8_t) roundf(y[i] / d);
            sum += q[i];
        }
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            sum += __shfl_xor(sum, off, 64);
        }
        if (tid + 256*k < E/4) {
            const int64_t e0 = base + 4*(tid + 256*k);
            block_q8_1 * b = q8 + e0/QK8_1;
            ((int *) b->qs)[(e0 % QK8_1)/4] = (q[0] & 0xFF) | ((q[1] & 0xFF) << 8) | ((q[2] & 0xFF) << 16) | ((q[3] & 0xFF) << 24);
            if (tid % 8 == 0) {
                b->ds = make_half2(d, d * sum);
            }
        }
    }
}

bool ggml_cuda_hc_post_norm_supported(const int cc, const ggml_tensor * post_w, const ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul) {
    const ggml_tensor * x = post->src[0], * res = post->src[1], * gamma = mul->src[1];
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    const int64_t E = post->ne[0], T = post->ne[2];
    if (!GGML_CUDA_CC_IS_GCN(cc) || T < 1 || T > 65535) {
        return false;
    }
    for (const ggml_tensor * t : { x, res, gamma, post_w, post, (const ggml_tensor *) mul }) {
        if (t->type != GGML_TYPE_F32 || (t != post_w && (!ggml_is_contiguous(t) || ((uintptr_t) t->data) % 16 != 0))) {
            return false;
        }
    }
    return post->src[3] == nullptr && post->ne[1] == 4 && post->ne[3] == 1 && E % 4 == 0 && E <= 1024*HC_PN_IT &&
        x->ne[0] == E && ggml_nelements(x) == E*T && ggml_nelements(res) == 4*E*T && post_w->ne[0] == 4 && ggml_nelements(post_w) == 4*T &&
        ggml_is_matrix(post_w) && post_w->nb[0] == sizeof(float) && post_w->nb[1] % sizeof(float) == 0 &&
        norm->src[0] == post && mul->src[0] == norm && gamma->ne[0] == E && ggml_nelements(gamma) == 4*E && ggml_nelements(mul) == 4*E*T &&
        (post->data == res->data || !overlaps(post, res)) && !overlaps(post, x) && !overlaps(post, post_w) &&
        !overlaps(mul, x) && !overlaps(mul, post_w) && !overlaps(mul, res) && !overlaps(mul, post);
}

// scale_in is null when the sigmoid reads post_w directly
void ggml_cuda_hc_post_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in, const ggml_tensor * post_w, const ggml_tensor * scale_out,
        const ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul, void * q8) {
    const int E = (int) post->ne[0];
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(4, (unsigned) post->ne[2], 1), dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hc_post_norm_n, lp, (const float *) post->src[0]->data, (const float *) post->src[1]->data, (const float *) post_w->data,
        (const float *) mul->src[1]->data, (float *) post->data, (float *) mul->data, E, (int64_t) (post_w->nb[1]/sizeof(float)),
        scale_in ? ggml_get_op_params_f32(scale_in, 0) : 1.0f,
        ggml_get_op_params_f32(scale_out, 0), ggml_get_op_params_f32(norm, 0), (block_q8_1 *) q8);
}
