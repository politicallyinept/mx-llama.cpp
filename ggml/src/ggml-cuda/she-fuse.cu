#include <cfloat>
#include "she-fuse.cuh"

// Ported from CV (castagna-veloce): hc-dec.cu shexp_gate_add + gcn-f16-matvec.cu gcn_f32_mv.
// Adoption 2026-10-27: GGML_CUDA_SHE_FUSE now defaults to 1 (ON) here, matching CV defaults
// (GGML_CUDA_SHEXP_GATE_FUSE / GGML_CUDA_GCN_F32_MV). GGML_CUDA_SHE_FUSE=0 still disables. KS tuning knob GGML_CUDA_SHE_FUSE_KS (CV: GGML_CUDA_GCN_F32_MV_KS).
// GGML_CUDA_SHE_FUSE_TRACE=1 prints every fusion firing and every remaining f32 mul_mat_vec_f launch so the
// per-step kernel-count drop can be witnessed without rocprofv3.

#include <cstdio>
#include <cstdlib>
#include <climits>
#include <mutex>
#include <string>
#include <unordered_map>

static int she_fuse_env(const char * name, int dflt) {
    static std::unordered_map<std::string, int> cache;
    static std::mutex mtx;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(name);
    if (it != cache.end()) {
        return it->second;
    }
    const char * e = getenv(name);
    const int v = e ? atoi(e) : dflt;
    cache.emplace(name, v);
    return v;
}

bool ggml_cuda_she_fuse_trace(void) {
    return she_fuse_env("GGML_CUDA_SHE_FUSE_TRACE", 0) != 0;
}

// ---------------------------------------------------------------------------
// Shared-expert gate tail (CV hc-dec.cu):
// MUL_MAT(w_g [K], x) -> SIGMOID -> MUL(shexp, .) -> ADD(moe, .) in one kernel:
//   out[e,t] = moe[e,t] + shexp[e,t] * sigmoid(dot(w_g, x[:,t]))
// One block per token (the dot product needs the whole row first). Four launches -> one at decode (<= 8 tokens).
// ---------------------------------------------------------------------------
static __global__ void __launch_bounds__(256) shexp_gate_add(
        const float * __restrict__ wg, const float * __restrict__ x, const float * __restrict__ shexp,
        const float * __restrict__ moe, float * __restrict__ out, const int K, const int E,
        const int64_t s_x, const int64_t s_sh, const int64_t s_moe, const int64_t s_out) {
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x;
    const float4 * xp = (const float4 *) (x + t*s_x);
    const float4 * wp = (const float4 *) wg;
    float acc = 0.0f;
    for (int k = tid; k < K/4; k += 256) {
        const float4 a = xp[k], b = wp[k];
        acc += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
    }
    constexpr int ws = ggml_cuda_get_physical_warp_size();
    __shared__ float red[256/ws];
    acc = warp_reduce_sum<ws>(acc);
    if (tid % ws == 0) {
        red[tid / ws] = acc;
    }
    __syncthreads();
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 256/ws; ++i) {
        dot += red[i];
    }
    const float g = 1.0f / (1.0f + expf(-dot));
    for (int e = tid; e < E; e += 256) {
        out[t*s_out + e] = moe[t*s_moe + e] + shexp[t*s_sh + e]*g;
    }
}

static bool shexp_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool ggml_cuda_shexp_gate_add_supported(const ggml_tensor * mm, const ggml_tensor * sig, const ggml_tensor * mul,
                                        const ggml_tensor * add) {
    static const int enabled = she_fuse_env("GGML_CUDA_SHE_FUSE", 1);
    if (!enabled) {
        return false;
    }
    const ggml_tensor * wg = mm->src[0], * x = mm->src[1];
    if (sig->src[0] != mm || !(mul->src[0] == sig || mul->src[1] == sig) || !(add->src[0] == mul || add->src[1] == mul)) {
        return false;
    }
    const ggml_tensor * sh  = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * moe = add->src[0] == mul ? add->src[1] : add->src[0];
    const int64_t K = wg->ne[0], E = sh->ne[0], N = x->ne[1];
    // same-index elementwise tail (out may replace moe/shexp exactly); the dot inputs may not be overwritten
    // by another token's block
    const auto same_or_disjoint = [](const ggml_tensor * o, const ggml_tensor * in) {
        return !shexp_overlap(o, in) || (o->data == in->data && o->nb[1] == in->nb[1]);
    };
    // decode / verify only: at prefill the launches do not matter and the unfused path keeps prefill bit-identical
    return N <= 8 && wg->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && sh->type == GGML_TYPE_F32 && moe->type == GGML_TYPE_F32 &&
        add->type == GGML_TYPE_F32 && wg->ne[1] == 1 && ggml_is_contiguous(wg) && K % 4 == 0 &&
        x->ne[0] == K && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && ((uintptr_t) x->data) % 16 == 0 &&
        ((uintptr_t) wg->data) % 16 == 0 && x->ne[2] == 1 && x->ne[3] == 1 &&
        mm->ne[0] == 1 && mm->ne[1] == N && ggml_are_same_shape(sh, moe) && ggml_are_same_shape(add, sh) &&
        sh->ne[1] == N && sh->ne[2] == 1 && sh->ne[3] == 1 && sh->nb[0] == sizeof(float) && moe->nb[0] == sizeof(float) &&
        add->nb[0] == sizeof(float) && E > 0 &&
        !shexp_overlap(add, wg) && same_or_disjoint(add, x) && same_or_disjoint(add, sh) && same_or_disjoint(add, moe);
}

void ggml_cuda_shexp_gate_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * sig,
                              const ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * wg = mm->src[0], * x = mm->src[1];
    const ggml_tensor * sh  = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * moe = add->src[0] == mul ? add->src[1] : add->src[0];
    if (ggml_cuda_she_fuse_trace()) {
        fprintf(stderr, "[she-fuse] shexp_gate_add K=%d E=%d N=%d\n", (int) wg->ne[0], (int) sh->ne[0], (int) x->ne[1]);
    }
    shexp_gate_add<<<(unsigned) x->ne[1], 256, 0, ctx.stream()>>>(
        (const float *) wg->data, (const float *) x->data, (const float *) sh->data, (const float *) moe->data,
        (float *) add->data, (int) wg->ne[0], (int) sh->ne[0], x->nb[1]/sizeof(float), sh->nb[1]/sizeof(float),
        moe->nb[1]/sizeof(float), add->nb[1]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Dense F32 x F32 matvec (CV gcn-f16-matvec.cu gcn_f32_mv): F32 weights with 65..8192 rows (the MoE router).
// KS waves per row, each streaming a rotated slice of the row in 16-byte loads; the activations come from global
// memory (L1/L2) as float4. Fewer rows than 65 keep mul_mat_vec_f.
// ---------------------------------------------------------------------------
template <int NT, int KS>
__launch_bounds__(256)
static __global__ void gcn_f32_mv(const float * __restrict__ W, const float * __restrict__ y, float * __restrict__ dst,
        const int K, const int M, const int64_t w_stride, const int64_t y_stride, const int64_t d_stride) {
    __shared__ float red[KS > 1 ? 4*NT : 1];
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const int ks   = wave % KS;
    const int row  = blockIdx.x*(4/KS) + wave / KS;
    const bool live = row < M;
    const int nc   = K / 4; // 16-byte chunks
    const int ns   = (nc + 63) / 64;
    const int s_lo = ks*ns/KS;
    const int sn   = (ks + 1)*ns/KS - s_lo;
    const int rot  = sn > 0 ? row % sn : 0;
    const float4 * wr = (const float4 *) (W + (int64_t) min(row, M - 1)*w_stride);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
#pragma unroll 4
        for (int s0 = 0; s0 < sn; ++s0) {
            const int c = (s_lo + (s0 + rot < sn ? s0 + rot : s0 + rot - sn))*64 + lane;
            if (c >= nc) {
                continue;
            }
            const float4 q = wr[c];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 a = *(const float4 *) (y + t*y_stride + 4*c);
                float s = acc[t];
                s = fmaf(q.x, a.x, s);
                s = fmaf(q.y, a.y, s);
                s = fmaf(q.z, a.z, s);
                s = fmaf(q.w, a.w, s);
                acc[t] = s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            v += __shfl_xor(v, off, 64);
        }
        if constexpr (KS == 1) {
            if (lane == t && live) {
                dst[t*d_stride + row] = v;
            }
        } else if (lane == t) {
            red[wave*NT + t] = v;
        }
    }
    if constexpr (KS > 1) {
        __syncthreads();
        if (ks == 0 && lane < NT && live) {
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < KS; ++k) {
                v += red[(wave + k)*NT + lane];
            }
            dst[lane*d_stride + row] = v;
        }
    }
}

bool ggml_cuda_gcn_f32_matvec(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const int env    = she_fuse_env("GGML_CUDA_SHE_FUSE", 1);
    static const int env_ks = she_fuse_env("GGML_CUDA_SHE_FUSE_KS", 0);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    // the hyper-connection inject (4 rows of 10240): opt in with GGML_CUDA_HC_INJECT=1
    static const int env_hc = she_fuse_env("GGML_CUDA_HC_INJECT", 0);
    const bool hc_inject = env_hc && M == 4 && K >= 4096;
    if (!env || !GGML_CUDA_CC_IS_GCN(cc) || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32 || N < 1 || N > 4 || (M <= 64 && !hc_inject) || M > 8192 || K % 4 != 0 || K < 1024 || K > INT_MAX ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src0->nb[0] != sizeof(float) || src0->nb[1] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0 ||
            src1->nb[0] != sizeof(float) || (N > 1 && src1->nb[1] % 16 != 0) || ((uintptr_t) src1->data) % 16 != 0 ||
            dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int ks = env_ks ? env_ks : M < 1024 ? 4 : M < 4096 ? 2 : 1;
    if (ggml_cuda_she_fuse_trace()) {
        fprintf(stderr, "[she-fuse] gcn_f32_mv M=%d K=%d N=%d ks=%d\n", (int) M, (int) K, (int) N, ks);
    }
    const int64_t ws = src0->nb[1] / sizeof(float);
    const int64_t ys = N > 1 ? src1->nb[1] / sizeof(float) : 0;
    const int64_t ds = N > 1 ? dst->nb[1] / sizeof(float) : 0;
    cudaStream_t stream = ctx.stream();
#define F32MV(NT_, KS_) gcn_f32_mv<NT_, KS_><<<(unsigned) ((M + 4/(KS_) - 1)/(4/(KS_))), 256, 0, stream>>>( \
        (const float *) src0->data, (const float *) src1->data, (float *) dst->data, (int) K, (int) M, ws, ys, ds)
#define F32MV_KS(NT_) switch (ks) { case 4: F32MV(NT_, 4); break; case 2: F32MV(NT_, 2); break; default: F32MV(NT_, 1); break; }
    switch (N) {
        case 1:  F32MV_KS(1); break;
        case 2:  F32MV_KS(2); break;
        case 3:  F32MV_KS(3); break;
        default: F32MV_KS(4); break;
    }
#undef F32MV_KS
#undef F32MV
    CUDA_CHECK(cudaGetLastError());
    return true;
}


// ---- router matvec + expert selection in one launch (GGML_CUDA_ROUTER_TOPK=1), one token ----
// The router rows as in gcn_f32_mv; the block that finishes last (a device-global counter, reset by that block, so graph
// replays need no host state) runs the selection of topk_moe_sorted_gcn on the logits, which are still in L2. The selection
// is bit-identical to topk_moe_sorted_gcn: the same softmax, the same sums in the same order (cross-lane shuffles in place of
// shared memory), the same ranking and tie rule, the same renormalization.
__device__ unsigned int g_router_topk_cnt = 0;

template <int width> static __device__ __forceinline__ float rt_wmax(float x) {
#pragma unroll
    for (int o = width/2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor(x, o, width));
    return x;
}
template <int width> static __device__ __forceinline__ float rt_wsum(float x) {
#pragma unroll
    for (int o = width/2; o > 0; o >>= 1) x += __shfl_xor(x, o, width);
    return x;
}
template <int ctrl, int row_mask = 0xF> static __device__ __forceinline__ uint32_t rt_dpp(uint32_t v) {
    return (uint32_t) __builtin_amdgcn_update_dpp((int) v, (int) v, ctrl, row_mask, 0xF, false);
}
template <bool MAX> static __device__ __forceinline__ uint32_t rt_wred(uint32_t v) {
    const auto op = [](uint32_t a, uint32_t b) { return MAX ? max(a, b) : min(a, b); };
    v = op(v, rt_dpp<0xB1>(v)); v = op(v, rt_dpp<0x4E>(v)); v = op(v, rt_dpp<0x141>(v)); v = op(v, rt_dpp<0x140>(v));
    v = op(v, rt_dpp<0x142, 0xA>(v)); v = op(v, rt_dpp<0x143, 0xC>(v));
    return (uint32_t) __builtin_amdgcn_readlane((int) v, 63);
}

// H: the router weight as f16 (GGML_CUDA_ROUTER_F16, a cached copy), half the bytes of the f32 stream
template <int KS, int NE, bool H = false>
__launch_bounds__(256)
static __global__ void gcn_f32_mv_topk(const void * __restrict__ Wv, const float * __restrict__ y, float * __restrict__ logits,
        float * __restrict__ weights, int32_t * __restrict__ ids, const int K, const int M, const int64_t w_stride,
        const int n_expert_used, const float clamp_val, const float scale_val, const bool with_norm) {
    __shared__ float red[KS > 1 ? 4 : 1];
    __shared__ bool last;
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const int ks   = wave % KS;
    const int row  = blockIdx.x*(4/KS) + wave / KS;
    const bool live = row < M;
    const int nc   = K / 4;
    const int ns   = (nc + 63) / 64;
    const int s_lo = ks*ns/KS;
    const int sn   = (ks + 1)*ns/KS - s_lo;
    const int rot  = sn > 0 ? row % sn : 0;
    const float4 * wr = (const float4 *) ((const float *) Wv + (int64_t) min(row, M - 1)*w_stride);
    const uint2  * wh = (const uint2  *) ((const half  *) Wv + (int64_t) min(row, M - 1)*w_stride);
    float acc = 0.0f;
    if (live) {
#pragma unroll 4
        for (int s0 = 0; s0 < sn; ++s0) {
            const int c = (s_lo + (s0 + rot < sn ? s0 + rot : s0 + rot - sn))*64 + lane;
            if (c >= nc) {
                continue;
            }
            float4 q;
            if constexpr (H) {
                const uint2 b = wh[c];
                const float2 lo = __half22float2(*(const half2 *) &b.x), hi = __half22float2(*(const half2 *) &b.y);
                q = make_float4(lo.x, lo.y, hi.x, hi.y);
            } else {
                q = wr[c];
            }
            const float4 a = *(const float4 *) (y + 4*c);
            acc = fmaf(q.x, a.x, acc);
            acc = fmaf(q.y, a.y, acc);
            acc = fmaf(q.z, a.z, acc);
            acc = fmaf(q.w, a.w, acc);
        }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 64);
    }
    if constexpr (KS == 1) {
        if (lane == 0 && live) {
            logits[row] = acc;
        }
    } else {
        if (lane == 0) {
            red[wave] = acc;
        }
        __syncthreads();
        if (ks == 0 && lane == 0 && live) {
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < KS; ++k) {
                v += red[wave + k];
            }
            logits[row] = v;
        }
    }
    // the last block to finish selects the experts
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(&g_router_topk_cnt, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || wave != 0) {
        return;
    }
    __threadfence();
    constexpr int NL = 32, J = NE/64;
    float v[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        v[j] = __builtin_nontemporal_load(logits + lane + 64*j);
    }
    float m = v[0];
#pragma unroll
    for (int j = 1; j < J; ++j) {
        m = fmaxf(m, v[j]);
    }
    m = rt_wmax<64>(m);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        v[j] = expf(v[j] - m);
    }
    // reference order: lane L < 32 sums experts L + 32 i in order; expert L + 64 j is v[j] of lane L, L + 32 + 64 j of lane L + 32
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float hi = __shfl(v[j], (lane + 32) & 63, 64);
        s += v[j];
        s += hi;
    }
    s = rt_wsum<NL>(s);
    const float inv_sum = 1.0f / __shfl(s, 0, 64);
    uint32_t key[J];
    int      ex[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        float p = v[j] * inv_sum;
        if (__isnanf(p)) {
            p = -FLT_MAX;
        }
        const uint32_t u = __float_as_uint(p);
        key[j] = u & 0x80000000u ? ~u : u | 0x80000000u;
        ex[j]  = lane + 64*j;
    }
#pragma unroll
    for (int pass = 0; pass < J; ++pass) {
#pragma unroll
        for (int j = pass & 1; j + 1 < J; j += 2) {
            if (key[j + 1] > key[j]) {
                const uint32_t tk = key[j]; key[j] = key[j + 1]; key[j + 1] = tk;
                const int      te = ex[j];  ex[j]  = ex[j + 1];  ex[j + 1]  = te;
            }
        }
    }
    float my_p = 0.0f;
    int   my_e = 0;
    for (int r = 0; r < n_expert_used; ++r) {
        const uint32_t mk = rt_wred<true>(key[0]);
        const uint64_t tied = __ballot(key[0] == mk);
        int win;
        if (__popcll(tied) == 1) {
            win = __ffsll((unsigned long long) tied) - 1;
        } else {
            const uint32_t me = rt_wred<false>(key[0] == mk ? (uint32_t) ex[0] : 0xFFFFFFFFu);
            win = __ffsll((unsigned long long) __ballot(key[0] == mk && (uint32_t) ex[0] == me)) - 1;
        }
        const int e = __builtin_amdgcn_readlane(ex[0], win);
        if (lane == r) {
            my_p = __uint_as_float(mk & 0x80000000u ? mk & 0x7FFFFFFFu : ~mk);
            my_e = e;
        }
        if (lane == win) {
#pragma unroll
            for (int j = 0; j + 1 < J; ++j) {
                key[j] = key[j + 1];
                ex[j]  = ex[j + 1];
            }
            key[J - 1] = 0;
            ex[J - 1]  = 0x7FFFFFFF;
        }
    }
    if (lane < n_expert_used) {
        ids[lane] = my_e;
    }
    float inv = 1.0f;
    if (with_norm) {
        // reference: lane L < 32 sums the picks q (in q order) whose expert % 32 == L, then a 32-lane butterfly
        float sn = 0.0f;
        for (int q = 0; q < n_expert_used; ++q) {
            const float p = __shfl(my_p, q, 64);
            const int   e = __builtin_amdgcn_readlane(my_e, q);
            if (e % NL == lane) {
                sn += p;
            }
        }
        sn = rt_wsum<NL>(sn);
        inv = 1.0f / fmaxf(__shfl(sn, 0, 64), clamp_val);
    }
    if (lane < n_expert_used) {
        weights[lane] = (with_norm ? my_p*inv : my_p) * scale_val;
    }
    if (lane == 0) {
        g_router_topk_cnt = 0;
    }
}

static __global__ void router_f32_to_f16(const float * __restrict__ x, half * __restrict__ y, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*256 + threadIdx.x;
    if (i < n) {
        y[i] = __float2half(x[i]);
    }
}

// GGML_CUDA_ROUTER_F16=1: an f16 copy of each router weight, made once per device outside graph capture (until then the
// f32 weight is read). Keyed by the weight's address and size; weights are write-once, the copies live for the process.
static const half * router_f16_copy(const ggml_tensor * w, const int device, cudaStream_t stream) {
    static std::mutex mtx;
    static std::unordered_map<std::string, half *> cache;
    const std::string key = std::to_string(device) + ":" + std::to_string((uintptr_t) w->data) + ":" + std::to_string(ggml_nelements(w));
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    CUDA_CHECK(hipStreamIsCapturing(stream, &st));
    if (st != hipStreamCaptureStatusNone) {
        return nullptr;
    }
#else
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
    if (st != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
#endif
    const int64_t n = ggml_nelements(w);
    half * h = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &h, n*sizeof(half)));
    router_f32_to_f16<<<(unsigned) ((n + 255)/256), 256, 0, stream>>>((const float *) w->data, h, n);
    CUDA_CHECK(cudaGetLastError());
    cache[key] = h;
    return h;
}

bool ggml_cuda_gcn_f32_mv_topk(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * logits,
        ggml_tensor * weights, ggml_tensor * ids, const float clamp_val, const float scale_val, const bool with_norm) {
    static const bool env = she_fuse_env("GGML_CUDA_ROUTER_TOPK", 0) != 0;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int n_used = (int) weights->ne[1];
    if (!env || !GGML_CUDA_CC_IS_GCN(cc) || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32 ||
            ggml_nrows(src1) != 1 || (M != 128 && M != 256 && M != 512) || K % 4 != 0 || K < 1024 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src0->nb[0] != sizeof(float) || src0->nb[1] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0 ||
            src1->nb[0] != sizeof(float) || ((uintptr_t) src1->data) % 16 != 0 || !ggml_is_contiguous(logits) || ggml_nelements(logits) != M ||
            weights->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || n_used < 1 || n_used > 64 || ggml_nelements(weights) != n_used || ids->ne[0] != n_used || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    static const int env_ks = she_fuse_env("GGML_CUDA_SHE_FUSE_KS", 0);
    const int ks = env_ks ? env_ks : 4;
    const int64_t ws = src0->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();
    static const bool f16 = she_fuse_env("GGML_CUDA_ROUTER_F16", 0) != 0;
    const half * wh = f16 && ggml_is_contiguous(src0) ? router_f16_copy(src0, ctx.device, stream) : nullptr;
    if (wh) {
#define RTH(KS_, NE_) gcn_f32_mv_topk<KS_, NE_, true><<<(unsigned) ((M + 4/(KS_) - 1)/(4/(KS_))), 256, 0, stream>>>((const void *) wh, \
        (const float *) src1->data, (float *) logits->data, (float *) weights->data, (int32_t *) ids->data, (int) K, (int) M, (int64_t) K, n_used, \
        clamp_val, scale_val, with_norm)
#define RTH_NE(KS_) switch (M) { case 128: RTH(KS_, 128); break; case 256: RTH(KS_, 256); break; default: RTH(KS_, 512); break; }
        switch (ks) { case 4: RTH_NE(4); break; case 2: RTH_NE(2); break; default: RTH_NE(1); break; }
#undef RTH_NE
#undef RTH
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#define RT(KS_, NE_) gcn_f32_mv_topk<KS_, NE_><<<(unsigned) ((M + 4/(KS_) - 1)/(4/(KS_))), 256, 0, stream>>>((const void *) src0->data, \
        (const float *) src1->data, (float *) logits->data, (float *) weights->data, (int32_t *) ids->data, (int) K, (int) M, ws, n_used, \
        clamp_val, scale_val, with_norm)
#define RT_NE(KS_) switch (M) { case 128: RT(KS_, 128); break; case 256: RT(KS_, 256); break; default: RT(KS_, 512); break; }
    switch (ks) { case 4: RT_NE(4); break; case 2: RT_NE(2); break; default: RT_NE(1); break; }
#undef RT_NE
#undef RT
    CUDA_CHECK(cudaGetLastError());
    return true;
}
