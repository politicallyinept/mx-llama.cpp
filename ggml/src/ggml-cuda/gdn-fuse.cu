#include "gdn-fuse.cuh"

#include "ggml-impl.h"

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>

// Ported from CV (castagna-veloce) hc-dec.cu:234-330 @3483d46. Env gate inverted vs CV:
// GGML_CUDA_GDN_AB_DEC defaults to 0 (OFF) here; CV defaults it ON. Set =1 to enable.

static int gdn_fuse_env(const char * name, int dflt) {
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

// GDN gate inputs at decode: MUL_MAT(alpha) -> RESHAPE -> ADD(dt) -> SOFTPLUS -> MUL(A) and MUL_MAT(beta) -> RESHAPE ->
// SIGMOID share the activation: one wave per output row (alpha rows first, then beta rows), f32 weights
template <int NT>
__launch_bounds__(256)
static __global__ void gdn_ab_dec(
        const float * __restrict__ x, const float * __restrict__ wa, const float * __restrict__ wb, const float * __restrict__ dt,
        const float * __restrict__ A, float * __restrict__ gate, float * __restrict__ beta, const int K, const int H,
        const int64_t x_st, const int64_t wa_s, const int64_t wb_s, const int64_t g_st, const int64_t b_st) {
    const int r    = blockIdx.x*4 + threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    if (r >= 2*H) {
        return;
    }
    const bool is_b = r >= H;
    const int  h    = is_b ? r - H : r;
    const float4 * w4 = (const float4 *) (is_b ? wb + h*wb_s : wa + h*wa_s);
    float acc[NT] = {0.0f};
    for (int k = lane; k < K/4; k += 64) {
        const float4 w = w4[k];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 v = ((const float4 *) (x + t*x_st))[k];
            acc[t] += w.x*v.x + w.y*v.y + w.z*v.z + w.w*v.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            acc[t] += __shfl_xor(acc[t], off, 64);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (is_b) {
                beta[h + t*b_st] = 1.0f/(1.0f + expf(-acc[t]));
            } else {
                const float v  = acc[t] + dt[h];
                const float sp = v > 20.0f ? v : logf(1.0f + expf(v)); // as ggml softplus
                gate[h + t*g_st] = sp*A[h];
            }
        }
    }
}

// nodes: mm_a, (reshape), add, softplus, mul, (reshape), mm_b, (reshape), sigmoid
bool ggml_cuda_gdn_ab_dec_supported(int cc, const ggml_tensor * mm_a, const ggml_tensor * add, const ggml_tensor * sp,
                                    const ggml_tensor * mul, const ggml_tensor * mm_b, const ggml_tensor * sig) {
    static const int enabled = gdn_fuse_env("GGML_CUDA_GDN_AB_DEC", 0);
    if (!enabled || !GGML_CUDA_CC_IS_GCN(cc)) {
        return false;
    }
    const ggml_tensor * x  = mm_a->src[1];
    const ggml_tensor * wa = mm_a->src[0];
    const ggml_tensor * wb = mm_b->src[0];
    const ggml_tensor * dt = add->src[1];
    const ggml_tensor * A  = mul->src[0] == sp ? mul->src[1] : mul->src[0];
    const int64_t nt = x->ne[1];
    return mm_b->src[1] == x && x->type == GGML_TYPE_F32 && wa->type == GGML_TYPE_F32 && wb->type == GGML_TYPE_F32 &&
        nt >= 1 && nt <= 4 && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) && x->ne[0] % 4 == 0 &&
        (x->nb[1] % 16) == 0 && ((uintptr_t) x->data) % 16 == 0 &&
        ggml_is_contiguous(wa) && ggml_is_contiguous(wb) && ggml_are_same_shape(wa, wb) && wa->ne[0] == x->ne[0] &&
        wa->ne[2] == 1 && ((uintptr_t) wa->data) % 16 == 0 && ((uintptr_t) wb->data) % 16 == 0 &&
        add->src[0]->view_src == mm_a && ggml_is_contiguous(add) && ggml_is_contiguous(mm_a) &&
        dt->type == GGML_TYPE_F32 && ggml_nelements(dt) == wa->ne[1] && ggml_is_contiguous(dt) &&
        sp->src[0] == add && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS &&
        (mul->src[0] == sp || mul->src[1] == sp) && A->type == GGML_TYPE_F32 && ggml_nelements(A) == wa->ne[1] &&
        ggml_is_contiguous(A) && ggml_is_contiguous(mul) && ggml_nelements(mul) == wa->ne[1]*nt &&
        ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && sig->src[0]->view_src == mm_b && ggml_is_contiguous(mm_b) &&
        ggml_is_contiguous(sig) && ggml_nelements(sig) == wa->ne[1]*nt && mul->type == GGML_TYPE_F32 && sig->type == GGML_TYPE_F32;
}

void ggml_cuda_gdn_ab_dec(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_a, const ggml_tensor * add, const ggml_tensor * mm_b,
                          ggml_tensor * gate, ggml_tensor * sig) {
    const ggml_tensor * x  = mm_a->src[1];
    const ggml_tensor * wa = mm_a->src[0];
    const ggml_tensor * wb = mm_b->src[0];
    const ggml_tensor * sp = gate->src[0]->op == GGML_OP_UNARY ? gate->src[0] : gate->src[1];
    const ggml_tensor * A  = gate->src[0] == sp ? gate->src[1] : gate->src[0];
    const int K = (int) x->ne[0], H = (int) wa->ne[1], nt = (int) x->ne[1];
    const dim3 grid((2*H + 3)/4);
    cudaStream_t stream = ctx.stream();
#define GDN_AB(NT) gdn_ab_dec<NT><<<grid, 256, 0, stream>>>((const float *) x->data, (const float *) wa->data, (const float *) wb->data, \
        (const float *) add->src[1]->data, (const float *) A->data, (float *) gate->data, (float *) sig->data, K, H, \
        x->nb[1]/sizeof(float), wa->nb[1]/sizeof(float), wb->nb[1]/sizeof(float), H, H)
    switch (nt) {
        case 1:  GDN_AB(1); break;
        case 2:  GDN_AB(2); break;
        case 3:  GDN_AB(3); break;
        default: GDN_AB(4); break;
    }
#undef GDN_AB
    CUDA_CHECK(cudaGetLastError());
}

// ---- decode convolution chain, see gdn-fuse.cuh ----
static __global__ void gdn_conv_dec(
        const float * __restrict__ st, const float * __restrict__ x, const float * __restrict__ w, float * st_out, float * __restrict__ silu,
        float * __restrict__ q, float * __restrict__ k, const int C, const int nq, const int nk,
        const float eps_q, const float eps_k, const float sc_q, const float sc_k) {
    __shared__ float red[2];
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % 64;
    const int c    = h*128 + tid;
    const float  x3 = x[c];
    const float4 wc = ((const float4 *) w)[c];
    const float  s0 = st[3*c + 0];
    const float  s1 = st[3*c + 1];
    const float  s2 = st[3*c + 2];
    float v = 0.0f;
    v += s0*wc.x;
    v += s1*wc.y;
    v += s2*wc.z;
    v += x3*wc.w;
    v = v / (1.0f + expf(-v));
    st_out[3*c + 0] = s1;
    st_out[3*c + 1] = s2;
    st_out[3*c + 2] = x3;
    silu[c] = v;
    if (h >= nq + nk) {
        return;
    }
    float ss = v*v;
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off, 64);
    }
    if (lane == 0) {
        red[tid / 64] = ss;
    }
    __syncthreads();
    const bool is_k = h >= nq;
    const float r = rsqrtf((red[0] + red[1])/128 + (is_k ? eps_k : eps_q)) * (is_k ? sc_k : sc_q);
    (is_k ? k + (c - 128*nq) : q + c)[0] = v*r;
}

bool ggml_cuda_gdn_conv_dec_find(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_dec_match & m) {
    static const int enabled = gdn_fuse_env("GGML_CUDA_GDN_CONV_DEC", 0);
    const ggml_tensor * cat = cgraph->nodes[i];
    if (!enabled || cat->op != GGML_OP_CONCAT || cat->ne[0] != 4 || cat->ne[2] != 1 || cat->ne[3] != 1 || ggml_get_op_params_i32(cat, 0) != 0) {
        return false;
    }
    m = {};
    m.cat = cat;
    m.x   = cat->src[1];
    int nn = 0;
    const int end = std::min(cgraph->n_nodes, i + 36);
    for (int j = i + 1; j < end; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_nelements(n) == 0) {
            continue; // the empty state gathers of a single sequence
        }
        switch (n->op) {
            case GGML_OP_VIEW: case GGML_OP_RESHAPE: case GGML_OP_TRANSPOSE: case GGML_OP_PERMUTE: case GGML_OP_NONE:
                continue;
            case GGML_OP_CPY:
                if (m.store || n->src[0]->view_src != cat) { return false; }
                m.store = n;
                break;
            case GGML_OP_SSM_CONV:
                if (m.conv || n->src[0] != cat) { return false; }
                m.conv = n;
                break;
            case GGML_OP_UNARY:
                if (!m.conv || m.silu || n->src[0] != m.conv || ggml_get_unary_op(n) != GGML_UNARY_OP_SILU) { return false; }
                m.silu = n;
                break;
            case GGML_OP_RMS_NORM:
                if (!m.silu || m.norm[nn] || n->src[0]->view_src != m.silu) { return false; }
                m.norm[nn] = n;
                break;
            case GGML_OP_SCALE:
                if (!m.norm[nn] || n->src[0] != m.norm[nn] || ggml_get_op_params_f32(n, 1) != 0.0f) { return false; }
                m.out[nn++] = n;
                break;
            default:
                return false;
        }
        if (nn == 2) {
            m.last = j;
            break;
        }
    }
    if (nn != 2 || !m.store) {
        return false;
    }
    // what the kernel does not write must have no other reader
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (j > m.last && n->view_src && (n->view_src == cat || n->view_src == m.norm[0] || n->view_src == m.norm[1])) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * t = n->src[s];
            if (t == nullptr) {
                continue;
            }
            if (((t == cat || t->view_src == cat) && j > m.last) || (t == m.conv && n != m.silu) || (t->view_src == m.conv && t != m.silu) ||
                    (t == m.norm[0] && n != m.out[0]) || (t == m.norm[1] && n != m.out[1])) {
                return false;
            }
        }
    }
    return !(m.conv->flags & GGML_TENSOR_FLAG_OUTPUT) && !(cat->flags & GGML_TENSOR_FLAG_OUTPUT);
}

bool ggml_cuda_gdn_conv_dec_supported(int cc, const ggml_cuda_gdn_conv_dec_match & m) {
    if (!GGML_CUDA_CC_IS_GCN(cc)) {
        return false;
    }
    const int64_t C = m.cat->ne[1];
    const ggml_tensor * st = m.cat->src[0], * w = m.conv->src[1], * x = m.x;
    const ggml_tensor * sv = m.store->src[0], * sd = m.store->src[1];
    const auto f32 = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32; };
    if (C % 128 != 0 || !f32(m.cat) || !f32(st) || !f32(x) || !f32(w) || !f32(sd) || !f32(m.silu) || !f32(m.out[0]) || !f32(m.out[1]) ||
            st->ne[0] != 3 || st->ne[1] != C || st->ne[2] != 1 || !ggml_is_contiguous(st) ||
            x->ne[0] != 1 || x->ne[1] != C || x->nb[1] != sizeof(float) || x->ne[2] != 1 ||
            w->ne[0] != 4 || w->ne[1] != C || !ggml_is_contiguous(w) || ((uintptr_t) w->data) % 16 != 0 ||
            sv->ne[0] != 3 || sv->ne[1] != C || sv->view_offs - m.cat->view_offs != sizeof(float) || sv->nb[1] != m.cat->nb[1] ||
            ggml_nelements(sd) != 3*C || !ggml_is_contiguous(sd) || ggml_nelements(m.silu) != C || !ggml_is_contiguous(m.silu) ||
            m.conv->ne[0] != C) {
        return false;
    }
    size_t offs = 0;
    for (int n = 0; n < 2; ++n) {
        const ggml_tensor * v = m.norm[n]->src[0];
        if (v->ne[0] != 128 || v->nb[0] != sizeof(float) || (v->ne[1] > 1 && v->nb[1] != 128*sizeof(float)) || v->ne[2] != 1 || v->ne[3] != 1 ||
                (const char *) v->data != (const char *) m.silu->data + offs || !ggml_is_contiguous(m.out[n])) {
            return false;
        }
        offs += v->ne[1]*128*sizeof(float);
    }
    if (offs > C*sizeof(float)) {
        return false;
    }
    const auto overlap = [](const void * a, size_t na, const void * b, size_t nb) {
        return (const char *) a < (const char *) b + nb && (const char *) b < (const char *) a + na;
    };
    const size_t nc = C*sizeof(float);
    const ggml_tensor * outs[3] = { m.silu, m.out[0], m.out[1] };
    for (int a = 0; a < 3; ++a) {
        const size_t na = ggml_nbytes(outs[a]);
        if (overlap(outs[a]->data, na, x->data, nc) || overlap(outs[a]->data, na, st->data, 3*nc) || overlap(outs[a]->data, na, sd->data, 3*nc)) {
            return false;
        }
        for (int b = 0; b < a; ++b) {
            if (overlap(outs[a]->data, na, outs[b]->data, ggml_nbytes(outs[b]))) {
                return false;
            }
        }
    }
    return sd->data == st->data || !overlap(sd->data, 3*nc, st->data, 3*nc);
}

void ggml_cuda_gdn_conv_dec(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_dec_match & m) {
    const int C = (int) m.cat->ne[1];
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(C/128, 1, 1), dim3(128, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(gdn_conv_dec, lp, (const float *) m.cat->src[0]->data, (const float *) m.x->data, (const float *) m.conv->src[1]->data,
        (float *) m.store->src[1]->data, (float *) m.silu->data, (float *) m.out[0]->data, (float *) m.out[1]->data, C,
        (int) m.norm[0]->src[0]->ne[1], (int) m.norm[1]->src[0]->ne[1], ggml_get_op_params_f32(m.norm[0], 0), ggml_get_op_params_f32(m.norm[1], 0),
        ggml_get_op_params_f32(m.out[0], 0), ggml_get_op_params_f32(m.out[1], 0));
}
