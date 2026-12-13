#include "add-norm-q8.cuh"

// NT threads per row (1024 when the row is a multiple of it: 5 values per thread on a 5120 row), V values per thread;
// value i lives in thread i % NT, slot i / NT, so the 32 values of a q8_1 block are 32 consecutive lanes of one wave.
// Every global load (a, b and the norm weight) is issued in the first loop: the second loop, behind the per-block
// quantize reductions, touches no global memory (with the weight loaded there each slot waited for memory: 32 us/row).
template <int NT, int V>
__launch_bounds__(NT)
static __global__ void add_norm_q8(
        const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ w,
        float * __restrict__ s, float * __restrict__ y, block_q8_1 * __restrict__ q, const int ncols, const float eps,
        const int64_t sa, const int64_t sb, const int64_t ss, const int64_t sy) {
    __shared__ float red[NT/32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    a += row*sa;
    b += row*sb;
    s += row*ss;
    y += row*sy;

    float v[V], wv[V];
    float ssq = 0.0f;
#pragma unroll
    for (int k = 0; k < V; ++k) {
        const int i = tid + k*NT;
        v[k]  = a[i] + b[i];
        wv[k] = w[i];
    }
#pragma unroll
    for (int k = 0; k < V; ++k) {
        s[tid + k*NT] = v[k];
        ssq += v[k]*v[k];
    }
    ssq = warp_reduce_sum<32>(ssq);
    if (tid % 32 == 0) {
        red[tid/32] = ssq;
    }
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int j = 0; j < NT/32; ++j) {
        tot += red[j];
    }
    const float scale = rsqrtf(tot/ncols + eps);

    block_q8_1 * qr = q ? q + (int64_t) row*(ncols/QK8_1) : nullptr;
#pragma unroll
    for (int k = 0; k < V; ++k) {
        const int i = tid + k*NT;
        const float o = scale*v[k]*wv[k];
        y[i] = o;
        if (qr) {
            // quantize_q8_1's rounding: d = amax/127, q = round(x/d), ds = (d, sum of x)
            const float amax = warp_reduce_max<32>(fabsf(o));
            const float sum  = warp_reduce_sum<32>(o);
            const float d    = amax / 127.0f;
            block_q8_1 * qb = qr + i/QK8_1;
            qb->qs[i % QK8_1] = amax == 0.0f ? 0 : (int8_t) roundf(o / d);
            if (i % QK8_1 == 0) {
                qb->ds = make_half2(d, sum);
            }
        }
    }
}

// exactly the instantiated widths below: 1024-thread rows of 1..8 x 1024, else 256-thread rows of these multiples of 256
static bool add_norm_q8_width_ok(const int64_t ncols) {
    if (ncols % 1024 == 0) {
        return ncols >= 1024 && ncols <= 8*1024;
    }
    if (ncols % 256 != 0) {
        return false;
    }
    switch (ncols / 256) {
        case 1: case 2: case 3: case 5: case 6: case 7: case 9: case 10: case 11: return true;
        default: return false;
    }
}

bool ggml_cuda_add_norm_q8_supported(const ggml_tensor * add, const ggml_tensor * norm, const ggml_tensor * mul) {
    const ggml_tensor * a = add->src[0], * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const int64_t ncols = add->ne[0];
    const auto f32row = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == ncols && ggml_is_matrix(t) &&
            t->nb[1] % sizeof(float) == 0;
    };
    return norm->src[0] == add && (mul->src[0] == norm || mul->src[1] == norm) &&
        f32row(a) && f32row(b) && f32row(add) && f32row(norm) && f32row(mul) && ggml_are_same_shape(a, b) &&
        ggml_are_same_shape(add, mul) && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == ncols &&
        add_norm_q8_width_ok(ncols) && ggml_nrows(add) <= 8;
}

void ggml_cuda_add_norm_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * add, const ggml_tensor * norm, const ggml_tensor * mul,
                           void * q8_1) {
    const ggml_tensor * a = add->src[0], * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    const int ncols = (int) add->ne[0];
    const unsigned nr = (unsigned) ggml_nrows(add);
    cudaStream_t st = ctx.stream();
#define ANQ_ARGS (const float *) a->data, (const float *) b->data, (const float *) w->data, (float *) add->data, (float *) mul->data, \
        (block_q8_1 *) q8_1, ncols, eps, a->nb[1]/sizeof(float), b->nb[1]/sizeof(float), add->nb[1]/sizeof(float), mul->nb[1]/sizeof(float)
    if (ncols % 1024 == 0) {
        switch (ncols / 1024) {
            case 1:  add_norm_q8<1024, 1><<<nr, 1024, 0, st>>>(ANQ_ARGS); break;
            case 2:  add_norm_q8<1024, 2><<<nr, 1024, 0, st>>>(ANQ_ARGS); break;
            case 3:  add_norm_q8<1024, 3><<<nr, 1024, 0, st>>>(ANQ_ARGS); break;
            case 4:  add_norm_q8<1024, 4><<<nr, 1024, 0, st>>>(ANQ_ARGS); break;
            case 5:  add_norm_q8<1024, 5><<<nr, 1024, 0, st>>>(ANQ_ARGS); break;
            case 6:  add_norm_q8<1024, 6><<<nr, 1024, 0, st>>>(ANQ_ARGS); break;
            case 7:  add_norm_q8<1024, 7><<<nr, 1024, 0, st>>>(ANQ_ARGS); break;
            default: add_norm_q8<1024, 8><<<nr, 1024, 0, st>>>(ANQ_ARGS); break;
        }
    } else {
        // 256-thread rows, the widths add_norm_q8_width_ok admits
        switch (ncols / 256) {
            case 2:  add_norm_q8<256, 2><<<nr, 256, 0, st>>>(ANQ_ARGS); break;
            case 3:  add_norm_q8<256, 3><<<nr, 256, 0, st>>>(ANQ_ARGS); break;
            case 5:  add_norm_q8<256, 5><<<nr, 256, 0, st>>>(ANQ_ARGS); break;
            case 6:  add_norm_q8<256, 6><<<nr, 256, 0, st>>>(ANQ_ARGS); break;
            case 7:  add_norm_q8<256, 7><<<nr, 256, 0, st>>>(ANQ_ARGS); break;
            case 9:  add_norm_q8<256, 9><<<nr, 256, 0, st>>>(ANQ_ARGS); break;
            case 10: add_norm_q8<256, 10><<<nr, 256, 0, st>>>(ANQ_ARGS); break;
            case 11: add_norm_q8<256, 11><<<nr, 256, 0, st>>>(ANQ_ARGS); break;
            case 1:  add_norm_q8<256, 1><<<nr, 256, 0, st>>>(ANQ_ARGS); break;
            default: GGML_ABORT("add_norm_q8: width %d not admitted", ncols);
        }
    }
#undef ANQ_ARGS
    CUDA_CHECK(cudaGetLastError());
}
