#include "mmvq-q8nc.cuh"
#include "unary.cuh"

// a canonical q8_0 block (34 bytes, 2-byte aligned): its 32 quants as 8 dwords and its f16 scale, from aligned dword
// loads (the quants start 0 or 2 bytes into a dword)
static __device__ __forceinline__ float q8nc_ld(const char * blk, int * q) {
    const uintptr_t a  = (uintptr_t) (blk + 2);
    const int *     p  = (const int *) (a & ~(uintptr_t) 3);
    const unsigned  sh = (unsigned) (a & 3);
    int x[9];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = p[i];
    }
    x[8] = sh ? p[8] : 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = (int) __builtin_amdgcn_alignbyte(x[i + 1], x[i], sh);
    }
    const int dw = p[sh ? 0 : -1];
    const unsigned short d = sh ? (unsigned short) (dw & 0xFFFF) : (unsigned short) ((unsigned) dw >> 16);
    return __half2float(__ushort_as_half(d));
}

// R rows per block, 16 lanes per row; G: the fused gate (out = glu(gate row . y) * (up row . y))
template <int R, int NC, bool G>
__launch_bounds__(R * 16)
static __global__ void mmvq_q8nc(const char * __restrict__ x, const char * __restrict__ xg, const block_q8_1 * __restrict__ y,
                                 float * __restrict__ dst, const int nb, const int nrows, const int64_t sx, const int sy,
                                 const int sd, const ggml_glu_op glu_op) {
    extern __shared__ int q8nc_lds[];
    const int tid = threadIdx.x;
    // stage NC columns of nb q8_1 blocks (9 dwords each), column c at c*nb
    for (int c = 0; c < NC; ++c) {
        const int * src = (const int *) (y + (int64_t) c*sy);
        for (int i = tid; i < nb*9; i += R*16) {
            q8nc_lds[c*nb*9 + i] = src[i];
        }
    }
    __syncthreads();
    const block_q8_1 * ys = (const block_q8_1 *) q8nc_lds;
    const int lane = tid % 16;
    const int row  = blockIdx.x*R + tid/16;
    const int wrow = min(row, nrows - 1);
    const char * xr  = x + (int64_t) wrow*sx;
    const char * xgr = G ? xg + (int64_t) wrow*sx : nullptr;
    float acc[NC], accg[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
        accg[c] = 0.0f;
    }
    for (int b = lane; b < nb; b += 16) {
        int q[8], qg[8];
        const float d  = q8nc_ld(xr + sizeof(block_q8_0)*b, q);
        float dg = 0.0f;
        if constexpr (G) {
            dg = q8nc_ld(xgr + sizeof(block_q8_0)*b, qg);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1 * yb = ys + c*nb + b;
            const int * u = (const int *) yb->qs;
            const float dy = __low2float(yb->ds);
            int s = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s = ggml_cuda_dp4a(q[i], u[i], s);
            }
            acc[c] += d*dy*(float) s;
            if constexpr (G) {
                int sg = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sg = ggml_cuda_dp4a(qg[i], u[i], sg);
                }
                accg[c] += dg*dy*(float) sg;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc[c] += __shfl_xor(acc[c], off, 16);
            if constexpr (G) {
                accg[c] += __shfl_xor(accg[c], off, 16);
            }
        }
        if (lane == 0 && row < nrows) {
            float out = acc[c];
            if constexpr (G) {
                out *= glu_op == GGML_GLU_OP_GEGLU ? ggml_cuda_op_gelu_single(accg[c]) : ggml_cuda_op_silu_single(accg[c]);
            }
            dst[(int64_t) c*sd + row] = out;
        }
    }
}

bool ggml_cuda_mmvq_q8nc(const void * vx, const void * vy, float * dst, const void * vgate, ggml_glu_op glu_op,
                         int ncols_x, int nrows_x, int ncols_dst, int stride_row_x, int stride_col_y, int stride_col_dst,
                         cudaStream_t stream) {
    // default off: on Qwen3.8-27B Q8_0 MTP it was no faster than the stock mmvq (the 8704 x 5120 gate/up at 3 columns took
    // 131 us, ~360 GB/s: canonical 34-byte blocks are only 2-byte aligned) and decode at 2K went 54.5 -> 53.0
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVQ_Q8NC"); return e != nullptr && atoi(e) != 0; }();
    const int device = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[device].cc;
    const int nsm = ggml_cuda_info().devices[device].nsm;
    const int nb  = ncols_x / QK8_0;
    const size_t shm = (size_t) ncols_dst * nb * sizeof(block_q8_1);
    const bool rows64 = (nrows_x + 63) / 64 >= 2*nsm, rows32 = (nrows_x + 31) / 32 >= 2*nsm;
    if (!on || !GGML_CUDA_CC_IS_GCN(cc) || ncols_dst < 2 || ncols_dst > 4 || nb < 4*32 || shm > 48*1024 || !(rows64 || rows32) ||
            (vgate && glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU)) {
        return false;
    }
    const char * x  = (const char *) vx;
    const char * xg = (const char *) vgate;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int64_t sx = (int64_t) stride_row_x * sizeof(block_q8_0);
#define Q8NC(R, NC, G) mmvq_q8nc<R, NC, G><<<dim3((nrows_x + R - 1)/R), R*16, shm, stream>>>(x, xg, y, dst, nb, nrows_x, sx, stride_col_y, \
        stride_col_dst, glu_op)
#define Q8NC_R(NC, G) if (rows64) { Q8NC(64, NC, G); } else { Q8NC(32, NC, G); }
#define Q8NC_W(G) switch (ncols_dst) { case 2: Q8NC_R(2, G); break; case 3: Q8NC_R(3, G); break; default: Q8NC_R(4, G); break; }
    if (vgate) { Q8NC_W(true) } else { Q8NC_W(false) }
#undef Q8NC_W
#undef Q8NC_R
#undef Q8NC
    CUDA_CHECK(cudaGetLastError());
    return true;
}
