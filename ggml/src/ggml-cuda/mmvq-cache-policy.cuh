#pragma once
// wave-2 lane A: cache-policy load bits for WEIGHT loads (MMVQ + q8_repack paths).
//
// GGML_CUDA_MMVQ_CACHEPOLICY, resolved once per process at backend init (GGML_LOG
// banner there) and pushed to g_mmvq_cp_mode before any graph capture:
//   0/unset   = OFF: stock cached loads (bit- and perf-neutral control)
//   1         = NT: __builtin_nontemporal_load on weight 32-bit lanes (tree
//               idiom: tp-allreduce.cu peer reads). A cache hint: value-neutral.
//   2         = cached: explicit cached loads through the same wrapper. The
//               SLC-only bit is NOT exposed by this toolchain (no SLC load
//               builtin; inline-asm global_load_dword/flat_load slc variants
//               fail to assemble on clang gfx906, probed 2026-12-08), so arm 2
//               is a cached control arm expected bit+perf neutral vs arm 0.
//
// Scope: WEIGHT loads only, and only where the two wave-2 eval models land:
//   - MMVQ iq4_xs template qs lanes (vecdotq.cuh vec_dot_iq4_xs_q8_1)
//   - q8_repack u4 path: rp_ldcs_u4 chokepoint -> all rp_traits load_w/
//     load_w_raw call sites + gcn-u4-gemm loaders
// Activations (q8_1 qs/ds), scale planes, other quant templates, the raw-load
// Q8_0-repack mat-vec kernels, and LDS shared-memory reads are untouched.
// All modes return identical values - the bit-identity probe must pass on
// every arm; divergence = correctness bug.

#include "common.cuh"

#if defined(GGML_USE_HIP)
#define GGML_CUDA_CP_MEMCPY_TO_SYMBOL hipMemcpyToSymbol
#else
#define GGML_CUDA_CP_MEMCPY_TO_SYMBOL cudaMemcpyToSymbol
#endif

// Defined in ggml-cuda.cu (single TU); uploaded per device at backend init.
extern __device__ int g_mmvq_cp_mode;

// Policy-gated scalar weight load: mode 1 = non-temporal, modes 0/2 = stock cached.
template <typename T>
static __device__ __forceinline__ T mmvq_cp_load(const T * __restrict__ p) {
#if defined(GGML_USE_HIP)
    if (g_mmvq_cp_mode == 1) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}

// Policy-gated 16 B weight load (uint4 = 4 x 32-bit lanes): mode 1 = four NT
// dword loads reassembled; modes 0/2 = the stock cached uint4 load.
static __device__ __forceinline__ uint4 mmvq_cp_load_u4(const uint4 * __restrict__ p) {
#if defined(GGML_USE_HIP)
    if (g_mmvq_cp_mode == 1) {
        uint4 r;
        r.x = __builtin_nontemporal_load(&p->x);
        r.y = __builtin_nontemporal_load(&p->y);
        r.z = __builtin_nontemporal_load(&p->z);
        r.w = __builtin_nontemporal_load(&p->w);
        return r;
    }
#endif
    return *p;
}
