#include "fattn-sparse-gcn.cuh"
#include "fattn-tile.cuh"
#include <vector>
#include <algorithm>

// Sparse decode / MTP-verify attention for GCN (up to 8 query tokens per sequence, F16 K/V). Ported 2026-12-17 from the
// castagna-veloce fork's fattn-sparse-gcn.cu (commit 3483d46, decode part only; workspace copy ext/castagna-veloce).
// GGML_CUDA_FA_SPARSE_GCN=1 enables it (default off here).
//
// A sparse-attention indexer (Qwen4's QSA) leaves ~2K of the context visible in the mask, but the dense attention kernels
// still stream all n_kv K/V rows at decode and verify widths (the prefill path, fattn-qsa-gcn.cu, needs >= 16 tokens).
//   1. compact: the columns visible to any query row -> an index list in column order (64-lane ballots into a bitmap,
//               the last block expands it: deterministic order)
//   2. gather : those K/V rows and every query row's mask values into a dense buffer of
//               n_pad = GGML_PAD(min(n_q*n_kv_max, n_kv), 256) rows (padding rows repeat column 0 under a -inf mask)
//   3. attend : the tile kernel on the gathered K/V, stopped at the padded union by the KV_max override
// Used when the graph gives the selection width (the flash attention op's n_kv_max hint) and the gathered rows are at
// most half of the KV length (or several query rows at >= 4K cells). CV (2 x 12 heads of 256, 33K cells): decode
// 222 -> 72 us per call, 4-token MTP verify 453 -> 210 us.

thread_local const int * ggml_cuda_fattn_kv_max_override = nullptr;

// grid (n_kv/256 blocks, n_seq): each wave stores the ballot of its 64 columns (finite mask value for any query row) in
// bits[]; the last block of the sequence (ticket in count[n_seq + seq], zeroed by the host) writes the index list in
// column order and count[seq]. Wave-level scans of the word popcounts, one block barrier per 256 words.
static __global__ void __launch_bounds__(256) spg_compact(
        const half * __restrict__ mask, int32_t * __restrict__ idx, int32_t * __restrict__ count,
        unsigned long long * __restrict__ bits, const int n_kv, const int cap, const int n_q, const int64_t s_mask_row,
        const int64_t s_mask_seq) {
    const int seq    = blockIdx.y;
    const int lane   = threadIdx.x % 64;
    const int wave   = threadIdx.x / 64;
    const int i      = blockIdx.x*256 + threadIdx.x;
    const int nwords = gridDim.x*4;
    unsigned long long * sbits = bits + (int64_t) seq*nwords;
    bool sel = false; // visible to any of the n_q query rows
    for (int q = 0; q < n_q && i < n_kv && !sel; ++q) {
        sel = __half2float(mask[seq*s_mask_seq + q*s_mask_row + i]) > -INFINITY;
    }
    const uint64_t b = __ballot(sel);
    if (lane == 0) {
        sbits[blockIdx.x*4 + wave] = b;
    }
    __shared__ int s_last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        s_last = atomicAdd(&count[gridDim.y + seq], 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();
    __shared__ int s_wsum[4];
    int base = 0; // block-uniform: set bits in the words before this round
    for (int w0 = 0; w0 < nwords; w0 += 256) {
        const int w = w0 + threadIdx.x;
        const uint64_t word = w < nwords ? __builtin_nontemporal_load(&sbits[w]) : 0ull;
        const int c = __popcll(word);
        int incl = c; // inclusive scan within the wave
#pragma unroll
        for (int off = 1; off < 64; off *= 2) {
            const int v = __shfl_up(incl, off, 64);
            incl += lane >= off ? v : 0;
        }
        if (lane == 63) {
            s_wsum[wave] = incl;
        }
        __syncthreads();
        int pos = base + incl - c;
        int total = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pos   += j < wave ? s_wsum[j] : 0;
            total += s_wsum[j];
        }
        for (uint64_t m = word; m; m &= m - 1) {
            if (pos < cap) {
                idx[(int64_t) seq*cap + pos] = w*64 + __builtin_ctzll(m);
            }
            ++pos;
        }
        base += total;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        count[seq] = base;
    }
}

// grid (n_pad, n_seq), 64 threads: row p of the gathered K, V (all KV heads of the cell) and mask
static __global__ void __launch_bounds__(64) spg_gather(
        const char * __restrict__ K, const char * __restrict__ V, const half * __restrict__ mask,
        const int32_t * __restrict__ idx, const int32_t * __restrict__ count,
        char * __restrict__ Kg, char * __restrict__ Vg, half * __restrict__ mg,
        const int cap, const int n_pad, const int n_kvh, const int row_bytes, // bytes of one head's row
        const int64_t k_nb1, const int64_t k_nb2, const int64_t k_nb3,
        const int64_t v_nb1, const int64_t v_nb2, const int64_t v_nb3, const int n_q, const int64_t s_mask_row,
        const int64_t s_mask_seq, int * __restrict__ kv_max) {
    const int p   = blockIdx.x;
    const int seq = blockIdx.y;
    const int n   = min(count[seq], cap);
    // with kv_max the tile kernel stops at the padded union: rows past it are never read (without it, write them all)
    const int n_used = kv_max ? min(n_pad, ((n + 255)/256)*256) : n_pad;
    if (p >= n_used && p > 0) {
        return;
    }
    if (p == 0 && threadIdx.x < 8 && kv_max) {
        kv_max[seq*8 + threadIdx.x] = max(n_used, 256);
    }
    const bool valid = p < n;
    const int col = valid ? idx[(int64_t) seq*cap + p] : 0;
    if (threadIdx.x < n_q) { // each query row keeps its own mask value
        mg[((int64_t) seq*n_q + threadIdx.x)*n_pad + p] =
            valid ? mask[seq*s_mask_seq + threadIdx.x*s_mask_row + col] : __float2half(-INFINITY);
    }
    const int words = row_bytes / 4;
    for (int h = 0; h < n_kvh; ++h) {
        const int * ks = (const int *) (K + (int64_t) col*k_nb1 + (int64_t) h*k_nb2 + (int64_t) seq*k_nb3);
        const int * vs = (const int *) (V + (int64_t) col*v_nb1 + (int64_t) h*v_nb2 + (int64_t) seq*v_nb3);
        int * kd = (int *) (Kg + (((int64_t) seq*n_pad + p)*n_kvh + h)*row_bytes);
        int * vd = (int *) (Vg + (((int64_t) seq*n_pad + p)*n_kvh + h)*row_bytes);
        for (int w = threadIdx.x; w < words; w += 64) {
            kd[w] = ks[w];
            vd[w] = vs[w];
        }
    }
}

static int spg_env() {
    static const int env = [] { const char * e = getenv("GGML_CUDA_FA_SPARSE_GCN"); return e ? atoi(e) : 0; }(); // opt-in
    return env;
}

bool ggml_cuda_flash_attn_sparse_gcn_supported(const ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // attention sinks are per-head logits independent of the KV rows: the gathered attention keeps them
    // (GGML_CUDA_FA_SPARSE_SINKS=0: dense path for models with sinks, e.g. DeepSeek V4.1)
    static const bool sinks_ok = [] { const char * e = getenv("GGML_CUDA_FA_SPARSE_SINKS"); return !e || atoi(e) != 0; }();
    if (!spg_env() || !GGML_CUDA_CC_IS_GCN(cc) || !mask || (dst->src[4] && !sinks_ok)) {
        return false;
    }
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    // the query rows (decode, MTP verify) may each select different columns: the union is gathered
    const int64_t n_pad = GGML_PAD(std::min<int64_t>((int64_t) n_kv_max*Q->ne[1], K->ne[1]), 256);
    // several query rows (MTP verify) at >= 4K cells: the union is usually far smaller than n_q*n_kv_max, and the tile
    // kernel only walks the gathered rows (kv_max), so the path pays even when the buffer bound is the whole cache
    static const int verify_min = [] { const char * e = getenv("GGML_CUDA_FA_SPARSE_VERIFY_MIN_KV"); return e ? atoi(e) : 4096; }();
    const bool verify = verify_min > 0 && Q->ne[1] >= 2 && K->ne[1] >= verify_min;
    static const bool always = [] { const char * e = getenv("GGML_CUDA_FA_SPARSE_ALWAYS"); return e && atoi(e) != 0; }();
    return n_kv_max > 0 && (2*n_pad <= K->ne[1] || verify || always) && Q->ne[1] <= 8 && mask->ne[1] >= Q->ne[1] &&
        K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && mask->type == GGML_TYPE_F16 &&
        K->ne[3] == Q->ne[3] && V->ne[3] == Q->ne[3] && (mask->ne[3] == Q->ne[3] || mask->ne[3] == 1) &&
        mask->ne[0] >= K->ne[1] && K->nb[0] == sizeof(half) && V->nb[0] == sizeof(half) &&
        (K->ne[0]*sizeof(half)) % 4 == 0 && K->ne[0] == V->ne[0] &&
        K->nb[1] % 4 == 0 && K->nb[2] % 4 == 0 && V->nb[1] % 4 == 0 && V->nb[2] % 4 == 0 &&
        ((uintptr_t) K->data) % 4 == 0 && ((uintptr_t) V->data) % 4 == 0;
}

void ggml_cuda_flash_attn_sparse_gcn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv  = (int) K->ne[1];
    const int n_kvh = (int) K->ne[2];
    const int n_seq = (int) Q->ne[3];
    const int n_q   = (int) Q->ne[1];
    const int cap   = (int) std::min<int64_t>((int64_t) ggml_get_op_params_i32(dst, 4)*n_q, n_kv);
    const int n_pad = (int) GGML_PAD(cap, 256);
    const int64_t s_mask_row = mask->nb[1] / sizeof(half);
    const int row_bytes = (int) (K->ne[0]*sizeof(half));
    const int64_t s_mask_seq = mask->ne[3] == 1 ? 0 : mask->nb[3] / sizeof(half);

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<int32_t> idx(ctx.pool(), (size_t) n_seq*cap);
    ggml_cuda_pool_alloc<int32_t> cnt(ctx.pool(), 2*n_seq); // [count per sequence, finished-block ticket per sequence]
    const int n_blk = (n_kv + 255)/256;
    ggml_cuda_pool_alloc<unsigned long long> bits(ctx.pool(), (size_t) n_seq*n_blk*4);
    ggml_cuda_pool_alloc<char>    kg(ctx.pool(), (size_t) n_seq*n_pad*n_kvh*row_bytes);
    ggml_cuda_pool_alloc<char>    vg(ctx.pool(), (size_t) n_seq*n_pad*n_kvh*row_bytes);
    ggml_cuda_pool_alloc<half>    mg(ctx.pool(), (size_t) n_seq*n_q*n_pad);
    ggml_cuda_pool_alloc<int>     kvm(ctx.pool(), (size_t) n_seq*8);
    static const bool use_kvmax = [] { const char * e = getenv("GGML_CUDA_FA_SPARSE_KVMAX"); return !e || atoi(e) != 0; }();
    int * kv_max = use_kvmax && n_seq == 1 ? kvm.get() : nullptr; // entries are [query tile] of sequence 0

    CUDA_CHECK(cudaMemsetAsync(cnt.get(), 0, 2*n_seq*sizeof(int32_t), stream));
    spg_compact<<<dim3(n_blk, n_seq), 256, 0, stream>>>((const half *) mask->data, idx.get(), cnt.get(), bits.get(), n_kv, cap,
        n_q, s_mask_row, s_mask_seq);
    spg_gather<<<dim3(n_pad, n_seq), 64, 0, stream>>>((const char *) K->data, (const char *) V->data, (const half *) mask->data,
        idx.get(), cnt.get(), kg.get(), vg.get(), mg.get(), cap, n_pad, n_kvh, row_bytes,
        K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3], n_q, s_mask_row, s_mask_seq, kv_max);
    CUDA_CHECK(cudaGetLastError());
    static int dbg_left = [] { const char * e = getenv("GGML_CUDA_FA_SPARSE_DBG"); return e ? atoi(e) : 0; }();
    if (dbg_left > 0) {
        dbg_left--;
        int c = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(&c, cnt.get(), sizeof(int), cudaMemcpyDeviceToHost));
        fprintf(stderr, "spg: n_q %d n_kv %d cap %d union %d\n", n_q, n_kv, cap, c);
    }

    // the gathered tensors: cell-major like the cache ([D, n_pad, n_kvh, n_seq], heads of a cell adjacent)
    ggml_tensor K2 = *K, V2 = *V, M2 = *mask, dst2 = *dst;
    K2.data = kg.get();
    V2.data = vg.get();
    for (ggml_tensor * t : {&K2, &V2}) {
        t->ne[1] = n_pad;
        t->nb[1] = (size_t) n_kvh*row_bytes;
        t->nb[2] = row_bytes;
        t->nb[3] = (size_t) n_pad*n_kvh*row_bytes;
        t->view_src = nullptr;
        t->view_offs = 0;
    }
    M2.data  = mg.get();
    M2.ne[0] = n_pad;
    M2.ne[1] = n_q;
    M2.ne[2] = 1;
    M2.ne[3] = n_seq;
    M2.nb[1] = (size_t) n_pad*sizeof(half);
    M2.nb[2] = M2.nb[1]*n_q;
    M2.nb[3] = M2.nb[2];
    M2.view_src = nullptr;
    M2.view_offs = 0;
    dst2.src[1] = &K2;
    dst2.src[2] = &V2;
    dst2.src[3] = &M2;
    ggml_set_op_params_i32(&dst2, 4, 0);

    ggml_cuda_fattn_kv_max_override = kv_max;
    ggml_cuda_flash_attn_ext_tile(ctx, &dst2);
    ggml_cuda_fattn_kv_max_override = nullptr;
}

