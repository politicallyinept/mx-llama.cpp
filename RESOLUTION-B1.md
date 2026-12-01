# Branch sync #1 — merge of 3ecda7d812 into fix/llama-bench-dev-comma (5e8075ed14)

Merge base: c4d12e2c00 (old fork master). Ours = branch (old fork API + W4A4 u4/u4p/u4x16
kernels). Theirs = synced master (fork q8_repack machinery already adapted to upstream
v1.1.0 API: type_src1 quantize signatures, src_t templating, few-row MMQ quantizers).

Policy applied: keep fork kernels/dispatch (ours-only additions), admit upstream
refactors (theirs), adapt fork call sites to the new upstream API. Fork-side diffs that
were whitespace-only were resolved to theirs (no fork semantics lost).

## common/speculative.cpp (1 hunk)
- h_tgt getter line: TOOK THEIRS. Ours differed from base only by indentation;
  theirs adds the dev_rows guard (skip the synchronizing llama_get_embeddings_nextn
  when dev_rows). No fork semantics in the hunk.

## ggml/src/ggml-cuda/ggml-cuda.cu (1 hunk)
- host buffer type iface table: TOOK THEIRS. Ours was base content with re-aligned
  comments; theirs wires the new get_max_size (4 GiB cap). Whitespace-only fork diff.

## src/llama-context.cpp (1 hunk)
- cparams init block: TOOK THEIRS. Ours was base content minus alignment padding;
  theirs adds Hy4 flash unified-KV warning, moe_cache_cpu_share, fused_kv_rows/auto_fkvr
  block. Whitespace-only fork diff.

## include/llama.h (1 hunk)
- llama_ftype enum collision: ours added MXFP4=42, upstream added F8_E4M3=42.
  KEPT BOTH: F8_E4M3=42 (upstream canonical number, published GGUFs depend on it) and
  MXFP4 renumbered to 43. Fork call sites (llama-quant.cpp, llama-model-loader.cpp,
  tools/quantize) use the symbolic name, so source-compatible. Caveat: GGUFs written by
  the old fork record file_type=42 in the header; per-tensor types still decode as
  MXFP4, only the header ftype label reads F8_E4M3. New fork quantizations write 43.

## ggml/src/ggml-hip/CMakeLists.txt (1 hunk)
- KEPT fork FILTER block (excludes q8_repack/*_test.cu harnesses with their own main()
  from the backend lib; gemm_u4_test.cu + gemm_u4p8_test.cu still exist) and ADMITTED
  upstream removal of the fattn-tile*/fattn-mma* globs — replaced by
  ggml_cuda_fattn_instances() (ggml/cmake/common.cmake globs the -instance- files).

## ggml/src/ggml-cuda/quantize.cu (3 hunks)
- h1 includes: KEPT BOTH (fork q8_repack/repack-common.cuh + upstream convert.cuh).
- h2: KEPT fork __global__ kernels quantize_mmq_q8_1_u4 / _u4p / _u4x16 (theirs does not
  have them) and ADMITTED upstream quantize_launch_typed helper + src_t-templated
  quantize_row_q8_1_cuda. Dropped the base old-signature header lines that ours carried.
- h3: KEPT fork launchers quantize_mmq_q8_1_u4_cuda / _u4p_cuda / _u4x16_cuda (incl. the
  GGML_W4A4_DUMP debug path) and ADMITTED upstream new-signature wrappers + few-row
  quantizers (quantize_mmq_few_q8_1_cuda, _id_, _wmma_). NOTE: git absorbed the u4x16
  launcher closing brace into the common tail; re-inserted manually (brace-balanced).

## ggml/src/ggml-cuda/quantize.cuh (1 hunk)
- KEPT fork declarations for the three u4 quantizers, ADMITTED upstream MMQ_FEW_*
  constants + few-row declarations + new quantize_mmq_fp4_cuda signature
  (const void* x + ggml_type type_src1).

## ggml/src/ggml-cuda/q8_repack/mul-mat.cu (1 hunk)
- KEPT fork u4x16/u4p/u4act/u4q41 quantizer dispatch chain; ADAPTED the fallback
  quantize_mmq_q8_1_cuda call to the new upstream signature (inserted src1->type as
  2nd arg), matching how theirs adapted q8_repack/mul-mat-id.cu and repack-common.cuh.

## Post-merge compile fix (build gate)
- The fork u4/u4p/u4x16 kernels called __shfl_xor_sync(0xFFFFFFFF, ...) which only
  compiled under the old vendors/hip.h mapping (HIP_DISABLE_WARP_SYNC_BUILTINS -> raw
  __shfl_xor). Upstream now sets HIP_ENABLE_WARP_SYNC_BUILTINS (64-bit mask required on
  wave64). ADAPTED all 8 calls to the tree-portable ggml_cuda_shfl_xor(val, lane_mask,
  width) wrapper (same width partitioning, platform-correct full mask) — behavior-
  preserving API adaptation per policy.
