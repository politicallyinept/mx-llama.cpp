# gate3 compile-fix log (merge of upstream/master into gh/master)

Scope: made /root/wt-sync compile to /root/build-sync-master/bin/llama-server
(HIP/gfx906, TheRock pinned, via /root/mi50-build.sh). No commit, no push.
Build log: build-gate3.log; final: DONE, rocm_devices=3, 0 errors.

## ggml/src/ggml-cuda/ggml-cuda.cu
- ctor: aligned out-of-line ggml_backend_cuda_context ctor with common.cuh
  declaration (int device, bool copy_only); copy_only member now initialized.
- ggml_cuda_should_use_mmvf call in fork's static should_fuse_mul_mat_vec_f:
  adapted to the new upstream signature (src0, type_src1, cc, warp_size,
  ne11, mul_mat_id); mul_mat_id rule mirrors fusion.cu (MUL_MAT_ID && BF16 src1).
- removed the duplicate static ggml_cuda_should_fuse_mul_mat_vec_q
  (upstream fusion.cu definition is canonical; see fusion.cu entry for the
  fork guard that was ported there).
- added missing includes: softcap.cuh, topk-moe.cuh, moe-weighted-reduction.cuh,
  snake.cuh (fixes ggml_cuda_topk_moe_args, TOPK_MOE_ROWS_PER_BLOCK,
  ggml_cuda_should_fuse_mul_add_sigmoid_scale, op_moe_weighted_reduction,
  op_snake_fused).
- restored the fork's local add_alloc_deps lambda in
  ggml_backend_cuda_graph_optimize (call site survived, definition was lost).

## ggml/src/ggml-cuda/fusion.cu
- ported the fork guard `ggml_cuda_repack_mul_mat_should_fire(src0)` into both
  ggml_cuda_should_fuse_mul_mat_vec_q and ggml_cuda_should_fuse_mul_mat_vec_f
  (SEMANTIC: fork repack path must claim those matmuls before upstream fusion;
  upstream versions lacked the guard). Includes q8_repack/repack.cuh.

## q8_repack (fork side vs drifted upstream launchers)
- repack-common.cuh: quantize_row_q8_1_cuda adapted to new signature
  (x, type_src1, vy, ...; ids/type_src0 params gone). __shfl_xor_sync mask
  widened to 64-bit (0xffffffffull) - HIP requires a 64-bit ballot/shfl mask.
- mul-mat.cu / mul-mat-id.cu: quantize_mmq_q8_1_cuda calls gained the new
  type_src1 argument.
- mul-mat-id.cu: upstream ggml_cuda_launch_mm_ids_helper replaced its
  expert_bounds output with tile_spec; the repack MoE kernels consume the
  prefix bounds, so the pre-upstream expert-bounds kernel is vendored here
  (renamed rp_*/repack_launch_mm_ids_helper, static; source: fork mmid.cu at
  the merge base). (SEMANTIC: keep fork kernels unchanged rather than rewrite
  them onto tile_spec.)

## src/llama-arch.h / src/llama-arch.cpp
- removed duplicate LLM_KV_ENGRAM_PAD_TOKEN_ID / LLM_KV_ENGRAM_TOKEN_MAP
  entries (both enum and string table); the canonical ENGRAM group is kept.

## src/llama-graph.h / llama-graph.cpp / llama-context.h / llama-context.cpp
- two live features collided on the name layer_inp_dev: the HEAD-side
  persistent tap vectors and the other-side scalar staging buffer (TP/meta
  container). Renamed the vector side to layer_inp_taps everywhere
  (llm_graph_params member, llm_graph_context use, llama_context members
  ctx/buf/layer_inp_taps, params init); scalar staging keeps the name.
  (SEMANTIC: both features kept; only the vector side renamed.)
- build_attn_store_kv (fork MTP KV-only replay): self_k_rot/self_v_rot are now
  per-layer vectors and the rotation uses llama_mul_mat_hadamard, mirroring
  the resolved main path.
- build_attn_iswa_impl: fork helpers qualified with gctx. (free function).

## src/llama-kv-cache-dsv4.h / .cpp
- removed duplicate get_prev_tokens declaration and duplicate definition
  (both sides added the same one-line forwarder).

## src/models/qwen35.cpp
- MTP KV-only replay: build_lora_mm lost its w_s parameter upstream (scales
  now flow through the w_scales mechanism), so the wk_s/wv_s args were dropped;
  local `sections` array restored for ggml_rope_multi.

## src/models/qwen4exp.cpp
- build_conv_state_at: restored locals mctx_cur/kv_head dropped in resolution.

## src/models/deepseek4.cpp
- removed an orphaned HEAD-side fragment of the FFN hc_pre call (the
  other-side hc_shift-aware form is the complete one and follows).

## src/llama-context.cpp / llama-cparams.h / llama-graph.h (enum)
- restored fork fused-GDN / fused-Lightning-Indexer plumbing lost from the
  headers: llm_fused_op enum values GDN_AR/GDN_CH/LIGHTNING_INDEXER, cparams
  fields fused_gdn_ar/fused_gdn_ch/auto_fgdn/fused_lid/auto_flid (+defaults),
  the three probe descriptors, and the buf_pre_norm_accum member.

## src/llama-model.cpp
- removed orphaned fork-side `llama_buf_map buf_map` lines from the upstream
  buffer loop (upstream uses bufs now); removed duplicate
  `case LLM_ARCH_DEEPSEEK41:`.

## common/speculative.cpp
- restored `#include "../src/llama-ext.h"` (fork staging API used by MTP:
  llama_sched_reserve, layer-inp accum, pre-norm accum, mtp_prefill_kv_only).

## src/models/deepseek41.cpp
- restored the fork-side base-class engram implementation
  (llm_graph_input_engram + llama_model_deepseek4::graph::build_inp_engram /
  build_engram, appended at EOF under a [gate3-restore] marker): the base V4
  graph loop still calls them and models.h still declares them. Adapted
  hparams.no_alloc -> model.no_alloc() (member moved in upstream) and added
  #include <thread>.

## Semantic decisions (both sides diverged; chosen to compile + preserve fork features)
1. fusion.cu repack guard (above) - preserves q8_repack.
2. vendored expert-bounds mm_ids_helper - preserves repack MoE GEMM.
3. layer_inp_taps rename - preserves both tap persistence and TP staging.
4. engram base-class restore - preserves V4.1 engram on the V4 graph loop.

## History note (2026-12-07, external review item 11: cherry-pick twins)
- 62b343a9 and dc43be2c share patch-id 94566e26c5e3a003d278a44b4a1b388ad8f55550 (same
  change "spec: keep deferred prefill off when draft hidden rows live on the device",
  committed 2026-12-04 / 2026-12-05); both are ancestors of INT4-noquant. Noted for
  history hygiene only; no action taken.
