# Batch 3 resolution log (final 14 files)

.github/actions/windows-setup-cuda/action.yml | hunk1 | theirs | upstream bumps ARM64 CUDA to 13.5 and the merged step name/gate is already 13.5; the fork body pinned 13.4 URLs which would contradict the gate
common/speculative.cpp | hunk1 | manual | union: fork deferred-prompt-encode members (pending_chunk/pending/accum_enabled) + upstream use_dev_features/dflash_options/public ctor (class skeleton is upstream's init(options) design)
common/speculative.cpp | hunk2 | manual | kept fork mask-token-fallback comment (fallback code itself is common); dropped fork selector_top_k/is_dflash2 lines - upstream moved them to the dflash2 derived class, members no longer exist in the base
common/speculative.cpp | hunk3 | manual | kept fork deferred-record path; re-applied upstream use_dev_features block after it (row index adapted to rows[] because fork deferred prefill can reorder rows, unlike i_batch_beg)
common/speculative.cpp | hunk4 | theirs | fork conf-head draft loop superseded by upstream p_min greedy loop (conf/idx undeclared in merged scope; dspark conf logic lives in the dspark impl class)
common/speculative.cpp | hunk5 | manual | union: fork adaptive-disable + deferred-prefill members and upstream dev_rows/n_batch_tgt/verify_row0 members
common/speculative.cpp | hunk6 | manual | union: fork deferred-prefill ctor init and upstream dev_rows ctor init (destructor in common region needs dev_rows)
common/speculative.cpp | hunk7 | manual | h_tgt precedence: fork h_tgt_in (deferred prefill) first, then upstream dev_rows nullptr path, else host getter; kept upstream pending-row upload block
common/speculative.cpp | hunk8 | manual | kept upstream h_rows/h_offset/dev_rows structure (common tail uses h_rows); re-applied fork h_tgt_in staged indexing inside the host getter loop
ggml/src/ggml-backend-meta.cpp | hunk1 | manual | added upstream GGML_OP_TOP_K_MASK case to the fork DSV4_HC case list, kept fork design-A comment
ggml/src/ggml-backend-meta.cpp | hunk2 | manual | kept fork mirror_lanes mask computation; dropped fork hoisted ne/nb (upstream re-declares them per-j below)
ggml/src/ggml-backend-meta.cpp | hunk3 | manual | kept upstream per-j ne/nb copy; re-applied fork mirror-lane ne[0] gating after it
ggml/src/ggml-backend-meta.cpp | hunk4 | ours | fork comment explaining max_subgraphs/max_nnodes graph recreation kept (code identical on both sides)
ggml/src/ggml-backend.cpp | hunk1 | theirs | upstream async host-input copy + prefetch helpers (fork side empty)
ggml/src/ggml-backend.cpp | hunk2 | ours+manual | kept fork instrumented staged copy loop (common-region input_staging_* vars and the fork perf/staging features depend on it); wired upstream ggml_backend_sched_prefetch_inputs after the loop; GGML_UNUSED reference keeps ggml_backend_sched_copy_input built. AMBIGUOUS: upstream async host-input fast path (fast_async_host_input) is not wired into the fork staged loop
src/llama-kv-cache-dsv4.h | hunk1 | manual | consistent with batch 2 cpp decisions: kept get_kv/get_k_replica/cpy_k_replica (defined in resolved llama-kv-cache-dsv4.cpp:2245-2254) and upstream get_k_rot (defined at cpp:2257, used by llama-graph.cpp); dropped build_input_k_rot/set_input_k_rot (no definitions, no callers)
src/llama-model.cpp | hunk1 | theirs | upstream LLM_ARCH_XING4_0 case
src/llama-model.cpp | hunk2 | ours | fork comment kept; is_dsv4 condition identical on both sides (both include DEEPSEEK41)
src/llama-model.cpp | hunk3 | manual | kept fork rejected-splits notes + LLAMA_SHEXP_SPLIT env; took upstream glm5-next split block; gated upstream (is_dsv4 || is_glm5_next) shexp split behind the fork env opt-out; used fork pattern_ffn_up_shexp (upstream pattern_ffn_*_shexp_weight regexes are not declared in the merged file)
src/llama-model.cpp | hunk4 | ours | fork no-alloc ctx skip for lazily mapped tensors kept (buf_map declaration lives on this side)
src/llama-model.cpp | hunk5 | manual | union: upstream per_layer_tok_embd_s scale read + load_tensors_hadamard, then fork llama_ple_prefault
src/llama-model.cpp | hunk6 | manual | kept fork engram/PLE CPU-pin + PLE-shard buft_list_input logic; adopted upstream `ggml_tensor * t =` assignment shape (common code below returns t)
src/llama-model.cpp | hunk7 | manual | kept fork empty-bufs skip; adopted upstream no_alloc() accessor
src/llama-model.cpp | hunk8 | manual | kept fork tensor-presence MTP-aware filters (common filter_recr captures mtp_ctx defined on this side); added upstream CLOVER_MOE/MINIMAX_01/ZONOS3 arches to the branch condition
src/models/deepseek4.cpp | hunk1 | manual | kept fork build_head_fold; adopted upstream hc_pre wrapper + build_hc_mixes as the computation core
src/models/deepseek4.cpp | hunk2 | theirs | build_hc_mixes signature (int il)
src/models/deepseek4.cpp | hunk3 | theirs | local post (upstream shape; out-params handled by the delegating fork overload)
src/models/deepseek4.cpp | hunk4 | manual | upstream struct return kept; fork 10-param build_hc_pre re-added as a delegating overload over build_hc_mixes preserving pre_out/post/comb/mix_in/collapse semantics exactly
src/models/deepseek4.cpp | hunk5 | theirs | k_rot is a per-layer vector now (inp_dsv4->get_hca().k_rot[il]); fork tier.k_rot field no longer exists
src/models/deepseek4.cpp | hunk6 | manual | fork hc_shift/carry_pre attention semantics re-applied through the out-param overload, filling upstream hc_pre struct (common region consumes attn_hc.post/comb)
src/models/deepseek4.cpp | hunk7 | manual | same for the FFN half; last_ffn_pre pre_out kept for the V4.1 head fold
src/models/deepseek41.cpp | hunk1 | theirs | upstream re-implements V4.1 wholesale (device engram, struct hc API, no_build ctor); dspark.cpp and the resolved models.h require that shape
src/models/deepseek41.cpp | hunk2 | theirs | same
src/models/deepseek41.cpp | hunk3 | theirs | same
src/models/deepseek41.cpp | hunk4 | theirs | same
src/models/deepseek41.cpp | hunk5 | theirs | same
src/models/deepseek41.cpp | hunk6 | theirs | AMBIGUOUS: fork host-side engram loader (LLM_KV_ENGRAM_* keys, dsv41_copy bounded source-layer arrays) and fork V4.1 graph superseded by upstream device-side Engram (ple_* hash modules) + sparse attention; fork-exported V4.1 GGUFs may need owner review
src/models/delta-net-base.cpp | hunk1 | manual | only n_seqs needed after the merge (kv_head/mem_size unused once the store helper covers the plain/rollback paths)
src/models/delta-net-base.cpp | hunk2 | manual | kept fork s_write ring branch (s_write_slices scatter); non-ring path delegates to upstream build_conv_state_store (covers n_rs_seq==0 and plane rollback slots)
src/models/delta-net-base.cpp | hunk3 | theirs | AMBIGUOUS: fork GDN ssm snapshot store cannot be re-applied - the rerere-resolved function head uses upstream build_delta_net pair API without the fork K-snapshot gdn op, and upstream rs_replay (dispatched above) is the mainline rollback mechanism
src/models/dflash.cpp | hunk1 | theirs | upstream moved dsv4 draft tensor loading into dspark.cpp (load_tensors_layers_dsv4, hc_head gated by dsv4_hc_single_pass)
src/models/dflash.cpp | hunk2 | theirs | AMBIGUOUS: old graph_dsv4(model, params) ctor is not declared in the resolved models.h; upstream dspark.cpp graph_dsv4(params) replaces it; the fork hc_shift/carry_pre draft delta is NOT ported into dspark.cpp (file outside this batch) - flag to orchestrator
src/models/models.h | hunk1 | manual | union: upstream hc_pre/hc_mixes struct API (required by dspark.cpp graph_dsv4/graph_dsv41) + fork out-param build_hc_pre overload and head-fold members (used by fork deepseek4/41 code)
src/models/models.h | hunk2 | manual | same region: fork signature tail + head-fold members AND upstream build_hc_mixes tail
src/models/models.h | extra | manual | cross-file consistency fix: removed the fork duplicate of struct llama_model_deepseek41 (both sides added the class at different positions and git kept both = redefinition error); kept the upstream definition that dspark.cpp compiles against
src/models/qwen4exp.cpp | hunk1 | manual | kept fork head-only-GGUF guard; dropped dead rope-sections copy (upstream removed its only use)
src/models/qwen4exp.cpp | hunk2 | manual | kept fork keep_snapshots parameter (matches the resolved models.h declaration) + upstream rs_replay dispatch
src/models/qwen4exp.cpp | hunk3 | ours | fork ring-window early return; upstream build_conv_state_store would duplicate the function's own tail store and the common snapshot-preserve block depends on fork locals
tools/gguf-split/gguf-split.cpp | hunk1 | manual | kept fork chunked copy (52 GB engram tables OOM otherwise); added upstream truncation error check inside the chunk loop
tools/gguf-split/gguf-split.cpp | hunk2 | manual | same for the merge path, fork dry_run gating preserved
tools/server/server-context.cpp | hunk1 | manual | kept fork common_speculative_reset (slot.spec is the raw pointer member); merged speculative_prompt_invalid into upstream extended prompt_clear condition; upstream TTS re-eval block preserved
tools/server/server-context.cpp | hunk2 | manual | union: fork prompt_checkpoint_storage_lossless member (used at 1481/1672/2733) + upstream n_swa_reuse member (used at 4273)
tools/server/server-context.cpp | hunk3 | theirs | upstream realtime/TTS slot processing methods
tools/server/server-context.cpp | hunk4 | ours | fork spec_i_batch_last capture for per-position token probabilities
tools/server/server-context.cpp | hunk5 | ours | fork per-row exact speculative token probabilities (i_batch is moved from spec_i_batch_last at line 5079 in the common region)
