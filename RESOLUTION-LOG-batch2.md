# Batch 2 resolution log (core llama sources) - merge of upstream/master into gh/master

src/llama-arch.h | hunk1 | theirs | new upstream LLM_ARCH_XING4_0 enum entry.
src/llama-hparams.h | hunk1 | both | kept fork Engram/dsv41 source-layer helpers, added upstream dsv4_hc_single_pass field.
src/llama-graph.h | hunk1 | both | kept fork ring-mode s_write members and upstream rs_replay members in llm_graph_input_rs.
src/llama-context.h | hunk1 | both | kept fork buf_pre_norm_accum and upstream layer_inp_dev/h_nextn_dev device buffers.
src/llama-arch.cpp | hunk1 | theirs | xing4_0 arch name mapping.
src/llama-arch.cpp | hunk2 | manual | shared tail split: fork llm_arch_sm_tensor_replicates_attention and upstream llm_arch_mmid_down_bf16 kept as separate functions.
src/llama-arch.cpp | hunk3 | theirs | upstream llama_arch_supports_save + public llama_arch_* wrappers.
src/llama-ext.h | hunk1 | manual | kept fork MTP KV-only/pre_norm_accum APIs, took upstream llama_model_set_attn_rot and updated decision-head comment.
src/llama-ext.h | hunk2 | both | kept fork layer-input tap/accum APIs and upstream llama_model_decision_label.
src/llama-memory-recurrent.h | hunk1 | both | kept fork ring state fields and upstream rs_replay flag.
src/llama-memory-recurrent.h | hunk2 | both | kept fork get_n_planes/uses_ring and upstream get_rs_in_place.
src/llama-memory-recurrent.h | hunk3 | both | kept fork plan_snapshot_writes and upstream get_rs_replay/get_rs_snapshots/get_rs_rep.
src/llama-memory-recurrent.cpp | hunk1 | manual | kept fork ring_enabled arch switch, added upstream rs_replay init line.
src/llama-memory-recurrent.cpp | hunk2 | theirs AMBIGUOUS | upstream rs_replay rollback block is only reachable when fork invalid_ring is set; fork preferred falling through to range removal rather than arming a rollback against possibly-partial ring rows. Upstream rs_max-bounded handling kept; needs human review.
src/llama-kv-cache.cpp | hunk1 | manual | shared tail split: fork replica accessors and upstream get_n_kv_slices/get_kv_rows_slices both kept.
src/llama-kv-cache.cpp | hunk2 | manual | shared tail split: fork replica accessors/sync_replicas and upstream get_n_kv_rows both kept.
src/llama-kv-cache.cpp | hunk3 | manual | re-applied fork replica loop onto upstream refactored build_rope_shift (6-arg, per-layer k_rot); replicas use the owner layers k_rot.
src/llama-kv-cache.cpp | hunk4 | manual | shared tail split: fork replica context accessors and upstream get_k_scale/get_v_scale both kept.
src/llama-context.cpp | hunk1 | ours | fork ggml-backend-sched-impl.h include still needed for sync_non_graph_inputs.
src/llama-context.cpp | hunk2 | both | kept fork auto_fgdn/auto_flid fused-op resolution and upstream auto_fkvr.
src/llama-context.cpp | hunk3 | theirs | upstream sched_new refactor; fork GGML_SCHED_SYNC_NONGRAPH policy re-applied inside sched_new so both call sites keep it.
src/llama-context.cpp | hunk4 | theirs | sched_new retry path.
src/llama-context.cpp | hunk5 | ours | kept fork pipeline-parallel reuse drain with LLAMA_REUSE_NO_DRAIN gate.
src/llama-context.cpp | hunk6 | manual | upstream embeddings_layer_inp_dev early return placed before fork position-indexed accum setup.
src/llama-graph.cpp | hunk1 | manual | kept fork fill_s_write/upload_s_copy; merged set_input also calls upstream set_input_rep.
src/llama-graph.cpp | hunk2 | theirs | upstream unified set_input_attn_mask; fork k_rot/v_rot upload dropped as dead (upstream per-layer load-time k_rot supersedes it).
src/llama-graph.cpp | hunk3 | manual | wrapped upstream can_reuse_attn_mask in fork unallocated-mask guard (KV-only graphs leave the mask unallocated).
src/llama-graph.cpp | hunk4 | manual | fork ring upload + upstream set_input_rep (mem_hybrid).
src/llama-graph.cpp | hunk5 | manual | fork ring upload + upstream set_input_rep (mem_hybrid_k).
src/llama-graph.cpp | hunk6 | manual | fork ring upload + upstream set_input_rep (mem_hybrid_iswa).
src/llama-graph.cpp | hunk7 | ours | kept fork set_outputs device-tap copy (superset of upstream dev-mode skip; falls back to set_output without dev tensors).
src/llama-graph.cpp | hunk8 | theirs | upstream build_experts refactor; fork swiglu-clamp arch list and weight scaling already present in the refactored common code.
src/llama-graph.cpp | hunk9 | theirs | upstream build_top_k_mask extraction; ours side was a misaligned duplicate fragment.
src/llama-graph.cpp | hunk10 | manual | fork replica-aware build_get_k used in upstream new DSA-MLA build_attn; also converted its K-write site to build_cpy_k for replica bookkeeping.
src/llama-kv-cache-dsv4.cpp | hunk1 | theirs | upstream pad_blocks parameter replaces fork overlap condition.
src/llama-kv-cache-dsv4.cpp | hunk2 | theirs | upstream !pad_blocks condition; fork padding rationale comment superseded by upstream pad_blocks branch.
src/llama-kv-cache-dsv4.cpp | hunk3 | theirs | upstream is_comp_owner replaces fork dsv41_is_kv_source filter (csa).
src/llama-kv-cache-dsv4.cpp | hunk4 | theirs | upstream is_comp_owner + state/lid filter refactor (hca).
src/llama-kv-cache-dsv4.cpp | hunk5 | theirs | upstream no_alloc ctor + comp_read reuse replaces fork filter_comp/reuse_comp (same V4.1 source-reuse semantics).
src/llama-kv-cache-dsv4.cpp | hunk6 | theirs | upstream hca_state creation (no_alloc, filter_hca_state).
src/llama-kv-cache-dsv4.cpp | hunk7 | theirs | upstream lid_state creation (no_alloc, filter_lid).
src/llama-kv-cache-dsv4.cpp | hunk8 | manual | kept fork get_kv/get_k_replica/cpy_k_replica (required by graph.cpp build_get_k/build_cpy_k dsv4 instantiations) + upstream get_k_rot; dropped dead build/set_input_k_rot wrappers whose llama_kv_cache callees upstream removed (declarations remain in llama-kv-cache-dsv4.h, unreferenced).
src/llama-kv-cache-dsv4.cpp | hunk9 | theirs | upstream pad_blocks args match merged dsv4_build_comp_plans signature.
src/llama-kv-cache-dsv4.cpp | hunk10 | theirs | is_overlap() replaces state_size > ratio (csa reserve plan).
src/llama-kv-cache-dsv4.cpp | hunk11 | theirs | is_overlap() replaces state_size > ratio (hca reserve plan).
src/llama-kv-cache-dsv4.cpp | hunk12 | theirs | is_overlap() replaces state_size > ratio (lid reserve plan).
