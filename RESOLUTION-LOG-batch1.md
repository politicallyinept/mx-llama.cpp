# Batch 1 resolution log (ggml-cuda files)
ggml/src/ggml-cuda/CMakeLists.txt | hunk1 | manual | kept ours q8_repack/*.cu glob; dropped our fattn-tile/mma globs (upstream ggml_cuda_fattn_instances now globs them filtered by GGML_CUDA_FA_QUANTS)
ggml/src/ggml-hip/CMakeLists.txt | hunk1 | manual | same as ggml-cuda CMakeLists (ROCM variant)
ggml/src/ggml-cuda/fattn-common.cuh | hunk1 | theirs | upstream fattn_normalize() already guards 0/0 fully-masked rows; our NaN guard is subsumed
ggml/src/ggml-cuda/mmvq.cu | hunk1 | manual | kept our q8_1 cache (ggml_cuda_q8_1_cache_acquire); adapted call to upstream new quantize_row_q8_1_cuda(x, type_src1, vy, ...) signature (src1->data/src1->type; old src1_d var removed upstream)
ggml/src/ggml-cuda/fattn-vec.cuh | hunk1 | theirs | upstream maskh base uses s31=mask->nb[1]/sizeof(half) (verified in launch_fattn), same stride our fork derived from nb31; keeps new indexed_bias/s32 terms
ggml/src/ggml-cuda/fattn-vec.cuh | hunk2 | manual | kept upstream if constexpr (!indexed_bias) wrapper, re-applied our row-stride fix j*s31 instead of j*ne11 (sequence-split fattn: ne11 is KV slice length, mask rows keep full width)
ggml/src/ggml-cuda/gated_delta_net.cu | hunk1 | manual | kept both includes: our gated_delta_net_chunk.cuh + upstream gated-delta-net-mma.cuh (both files exist)
ggml/src/ggml-cuda/gated_delta_net.cu | hunk2 | manual | took upstream signature (adds gdn_replay_args rep) + kept our chunked-kernel dispatch block; gated chunk path on rep.n_pend==0 (chunk kernel has no replay support); kept upstream TODO comment
ggml/src/ggml-cuda/quantize.cu | hunk1 | manual | merged template params: <typename src_t, int block_size> (upstream src_t templating + our gfx906 launch_bounds param)
ggml/src/ggml-cuda/quantize.cu | hunk2 | manual | launch quantize_q8_1<src_t, block_size> (our block_size constexpr kept, upstream src_t); dropped GGML_UNUSED(type_src0) (param removed upstream); also fixed our VEGA20 direct-launch call site outside conflict to quantize_q8_1<src_t, block_size>
ggml/src/ggml-cuda/topk-moe.cu | hunk1 | manual | kept our standalone-matching group_sums reduction + division (bit-exactness vs GGML_OP_DIV per our comment), added upstream norm_bias term; skipped upstream inv_sum micro-opt (conflicts with our intentional division)
ggml/src/ggml-cuda/topk-moe.cu | hunk2 | manual | kept our VEGA20 rows_per_block=1 tuning + added upstream warp_size var (used by common block_dims)
ggml/src/ggml-cuda/topk-moe.cu | hunk3 | theirs | comment-only difference on case 384
ggml/src/ggml-cuda/rope.cu | hunk1 | manual | merged template params: our clamped (clamped-grid loops in body) + upstream supports_mrope (mrope indexing in body); both used in common body
ggml/src/ggml-cuda/rope.cu | hunk2 | manual | upstream launch_block form, added our clamped param: <block_size, false, D, clamped, supports_mrope>
ggml/src/ggml-cuda/rope.cu | hunk3 | manual | same as hunk2 with has_ff=true
ggml/src/ggml-cuda/rope.cu | hunk4 | theirs | upstream launch_block(1024) replaces our manual 1024 launch; clamped still applied via constexpr in enclosing launch lambda
ggml/src/ggml-cuda/top-k.cu | hunk1-4 | manual | region rebuilt: kept our deterministic count/offsets/gather pipeline (upstream gather still uses atomicAdd for greater-than elements = launch-order-dependent permutation, our determinism fix not subsumed); adopted upstream launcher changes (block_cols computation + block_cols arg to upstream histogram kernel); upstream struct alignas(128)/4-field state and block_cols histogram kernel already in common context; our kernels use strided mapping consistently between count and gather
ggml/src/ggml-cuda/common.cuh | hunk1 | theirs | upstream moved ggml_cuda_graph/concurrent_event/stream_context to new graph.cuh (verified graph.cuh contains full defs incl. our uid/last_used_time and identical concurrent_event/stream_context); common.cuh keeps forward decls
ggml/src/ggml-cuda/common.cuh | hunk2 | manual | kept our pp_copy_stream meta stage-transfer members + all memory-pressure caps + our initializers; added upstream cublaslt_handles block
ggml/src/ggml-cuda/common.cuh | hunk3 | manual | kept our graphs_owner_disabled (MTP owner hook) + last_graph_eviction_sweep AND upstream next_graph_eviction_time/last_graph_use_time (upstream eviction redesign; unused members harmless)
ggml/src/ggml-cuda/common.cuh | hunk4 | manual | merged: declaration-only ctor (upstream moved definition to ggml-cuda.cu) keeping our copy_only default param
ggml/src/ggml-cuda/norm.cu | hunk1 | manual | norm_f32: upstream mul/add fused params + our clamped template param (body keeps our if constexpr loop-fold; merged body uses mul/add)
ggml/src/ggml-cuda/norm.cu | hunk2 | manual | took upstream load4/store4 helpers + T/vpt/do_vec-templated rms_norm_f32, inserted our clamped param before T_add
ggml/src/ggml-cuda/norm.cu | hunk3 | manual | our loop-fold ;; loops with upstream T-typed xc/dstc
ggml/src/ggml-cuda/norm.cu | hunk4 | manual | norm_f32_cuda: our clamped_tag lambda wrapping upstream 3-way do_multiply dispatch, norm_f32<...,clamped> + mul/add args
ggml/src/ggml-cuda/norm.cu | hunk5 | manual | rms_norm_f32_cuda: our clamped_tag lambda wrapping upstream rms_norm_f32_dispatch call
ggml/src/ggml-cuda/norm.cu | hunk6 | manual | rms_norm_mul_f32_cuda: our clamped_tag lambda opening + upstream mul_t/zero_packed prologue
ggml/src/ggml-cuda/norm.cu | hunk7 | manual | upstream add_t->type F32/T dispatch with our clamped first template arg
ggml/src/ggml-cuda/norm.cu | outside-conflict | manual | threaded clamped through rms_norm_f32_dispatch template param + RMS_NORM_LAUNCH macro + common add_t==nullptr call site (our fork clamped-grid correctness: kernel loops fold away only when grid not clamped)
ggml/src/ggml-cuda/mmq.cu | hunk1 | ours | kept our inline J-search loop (gfx906 VEGA20 J>64 CU-fill heuristic needs ids/ne01/nsm not available in upstream get_J_best helper); upstream helper still used by its other caller
ggml/src/ggml-cuda/mmq.cu | hunk2 | ours | kept our lazy workspace_nbytes/try_alloc allocs (memory-pressure chunking); upstream sized-alloc variant superseded, NVFP4 scale padding re-applied in hunk4
ggml/src/ggml-cuda/mmq.cu | hunk3 | ours | kept our q8_1 cache acquire + halving try_alloc loop; upstream single quantize moved into chunk loop
ggml/src/ggml-cuda/mmq.cu | hunk4 | manual | kept our dense chunk loop; adapted quantize_mmq_fp4/q8_1 calls to upstream new signature (x, type_src1, ids, vy, type_src0; src1_d removed upstream -> byte-offset src1->data), added J_best-1 NVFP4 scale padding (upstream fix), mmq_args tail -> (iter_ne11+J-1)/J tiles + fusion_device
ggml/src/ggml-cuda/mmq.cu | hunk5 | ours | kept our deferred lazy allocs (upstream eager ids_src1/ids_dst/tile_spec allocs conflict with try_workspaces halving)
ggml/src/ggml-cuda/mmq.cu | hunk6 | manual | kept our try_workspaces/reset_workspaces/cache-release/halving; replaced expert_bounds with upstream ggml_cuda_mm_id_tile_spec alloc, added J_best-1 NVFP4 scale padding
ggml/src/ggml-cuda/mmq.cu | hunk7 | manual | kept our chunked quantize calls, inserted upstream src1->type param in all 4 quantize_*_mmq_* calls
ggml/src/ggml-cuda/mmq.cu | hunk8 | ours | kept our per-chunk mmq launch (upstream single-launch replaced by chunk loop)
ggml/src/ggml-cuda/mmq.cu | outside-conflict | manual | adapted common-context to upstream APIs: src1_chunk byte-based void ptr (src1_d gone), mm_ids_helper new signature (tile_spec + J_best tile_width), MoE mmq_args expert_bounds->tile_spec, nchannels_y ne02->1 (upstream flattened-row layout), tail -> tiles+ne02, J_best, fusion_device
ggml/src/ggml-cuda/ggml-cuda.cu | hunk1 | manual | kept both: upstream mmq-few.cuh include + our q8_repack include and repack MoE fusion stats
ggml/src/ggml-cuda/ggml-cuda.cu | hunk2 | manual | kept upstream invalidate_cuda_graphs() + our alloc_impl(fallible) signature (body/wrappers already use fallible)
ggml/src/ggml-cuda/ggml-cuda.cu | hunk3 | manual | upstream lazy VA-space reserve with max_size shrink; our fallible OOM check re-applied against max_size
ggml/src/ggml-cuda/ggml-cuda.cu | hunk4 | theirs | kept upstream NCCL comm_init_rank; kept our comment (body still tries custom AR first)
ggml/src/ggml-cuda/ggml-cuda.cu | hunk5 | manual | kept our fusion-match helpers (should_fuse_mul_mat bias/scale, shared-expert matcher); adopted upstream bool return for ggml_cuda_mul_mat; repack branch returns false
ggml/src/ggml-cuda/ggml-cuda.cu | hunk6 | manual | kept our repack mul_mat_id hook (return false) + upstream scale_fold/fusion setup
ggml/src/ggml-cuda/ggml-cuda.cu | hunk7 | manual | kept our copy_from_host branch (HIP sync memcpy) + upstream dst-stream event sync before cross-backend copy
ggml/src/ggml-cuda/ggml-cuda.cu | hunk8 | theirs | upstream per-instance update_executable + cluster check; our HIP kernel-funcs-tracking branch (common context) adapted to new signature (instance.handle/cuda_graph/instance.kernel_funcs)
ggml/src/ggml-cuda/ggml-cuda.cu | hunk9 | theirs | upstream instance.handle re-instantiate on update failure
ggml/src/ggml-cuda/ggml-cuda.cu | hunk10 | manual | kept our 1760-line fusion block (rope+set_rows, rms_norm_mul_rope, gdn/ssm cache, topk_moe, relu_sqr, softcap, DSv4 gate fusions); renamed our dispatcher ggml_cuda_try_fuse -> ggml_cuda_try_fuse_fork (upstream now declares ggml_cuda_try_fuse in fusion.cuh/fusion.cu); common call site tries fork fusion first, falls back to upstream fusion.cu dispatcher
ggml/src/ggml-cuda/ggml-cuda.cu | hunk11 | theirs | upstream chunked-instances launch flow replaces our single-instance instantiate/launch fallback (our disable_due_to_memory path superseded by fallible allocs elsewhere)
ggml/src/ggml-cuda/ggml-cuda.cu | hunk12 | manual | upstream graph_reused/uid logic + our !g_cuda_outer_capture && !graphs_owner_disabled guard (MTP token-capture owner)
ggml/src/ggml-cuda/ggml-cuda.cu | hunk13 | manual | kept our shared-expert rotate + moe_weighted_reduction + topk_moe alloc-dep matching AND appended upstream consolidated ggml_cuda_fusion_add_alloc_deps call
ggml/src/ggml-cuda/ggml-cuda.cu | hunk14 | manual | kept our comm/token-capture proc-address entries + added upstream ggml_backend_comm_init_rank entry
ggml/src/ggml-cuda/graph.cuh | outside-conflict | manual | re-applied fork fields onto upstream structs: ggml_cuda_graph_instance.kernel_funcs (HIP tracking) + ggml_cuda_graph disable_due_to_memory/n_prop_checks/n_prop_resets/unstable_disabled and is_enabled() (referenced by merged ggml-cuda.cu); NOT in the 14-file batch list but required by it
