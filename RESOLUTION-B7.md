# Resolution log — branch 7: merge 203d5381d1 into int4-profile (937c983260)

## scripts/ (add/add, doctrine 1)
- scripts/mtp_fixtest.sh: MERGED (hunk-level). MODEL line: kept OURS (int4-profile parameterized MODEL as required env var instead of hardcoded fleet path — real content change, no tokens to redact). Rest auto-merged.
- scripts/mtp_reverify.sh: MERGED. MODEL line: OURS (same parameterization). tree-dir line: THEIRS (/root/mx-123b-dense-ft — token-only dir-name difference, resolved to 203d5381d1 tokens).
- scripts/w4a4-attrib-dump.sh: THEIRS (WT path line differs only by fleet dir token mx-production-123b vs mx-123b-dense-ft).
- scripts/w4a4-attrib-kld.sh: THEIRS (same as dump).

## docs/ (doctrine 2: token-only -> theirs; content -> both/prefer-ours)
- docs/PLAN.md: THEIRS (all 5 hunks token-only: production-123B-v2<->123B-dense-ft-v2, Mistral-class-prod<->123B-dense-ft, gfx906-production-123b<->gfx906-w4a4 branch name).
- docs/current_state.md: THEIRS for all 14 hunks. 7 token-only per mapping; the other 7 are scrub-style differences of the same referents (qwen4exp/unnamed-community placeholders vs theirs ft-q38-2/FTQ38/TheDrummer-123B-dense-ft-v3/Qwen3.6-ffus-MTP scrub names) -> resolved to 203d5381d1 tokens for consistency with the pushed int4 branch. No profile-selector/seals content in conflict regions (verified by grep); int4-profile-unique records live in auto-merged regions and are preserved.
- docs/mtp-reverify-findings-2026-09-26.md: THEIRS (2 hunks: ours angle-bracket placeholder vs theirs altft filename; community-FT<->fine-tune-A).
- docs/upstream-merge-plan-20260926.md: THEIRS (5 hunks token-only).
- docs/w4a4-gauntlet-v2.txt: THEIRS (1 hunk token-only).
- docs/w4a4-kernel-notes.md: THEIRS (3 token-only + 1 scrub-style: community imatrix<->cfta i1).
- docs/BENCH.md: THEIRS for all 73 hunks. 49 token-only per mapping; the 24 remaining reviewed individually: all scrub-name/placeholder differences (local delegation LLM<->qwen3.8-flash-next, name-withheld lists<->scrub model lists, production-128B-128B<->123B-dense-ft etc.). No real content drift found (doctrine note: 1981 vs 1983 lines = token-swap line-wrap only). int4-profile-unique BENCH sections are in auto-merged regions, preserved.

## .gitignore / README.md (doctrine 3 special case: b6 reference + profile additions)
- .gitignore: OURS. b6 resolved == theirs; ours == theirs + 5-line seals ignore block (int4-profile addition). Ours preserves both sides.
- README.md: OURS (content-level decision). Ours = int4-profile W4A4/profile-selector user doc (its own record, doctrine 2b prefer-ours); theirs = synced-master README (banner+badges) which b6 took for the int4 branch. The two are disjoint documents; profile-selector documentation exists only in ours and must not be lost on the profile branch. Upstream README cosmetics (badges/banner) intentionally superseded by the fork README rewrite already present on the int4 lineage. No unredacted tokens in ours README (verified).

## code files (doctrine 3: ours base + admit upstream; theirs == b6-resolved state, verified b6 HEAD == 203d5381d1)
- q8_repack/buffer.cu: OURS (upstream diff int4-tip->theirs = 0; hunk = SUMW-plane repack_q40 branch, profile feature).
- q8_repack/repack-common.cu: OURS x4 (upstream diff 0; hunks = w4a4-profile.h init, resolved DOT8 read, SUMW converter wrapper, review note).
- q8_repack/repack-kernels.cuh: OURS x17 (upstream diff 0; all hunks profile/SUMW/u4 kernel additions).
- q8_repack/repack-common.cuh: OURS x3 (SUMW nbytes/geom/load_sw); upstream admissions (0xffffffffull dpp, new quantize_row_q8_1_cuda call) auto-merged outside hunks, verified present.
- q8_repack/mul-mat.cu: OURS x18 + THEIRS x1. The one theirs hunk = upstream quantize_mmq_q8_1_cuda 2nd-arg type_src1 admission at the stock fallback call. All other hunks = profile reads, SUMW template param/gates, K-split profile.
- q8_repack/mul-mat-id.cu: THEIRS hunk0 (b6-vendored expert-bounds mmid helper needed after upstream replaced mm_ids_helper with tile_spec) + OURS x4 (profile reads, SUMW gates).
- quantize.cu: THEIRS x8 (entire upstream refactor: convert.cuh include, bf16 quantize_load4, ggml_cuda_shfl_xor wrapper adoption incl. fork u4 kernels, quantize_launch_typed + new quantize_row_q8_1_cuda/quantize_mmq_q8_1_cuda signatures, 254-line few-row quantizers). Ours-vs-int4-tip diff for this file was a single comment line absorbed by the rewrite. Resolved file byte-identical to theirs (b6-verified).
- quantize.cuh: THEIRS (few-row declarations + fp4 signature admission; resolved == theirs byte-identical).
- include/llama.h: THEIRS (MXFP4 renumber 42->43 with F8_E4M3=42 canonical upstream, per doctrine; resolved == theirs byte-identical).
- ggml-hip/CMakeLists.txt: THEIRS (HIP>=6.3, fattn-tile/mma glob removal, ggml_cuda_fattn_instances; resolved == theirs byte-identical).
- ggml-cuda/CMakeLists.txt: MERGED. Kept int4-profile q8_repack *_test.cu FILTER block (4 lines, ours-only addition); admitted upstream fattn-tile/mma glob removal + ggml_cuda_fattn_instances (auto-merged). Other upstream bits (103 arch, dl, cublasLt) auto-merged.

## cross-checks
- Resolved-vs-ours-parent diff for the 11 conflicted code files == upstream-admission changes only (quantize.cu 502 lines = upstream 502; llama.h 236; mul-mat-id 190; buffer/repack-common.cu/repack-kernels.cuh identical to ours-parent).
- Profile additions intact: w4a4-profile.h includes x3, repack_sumw_plane_on gates (mul-mat 5, mul-mat-id 2, buffer 1), sumw-plane.h + w4a4-profile.h + seals/ present.
- fp4 call sites (mmq.cu, auto-merged upstream side) already pass src1->type: signature consistent.
- No conflict markers remain; git diff --diff-filter=U empty.
