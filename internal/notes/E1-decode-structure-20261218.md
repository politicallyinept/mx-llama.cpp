# E1: decode structure work log (started 2026-12-18) - owner: "do not stop until parity or a blocker"

## Goal (parity with Quartz, measured on this host 2026-12-17, same cards/files/client run/uni.py)
| Qwen4-35B-A3B, 2 cards | Quartz a12f198 | ours (fleet config) |
|---|---|---|
| plain decode @2K (Q8_0) | 148.5 t/s | 93-94 (Q8_0), ~105 (Q4_0) |
| chat with MTP (Q8_0) | 230 | 104 (Q8_0), 116 (Q4_0) |
| 27B Q8_0 plain decode | 49.9 | 38.3 |
Prefill is within ~20% (not the E1 target). Flash-Next: Quartz unsupported.

## Known facts (do not re-derive)
- Plain Qwen4 decode step ~9.5 ms (TP2), ~10 ms one card: ~1433 kernels/token; dependent step ~1.65 us whether
  graph-replayed kernel or persistent-kernel barrier (run/ub/chain.hip); tiny kernels overlap neighbours (removing 159
  saved 0.1 ms); small mat-vecs floor ~3.5 us; Q4_0 mat-vec 240-440 GB/s; allreduce ~9.3 us x 80/token.
- Per decode token segments (TP2 trace): 30 GDN segments x 17 kernels, 40 MoE x 14, 10 attention x 27.
- DFlash2 verify of 5 rows ~20.6 ms vs plain step ~10.6 ms; MTP verify (3 rows) cost similar story.
- Quartz decode = one persistent kernel per card per round (qwen4_cycle.h, qwen4_verify_graph.h) with peer WRITES.
- Host rules: peer READS of another card's VRAM wedge cards 0-1 (never); peer writes fine; launch servers only via
  run/lib.sh up (cc-run.sh) under bin/cc-batch.sh; flock /root/gpu.lock; STOP file protocol; builds via bin/cc-build.sh
  (no server resident, >= 25 GB RAM); commit with -c user.name=Claude -c user.email=noreply@anthropic.com, list files,
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>; no model ids in commits; docs under internal/.
- Benchmarks: run/uni.py (2K/9K/18.5K + chat), run/basedec.py (plain decode 3 x 256 tokens), run/dfprof.sh,
  rocprofv3 traces via CC_WRAP (see run/pprof_base.sh); fleet config in internal/status/BEST-SETTINGS.md.

## Plan
1. Measure per-segment cost of a plain step and a 3/5-row verify (rocprof + untraced timing), find where the ~4 ms
   vs Quartz goes: kernel count x step cost, mat-vec efficiency, allreduce, host gaps.
2. Pick the biggest structural lever and implement it behind an env gate; A/B with uni.py/basedec, greedy identity.
3. Repeat.

## Log
### 2026-12-18 00:30 - step 1 measurements (Qwen4 Q8_0 plain decode, TP2, fleet env, cards 0,1)
- Untraced: 95.5-96.3 t/s = 10.4 ms/token. LLAMA_DEC_TIMING: graph build + submit ~1.0 ms/token on the host,
  overlapped with the GPU -> the step is GPU-bound (5289 graph nodes per 1-token graph).
- Kernel trace (run/e1trace.sh, out/prof-e1, card 0, last 256 tokens; traced wall 12.6 ms/token, busy 11.0 ms):
  | category | us/token | kernels/token |
  |---|---|---|
  | matvec (mul_mat_vec_q 294 x 9.4 us = 2751; moe_rowlane gate/up 80 x 16.5 = 1314; gcn_f32_mv_topk router 40 x 11.2 = 448; moe_dec8_down 40 x 10.0 = 400) | 5116 | 503 |
  | allreduce (k_broadcast_reduce, incl. peer wait) | 1863 | 80 |
  | small/other (bin_bcast, unary, norms, rope, set_rows, copies) | 1588 | 397 |
  | hc (hc_post_norm_n, hc_up_mix1, dsv4_hc_pre/post) | 1192 | 159 |
  | quantize (q8_1 of activations) | 761 | 205 |
  | attention (+ indexer/top-k) | 271 | 30 |
  | gdn (+ conv) | 248 | 60 |
- Quartz: 6.7 ms/token on the same model/cards. Bandwidth floor ~1.6 GB of Q8_0 weights per card per token ~2-2.5 ms.
- Reading: mat-vecs ~5 ms (ours ~310 GB/s effective) and ~1000 small kernels (~3.5 ms traced, maybe ~2.5 ms real)
  are the two blocks; allreduce ~0.75 ms real (9.3 us x 80).
- Matvec shapes per token (Q8_0, card 0): LM head 62080 rows 335 us (~400 GB/s); GDN qkvz 3072x2048 30 x 17.8 us
  (~375 GB/s); ~130-row x K=8192 (hc down/inject) 80 x 8.9 us + 128-row 40 x 6.3 us (~130 GB/s: 2-warp blocks, one
  row per block, the K loop serial - latency-bound); MoE gate/up moe_rowlane 80 x 16.5 us; MoE down dec8 40 x 10 us.
- Constraint: GCN mmvq uses 2 warps for ncols 1-5 on purpose (width invariance: batched greedy verify must be
  bit-exact vs width 1). Any geometry change must apply to all widths 1-5 of that shape together.
- Lever list (traced-time estimates; real gains ~60-80% of these):
  L1 hc down/inject matvecs: split K over more waves (all widths alike): ~0.5 ms
  L2 MoE gate/up for Q8_0: fused gate+up(+GLU) and better bandwidth (moe_rowlane_glu exists for K-quants only): ~0.6 ms
  L3 quantize_q8_1 launches (205/token): fuse into producers or let mmvq read f32: ~0.4 ms
  L4 small elementwise kernels (397/token) and hc ops (159): fusion: ~1 ms
  L5 allreduce (80 x ~9 us real): fewer / fused into producers: ~0.3-0.5 ms
  Sum ~3 ms of the 3.7 ms gap to Quartz. Order: L2, L1, L3, L4, L5 (measure after each).
### 2026-12-18 01:00 - first lever trials + the architecture question
- GGML_CUDA_MOE_DEC_KS=8 (expert K split 4 -> 8 waves): plain decode 95-97 vs 97-98 (KS 4), chat equal: -1%, rejected.
  Baseline for further A/Bs (run/e1ab.sh, Qwen4 Q8_0, 2 lane pairs swapped): basedec 97-98 t/s, 2K decode 94,
  chat 95-98.
- Quartz decode (MIT licence) is one persistent kernel per card per round: quartz/arch/qwen4/qwen4_cycle.h (5256
  lines) plus verify_graph/wide/engine (~7000 more), compile-time Qwen4 shapes, its own weight-pointer layout (qw),
  f16 KV and GDN state layout, and its own cross-card mailbox. Porting it = a second decode engine inside llama.cpp
  (bypassing ggml graphs for qwen4exp decode, our KV/state mapped to its layout): weeks, an owner decision.
  Decision for the owner (end of E1): incremental levers inside ggml (est. up to ~3 ms of the 3.7 ms gap) vs porting
  Quartz's cycle as a qwen4exp decode path. Proceeding with the incremental levers meanwhile.
### 2026-12-18 02:00 - L1 wide-K mmvq + L2 Q8_0 fused MoE gate/up (both kept, env-gated)
- L1 GGML_CUDA_MMVQ_WIDEK=8 (mmvq.cu): GCN, rows <= 512 (GGML_CUDA_MMVQ_WIDEK_MAXROWS) and K >= 4096
  (GGML_CUDA_MMVQ_WIDEK_MINK), no ids: 8 warps split K for every width 1-5 of that shape (the decision reads the
  matrix shape only; the q8nc LDS kernel is skipped for such shapes). Width probe (taskABC widthinv, copied to
  run/ub/winv): Q8_0 8192x260, 8192x256, 4096x512, 2048x256 at widths 2-5 vs 1 BIT-EXACT with WIDEK 0/4/8.
  A/B (run/e1ab.sh, 2 swapped pairs): basedec 96.5-99.0 vs 96.4-97.3, 2K decode 95.0/95.3 vs 93.7/93.5, chat
  97.5/99.0 vs 97.1/97.5: +1-1.5%.
- L2 GGML_CUDA_MOE_COAL_Q8=16 (moe-vec.cu moe_coal_q8_ls): Q8_0 decode gate+up+SwiGLU in one launch, 16 lanes per
  row on pairs of Q8_0 blocks (68 B, 4-byte loads), activation row in LDS; 128 blocks instead of 2 x 32. On top of
  WIDEK=8: basedec 101.0-102.4 vs 98.2-99.4, 2K decode 98.7/97.9 vs 95.4/95.3, chat 102.0/102.3 vs 98.9/99.3: +3-3.5%.
- Decode-path quality (new run/deckl.py via run/e1kl.sh: 24 prompts x 96 greedy tokens, top-20 KL over positions
  with identical context): base vs base on the other card pair 0.000000 (bit-identical), WIDEK=8 mean 0.0028 (max
  0.16), WIDEK=8+COAL_Q8 mean 0.0036 (max 0.35). (run/chatkl.py measures the first token after prefill only: it
  cannot see decode kernels.)
- Stack now ~102 t/s plain (10.4 -> 9.8 ms/token).
### 2026-12-18 03:30 - loads-first MoE gate/up, hc_up_mix1 q8 producer, host-gap measurement
- e1ab.sh: the greedy probe it ran needed 18K context (the lanes have 8K) and never wrote a file, so its "greedy
  DIFFER" lines were void; it now runs run/deckl.py on both lanes and prints the decode-path KL between them.
  BUILD_B=<dir> runs lane B on a snapshot build (build-snap: build-rccl/bin copied, RUNPATH rewritten in place).
- GGML_CUDA_MOE_COAL_Q8_PRE=2 (moe_coal_q8_pre): every weight load of the lane is issued before the activation row
  is staged in LDS (K = 64*NP*LPR exactly; Qwen4: LPR 16, NP 2). Bit-identical to moe_coal_q8_ls (deckl KL 0, 0/24
  diverged). basedec 103.6-105.7 vs 101.1-102.5, 2K decode 100.0/100.9 vs 98.3/97.7, chat 104.6/105.2 vs
  102.7/101.9: +3%. LPR 8/16/32 for moe_coal_q8_ls were equal.
- The same reordering in moe_dec8_down and hc_up_mix1 (unconditional, bit-identical): neutral (104 vs 104).
- GGML_CUDA_HC_MIX_Q8=1: hc_up_mix1 writes the q8_1 copy of its output (bit-equal arithmetic of quantize_q8_1) for the
  next quantized matvec within 32 nodes (the f32 router is passed over): 40 quantize launches per token removed
  (205 -> 165; the shared-expert input still quantizes separately), but decode unchanged (102.4 vs 102.4). Removing
  small kernels does not pay here (as the 2026-12-11 note found for 159 kernels: 0.1 ms).
- Where the step goes (LLAMA_SYNC_TIMING=1, new: host wait in llama_context::synchronize vs host time outside it):
  period 9.15 ms = host outside the wait 0.64 ms + wait 8.51 ms. LLAMA_DEC_TIMING: graph build 0.30 + compute-submit
  0.64 ms per token. Traced, the device idles ~0.7 ms between tokens and card 0 waits ~1.0 ms at the first allreduce
  of each token for card 1 (its submit comes after card 0's). The allreduce otherwise costs 9.3 us median (p5 8.0),
  80 per token = ~0.75 ms.
- So the remaining 9.6 -> 6.7 ms gap: ~0.5-0.7 ms host serialisation (sampling + build + submit before the device
  starts, and the second card's submit skew) and ~2.2 ms device time.
### 2026-12-18 05:00 - host side settled, MTP round profile, verify MoE down
- Host, clean medians (LLAMA_SYNC_TIMING / LLAMA_DEC_TIMING now print medians; the averages were inflated by the
  prompt rebuild in each window): decode() host 0.18 ms (build+inputs 0.03, submit 0.15: the whole-token graph
  replays, 23 us of launches), host outside the device wait 0.48 ms, wait 8.6 ms. Backend sampling (-bs): no change.
  Traced runs exaggerate host gaps a lot (rocprofv3 intercepts every launch): the ~1 ms first-allreduce wait and the
  2 ms verify submit seen in traces are not there untraced. GGML_META_T=1 / GGML_SCHED_TIMING per-split lines added
  for this (diagnostic only).
- MTP chat, new decode stack vs old (both MTP, Q4_0 drafter depth 2): chat 110-114 vs 105-107, 2K decode 134-140 vs
  127-134. Quartz: MTP chat 230 from plain 160 (1.44x); ours 1.12x. MTP round (traced, card 2): 904 rounds, 19.0 ms
  of kernels per round (plain step 10.8 traced): verify MoE gate/up 24 slots 45.7 us x 40, verify MoE down
  (moe_coal_q8_ls, 16 lanes per row on K 256 = 4 pairs: 12 of 16 lanes idle) 35.2 us x 40, allreduce 13.3 us x 81,
  3-column mat-vecs ~1.8x their 1-column cost (qkvz 34 vs 18.6 us, hc 11.5 vs 6.5), target LM head 286 us x 3 (the
  drafter reads it twice per round).
- GGML_CUDA_MOE_COAL_Q8_PRE now picks the lanes per row from K (down to 4: every lane gets a pair of blocks), so the
  verify down projection runs on the loads-first kernel with 4 lanes per row. Bit-identical (deckl 0). MTP, vs the
  previous build: 2K decode 139.0/143.9 vs 133.8/132.8 (+5%), chat 115.4/115.1 vs 113.1/113.9.
### 2026-12-18 06:30 - dense multi-column kernel (mostly refuted), router f16, where E1 stands
- GGML_CUDA_MMVQ_Q8W=1 (mmvq-q8w.cu): Q8_0 mat-vec for widths 1-5 with one arithmetic (pairs of blocks, loads-first,
  activations of all columns in LDS); widths bit-exact (widthinv: 2048x6144, 8192x260, 2048x2048, 4096x2048,
  2048x124160). Isolated (run/ub/winv/mvbench.cpp, one MI50, us per mat-vec, mmvq vs q8w): 2048x6144 18.3/21.0 (W1)
  25.0/28.1 (W3); 8192x260 6.5/8.7, 12.0/13.5; 2048x2048 8.5/9.8; 4096x2048 13.7/17.3; LM head 2048x124160 384/352
  (W1) 509/435 (W3). Untraced, mmvq at 3 columns costs 1.3-1.4x its 1-column time, not the 1.8x the trace showed.
  So q8w takes only >= 32768 rows (the LM head) by default.
- GGML_CUDA_ROUTER_F16=1: plain decode unchanged, decode KL 0.005 mean / 0.78 max (expert picks move): not used.
- With MTP, WIDEK + COAL_Q8 + PRE + Q8W + ROUTER_F16 vs WIDEK + COAL_Q8 + PRE: 2K decode 147.0/149.5 vs 143.1/141.2,
  chat 116.0/114.6 vs 115.7/110.4. Plain: equal (102-103 both).

## E1 status (2026-12-18) and the decision for the owner
| Qwen4-35B-A3B Q8_0, 2 cards | start of E1 | now (E1 additions) | Quartz |
|---|---|---|---|
| plain decode (basedec) | 95-98 | 102-105 | - |
| plain decode @2K (uni) | 93-94 | 98-101 | 148.5 |
| chat, no drafter | 95-98 | 103-104 | 160 |
| MTP 2K decode | 127-134 | 141-150 | 228 |
| MTP chat | 104-107 | 114-116 | 230 |
Where a plain token goes now (untraced): host outside the device wait 0.48 ms (server loop, sampling, 0.18 ms of
graph replay host work), device ~8.6 ms over ~1366 kernels: mat-vecs near their bandwidth for the large shapes
(qkvz 730 GB/s, LM head 700-770), the rest latency-bound mid-size kernels (hc chain ~22 us per half-layer, router
10.6 us, MoE 20-26 us, allreduce 9.3 us x 80) and ~700 small kernels. Each further incremental lever measured here
is worth 0-3%; removing small kernels outright is worth ~0 (HC_MIX_Q8: 40 launches, no change). The 2.9 ms plain /
~2x MTP gap to Quartz is the cost of running a token as ~1400 dependent ggml kernels; Quartz runs it as one
persistent kernel per card per round with fused phases and peer-write mailboxes, and its MTP verify costs ~1.5x a
plain step against our ~2x.
Decision (owner): (a) stop E1 at the incremental stack above; (b) port Quartz's qwen4 cycle (MIT) as a qwen4exp decode
engine inside llama.cpp (weeks: its weight layout, f16 KV + GDN state mapping, mailbox AR on peer writes only, MTP
verify path); (c) a middle road: a persistent fused "half-layer" kernel for the hc chain + MoE block only.
### 2026-12-18 08:00 - MTP round, untraced (chat, Q4_0 drafter depth 2, E1 additions)
- Acceptance 0.665 (~2.33 tokens per round); the Q8_0 drafter (mtp-Qwen4-35B-A3B-Q8_0.gguf, older weights) accepts
  0.60 and is slower (MTP 2K 128-132 vs 144-147): the fleet's Q4_0 newweights drafter stays.
- LLAMA_SERVER_TIMING / LLAMA_SPEC_TIMING / LLAMA_SYNC_TIMING (now bucketed by batch size and by the transition between
  two waits, medians): per round ~18.5 ms = verify decode+sync 15.0 ms (device wait 14.0, i.e. 1.63x a plain step)
  + drafter 2.05 ms (catch-up 0.41, 2 x (submit 0.23 + device 0.68 + sample 0.12)) + accept 0.6 + other 0.6. Host
  time between waits: verify -> catch-up 0.36, catch-up -> draft 0.99, draft -> draft 0.33, draft -> verify 1.03 ms.
- Quartz's whole round is ~10 ms (230 t/s at a similar acceptance), less than our verify's device time alone. The
  host trimming left (~2 ms per round: target sampling over 3 x 248K logits on the CPU, the drafter round trips) is
  worth <= 10%; the verify itself is the same structural cost as the plain step (MoE 24 slots, 3-column mat-vecs,
  ~1400 kernels).
