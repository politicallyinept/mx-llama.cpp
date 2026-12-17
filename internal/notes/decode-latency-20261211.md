# Decode on gfx906: where a Qwen4 token goes (2026-12-11)

Qwen4 35B Q8_0, two MI50s, `-sm tensor`, whole-token graphs replayed (GGML_GRAPH_DIAG shows tg-replay every token).
About 1,490 kernels per token per card, 10.6 ms per token; an engine with one persistent kernel per token
(gfx906-quartz) runs the same model at about 6.25 ms.

## Measured
- A dependent step costs about 1.65 us on one MI50 whether it is a kernel in a replayed HIP graph or a grid-wide
  barrier inside a persistent kernel (chain of 2,000 steps of 8-64 KB; separate launches 2.3 us). A persistent
  kernel only gains where it does more work per step.
- Removing 159 tiny kernels per token (scale, quantize) saved about 0.1 ms: they overlap their neighbours.
- Fusing two dependent kernels into one (HC exit + the next merged matvec, every block recomputing the exit)
  was slower (103.5 against 106.5 t/s): the fused kernel runs the matvec with far fewer waves.
- More blocks for a latency-bound kernel (hc_up_mix1 iterations 4 -> 2 -> 1) changed nothing.
- AllReduce of 8 KB between the two cards: 9.3 us after both lanes arrive (skew 0.1 us median). A flag-in-data
  protocol (GGML_TP_AR_LL) brings it to 9.1 us: the rest is the link.
- One-token matvecs: Q8_0 590-650 GB/s at 2048x2048 and larger, small shapes about 3.5 us, Q4_0 240-440 GB/s.
- Kernel times in rocprof overstate what fusing saves by 2-3x (neighbouring kernels overlap start and end).

## Gains kept (chat median, temp 0)
f16 KV instead of q4_0 (+5%), GGML_CUDA_MOE_VEC=0 (+7%), GGML_CUDA_MOE_DEC8 (+3%), GGML_TP_AR_LL (+1%):
91 -> 107 t/s.

## Shared expert on a second stream (tried, dropped)
The shared expert's gate/up/down chain ran on a second stream from the first routed MUL_MAT_ID, joined before the node
that reads its down projection, with allocation deps so the routed tensors (including the router's ids and weights,
which reach them as views) are not reused for it. Under -sm tensor the deps must go through
ggml_backend_cuda_fusion_alloc_deps: the TP layer calls only that, not the backend's graph_optimize. Without them the
shared expert overwrote the expert ids (illegal memory access). With them: greedy answers identical to the serial path,
no gain (chat 106.2 against 107.6 t/s). The serial branch is already fully overlapped on the GPU, or the second stream
costs what it saves.
Side finding: GGML_CUDA_MOE_DEC8 fell back in 11 of 40 layers, where the allocator put its output on its inputs; it now
adds its own allocation deps and runs in all 40.

## Flash-Next: repacked routed experts inside MOE_SHE (GGML_CUDA_MOE_CANONICAL=0 GGML_CUDA_REPACK_KQUANT=1)
Before: with the routed experts in the repack buffer the MOE_SHE fusion refused the layer, so the shared expert ran
unfused (about 210 more kernels per token): 80.3 chat against 85.5 canonical. Now MOE_SHE reads the routed gate/up
(Q4_K/Q5_K) and down (Q5_1) through rp_traits (moe_she_up_rp / moe_she_down_rp), shared expert unchanged.
4x MI50, -sm tensor, flash-next-tp4-q8wire:
- chat 85.2-85.5 (canonical 85.5), tg at 2K 78.5 (canonical 78.3): decode parity, not a gain.
- per kernel: down 13.1 -> 10.1 us (repacked Q5_1 wins), gate/up 15.2 -> 16.0 us (repacked K-quant loses a little).
  Lanes per row for gate/up (GGML_CUDA_MOE_SHE_RP_L): 16 17.1, 32 16.0 (default), 64 19.8 us. Four consecutive
  sub-blocks per lane (one scale load per 64 B) was slower, 19.0 us: one load instruction then spans 1 KB per row
  instead of 256 contiguous bytes; the kernel moves about 150 GB/s, so it is latency-bound, not byte-bound.
- accuracy, teacher-forced decode KL against canonical: mean 0.019, against the unfused repacked path 0.018. Noise
  floor for comparison: canonical MOE_SHE=1 against MOE_SHE=0 gives mean 0.015, max 0.58.
- prefill with the repacked experts is still 1334 against 2055 t/s at 2K, so the repacked config stays off.

## Flash-Next bartowski Q4_0 (tried, slower than UD-Q4_K_XL)
Bug found on the way: the repack buffer type sized canonical (non-repacked) quantized tensors as plain ggml_nbytes,
without the stock MATRIX_ROW_PADDING expansion, so the inherited init_tensor never zeroed a pad and MMQ/MMVQ read the
last row of any tensor with ne0 % 512 != 0 out of the next tensor's bytes. With this file the 640-wide Q8_0 shared
down projection hit a NaN-pattern neighbour: NaN on every prompt under -sm tensor (layer split was clean). Fixed in
q8_repack/buffer.cu; GGML_CUDA_NAN_CHECK=1 (with GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1) logs the first
NaN node per device, which is how it was found.
The file: Q4_0 experts (6 layers Q4_1 down), Q4_0 dense weights, shared experts Q8_0 or Q5_0. MOE_SHE now has a
generic variant (moe_she_up_g / moe_she_down_g) taking each weight repacked or canonical: Q4_0/IQ4_NL/K-quant gate/up,
Q5_1/Q4_0/IQ4_NL/Q4_1 down, Q8_0/Q5_0 shared. Fused against unfused: 65.5 -> 71.3 chat, KL mean 0.020 (floor).
Against UD-Q4_K_XL (4x MI50, flash-next-tp4-q8wire): chat 71.3 vs 85.5, tg at 2K 66.9 vs 78.3, pp 1760 vs 2055;
teacher-forced KL vs the Q4_K_XL distributions mean 0.19, 278/2048 top-1 flips.
Where the time goes (rocprof, us/token, Q4_K_XL -> Q4_0): dense Q4_0 matvecs 1950 -> 4120 (repacked Q4_0 rp kernel
against Q8_0 mmvq), the Q8_0-only HC fusions do not fire (about 2650 of fused kernels become separate ops), and the
expert kernels themselves are slower too: gate/up 658 -> 751, down 418 -> 524. Q4_0 does not help this model here.

## Flash-Next Q4_0 optimization passes (4x MI50, flash-next-tp4-q8wire, chat t/s at temp 0)
| step | chat | tg 2K | pp 2K |
|---|---|---|---|
| UD-Q4_K_XL reference | 85.5 | 78.3 | 2055 |
| Q4_0 as launched (production env has GGML_CUDA_REPACK_Q4_0=1) | 71.3 | 66.9 | 1760 |
| GGML_CUDA_REPACK_Q4_0=0 (canonical Q4_0: stock mmvq, hc_up_mix1 Q4_0 fires) | 81.5 | 73.8 | 1858 |
| hc_down_inject for Q4_0 hc_down + BF16 hc_inject weights | 92.4 | 84.9 | 1859 |
| direct canonical Q4_0/Q4_1/Q5_0 block dots, 4 lanes per expert-down row | 91.9-92.7 | 84.8-85.7 | 1862 |
Run-to-run spread is about +-1 t/s. KL against the unfused path: mean 0.016-0.021 at every step (floor).
- The Q4_0 file stores hc_*_inject as BF16 (F32 in UD-Q4_K_XL), which kept hc_down_inject from firing: the HC block
  split into an rp/mmvq matvec, a bf16 mul_mat_vec_f (1.7 ms/token), the unquantized post norm and extra quantizes.
  Fused, the Q4_0 hc_down_inject takes 600 us/token against 1119 for Q8_0: the one place int4 halved the time.
- GGML_CUDA_REPACK_Q4_0 must be 0 for this model. MX_PRESET does not override a variable that is already set, and the
  production env sets it to 1, so the launch has to pass GGML_CUDA_REPACK_Q4_0=0 explicitly.
- Not byte-bound: the expert kernels (gate/up 675, down 430 us/token) barely moved with direct loaders or launch
  shapes (GGML_CUDA_MOE_SHE_G_UP 0-3 all within noise), and the router with an f16 weight copy
  (GGML_CUDA_ROUTER_F16=1, opt-in) went 901 -> 805 us for half the bytes, no end-to-end change. These kernels run
  5-20 us each at 150-380 GB/s; fixed per-launch latency, not bandwidth, is what is left.

## Flash-Next Q4_0 prefill (pp2048, 4x MI50, GGML_CUDA_REPACK_Q4_0=0)
Prefill is GPU-bound on every card (the per-card kernel time covers the whole request). UD-Q4_K_XL ran its experts on
the gfx906 tile GEMM (gcn_kq4_gemm) and its dense Q8_0 on gcn_q8_gemm; Q4_0 fell back to stock MMQ for both.
| step | pp2048 t/s |
|---|---|
| UD-Q4_K_XL reference | 2055 |
| Q4_0, stock MMQ | 1862 |
| Q4_0 experts (gate/up) on gcn_kq4_gemm, nibbles expanded to int8 at the fetch | 1974 |
| + dense Q4_0 on the same kernel (K % 256 == 0) | 2023 |
| + the K-160 per-lane downs (Q4_0 and the 6 Q4_1 layers) with padded K | 2076 |
Perplexity, 12 x 2048 tokens: 3.5615 against 3.5564 on MMQ (+-0.074). Switches: GGML_CUDA_GCN_KQ_MOE_Q40,
GGML_CUDA_GCN_KQ_Q40, GGML_CUDA_GCN_KQ_MOE_Q4PAD (all default 1).
- A `break` in the GEMM's unrolled r loop (padding early exit, kept for Q5_1 only) halved the unpadded Q4_0 GEMM's
  speed (pp 2021 -> 1320): q4_0 / q4_1 fetch zero blocks with zero scales past k_valid instead.
- test-backend-ops: the dup=1 MUL_MAT_ID cases (repeated expert ids) fail for q4_0 and q8_0 and can fault the device,
  with or without these paths (stock MMQ); run the q4 sets with -p "type_a=q4_0,(?!.*dup=1)".
- LLAMA_PLE_SHARD=1 mirrored the 27 GB PLE table on every device under "replicate attention" (2 KV heads on 4 lanes):
  fixed in llama-model.cpp, but the direct-IO loader stages the whole table in host RAM (27 GB), which this 40 GB host
  does not have to spare. Not needed: the table stays in page cache (36 GB cached) and the gather is not the bottleneck.

## Flash-Next PLE table in VRAM (LLAMA_PLE_SHARD=1, now in the flash-next presets)
Three fixes made it work on the Q4_0 file (it was only ever run with the UD file's IQ4_NL table):
- llama-model.cpp: "replicate attention" (2 KV heads on 4 lanes) mirrored the table on every card (OOM); it keeps its
  row split now.
- getrows.cu: the masked gather (global row ids, each card keeps its own rows, zeros the rest) existed only for IQ4_NL
  and MXFP4; a Q4_0 table took the plain gather with global ids against the local slice and read far out of bounds,
  which hung warmup and wedged a card (host restart). dequantize_q4_0_n + the masked path for Q4_0, and an assert that
  stops any other sharded type instead of hanging.
- qwen4exp.cpp: the gather was built before the host token embedding, so on the devices it formed its own split ahead
  of the CPU one: two multi-device submissions per token (decode 84 -> 50 t/s, the late card's peers waiting in the
  allreduce). It is built after the token embedding when the table is on the devices.
Result (Q4_0, 4x MI50): pp2048 2076 -> 2120, tg 84.5 -> 84.2, chat 92.5 -> 92.5, KL vs the host table mean 0.0025.
Load needs the table in host RAM once (direct IO staging): lowest free RAM during load 11 GB on this 40 GB host, so the
batch RAM guard (12 GB) needs CC_RAM_GUARD_GB=4 for these loads; the launcher's own 5 GB floor stays. Afterwards the
table no longer sits in page cache.

## Qwen4-35B-A3B Q8_0: Q8_0 experts on the tile GEMM (prefill)
The Q8_0 experts prefilled on stock MMQ: gcn_kq_moe admitted no Q8_0, though gcn_kq4_gemm decodes Q8_0 for the dense
path. Admitted now (GGML_CUDA_GCN_KQ_MOE_Q80, default 1). TP2 (2x MI50), qwen4-tp2 preset, f16 KV, two lane pairs with
the A/B swapped: pp2048 2187 -> 2347 and 2170 -> 2351 t/s (+8%); decode unchanged (tg at 2K 98-99, chat 105-108, the
spread is the card pair). PPL 12 x 2048: 3.9092 vs 3.9068 on MMQ (+-0.082).

## Qwen4: the fused MoE block (GGML_CUDA_MOE_SHE) with 8 experts and Q8_0 experts (tried, slower, stays off)
MOE_SHE now takes 8 experts per token and canonical Q8_0 routed experts (gate/up/down). On Qwen4 Q8_0 TP2 it fires
(KL vs the preset path 0.017, the floor) but is slower: chat 106 -> 103, tg at 2K 99 -> 95.7, both lane orientations.
Per token its kernels cost ~150 us less than the preset path (fused gate/up mmvq + MOE_DEC8 + shexp_gate_add, about
2180 against 2025 us), but the allreduce wait grows 1539 -> 1818 us: the two lanes drift further apart at each sync.
The qwen4-tp2 preset does not set GGML_CUDA_MOE_SHE, so nothing changes by default.
Also measured: Qwen4 bartowski Q4_0 with today's Q4_0 stack is no faster than Q8_0 (decode +1%, prefill equal; kernel
time 9.74 vs 10.00 ms/token, the matvecs latency-bound and MOE_DEC8 Q8_0-only) at KL 0.17 vs Q8_0: stay on Q8_0.

## Qwen3.8-27B dense, two cards (-sm tensor, -b/-ub 4096, f16 KV)
Baselines (decode at 2K / chat / pp2048): Q8_0 37.2 / 37.3 / 620; Q4_0 repacked (production default) 48.4 / 48.7 / 604;
Q4_0 canonical 46.9 / 47.0 / 609. Q4_0 vs Q8_0: KL 0.043, 119/2026 top-1 flips (much closer than the MoE models' 0.17).
Per token (profiled): Q8_0 27.8 ms, its matvecs 20.1 ms at ~720 GB/s; Q4_0 21.5 ms, the repacked matvec ~640 GB/s;
both carry ~7.5 ms of everything else: 1818 kernels per token, ~1300 of them small (allreduce 2.3-2.7 ms, quantize
1.0, norms 1.1, adds and GLUs 1.4). Quartz plain decode on the Q8_0 file was ~50 t/s.
- The Qwen4 fusion knobs (TP_AR_LL=2, Q8_PRODUCE, MM_SCALE, META_FUSION_DEPS, GDN_CONV_DEC, FA_SEL): +1% (Q4_0
  49.1, Q8_0 37.6), KL 0.002: they mostly do not match this graph.
- Repacked Q4_0 dense gate/up + SwiGLU in one launch (the fused dense dispatch had no Q4_0 branch and the admission
  excluded it): 48.5 -> 50.0 decode, 48.7 -> 50.2 chat, bit-identical. GGML_CUDA_REPACK_Q4_0_FUSION=0 keeps three.
- Q8_PRODUCE skips repacked consumers and only HC producers call it: the add + rms_norm + quantize and the GLU +
  quantize producers for this graph do not exist yet.
- Fused decode prologue ADD -> RMS_NORM -> MUL -> q8_1 (add-norm-q8.cu, GGML_CUDA_ADD_NORM_Q8=1, default off): the
  q8_1 copy goes to the q8_1 cache entry of the next mat-vec, now also for repacked consumers (they quantize through
  the same entry) and past f32 consumers. Correct (KL 0.002-0.005 vs unfused), 8 us/row once every global load is in
  the first loop (32 us with the norm weight loaded behind the quantize reductions). rocprof: -1 ms of work per token
  on each card. Unprofiled decode: unchanged (Q4_0 50.2 vs 50.0, Q8_0 37.1 vs 37.2). rocprof inflates the small
  kernels this replaces to ~4 us each; under graph replay they cost about what the one-block fused kernel does. Small
  kernel fusions on this model are worth far less than the profile suggests.
- Where the 27B decode time is: ~400 weight mat-vecs per token at 640-720 GB/s (~13 ms of 20 on Q4_0), the rest small
  kernels and two allreduces per layer. The 41 Q8_0/Q6_K/Q4_1 mat-vecs of the Q4_0 file run at ~640 GB/s, the 96 f32
  ssm alpha/beta mat-vecs (5120x24 per card) at ~50 GB/s, latency-bound (~1 ms/token).

## Qwen3.8-27B MTP (draft-mtp, n-max 2, two cards)
Before: chat Q8_0 46.7 (plain 37.3, +25%), Q4_0 59.1 (plain 50.2, +18%); acceptance 0.66-0.68, ~2.36 tokens a round,
like quartz (2.35-2.73), but a round cost ~1.9x a plain step against quartz's ~1.3x. One Q4_0 round (profiled, ~41 ms):
verify of 3 tokens 33.9 ms (82%; a plain step is 21.5), three MTP head passes ~4.5 ms (each mostly the 248k-row Q6_K
output head), gaps ~2.5 ms. In the verify the repacked narrow-batch mat-vec (mul_mat_vec_repacked_nc, 2-3 columns)
took ~3x the single-column time: the lanes read every column's activation blocks from global memory, 36 B per column
per weight block, and three 5120-wide columns (17 KB) spill the 16 KB L1 (the gate/up mat-vec ran at ~370 GB/s).
- mul_mat_vec_repacked_nc_lds: all columns' activations staged in LDS per block, 16 lanes to a row, 64 rows to a
  1024-thread block (32 rows / 512 threads when the grid would drop under 2 blocks per CU), widths 2-4, q8_1
  activations (GGML_CUDA_RP_NC_LDS, default 3 = adaptive; 0 off). 8-row blocks were slower: the per-block copy then
  exceeds the weight bytes. Launch shape sweep without LDS (GGML_CUDA_RP_NC_GEOM 1-4): no better than the current rules.
  8704 x 5120 per card: 3 columns 68 -> 46 us, 2 columns 73 -> 43 us; nc total in the profile window 625 -> 487 ms.
  Q4_0 MTP: chat 59.2 -> 66.4, tg at 2K 61.9 -> 68.3 (both lane orientations), acceptance 0.659 -> 0.674.
- Fused gate/up/GLU at 2-4 columns on the staged mat-vec (mul_mat_vec_repacked_nc_lds_fused, dense fusion for the MTP
  verify, GGML_CUDA_RP_NC_FUSE=0 off): fires, same output, kernel time unchanged (both bandwidth-bound on the same
  weights: 387 ms vs 180 + 207 ms in the profile window), only the GLU launches go; chat 66.4 -> 66.6 (noise).
- Q8_0: its verify runs on the canonical mmvq at 2-3 columns, 1.58x the single-column time (verify 43.2 vs plain 27.8
  ms). Repacked Q8_0 (REPACK_Q8_0=1, STOCK_ACC=0) with the staged path (GGML_CUDA_RP_NC_LDS_Q8=1, default off): tg
  at 2K 50.1 -> 51.5, chat 46.5 -> 45.8: not a win, the canonical Q8_0 path stays.
- MTP status (2x MI50, chat temp 0): Q4_0 59.1 -> 66.6 (plain 50.2: +33%), Q8_0 46.6 (plain 37.3: +25%).
- MTP head bug: the catch-up decode after each verify (process_decode, batch logits all 0) built the qwen35/qwen35moe
  MTP graph with n_outputs == 0, where the 0-size out_ids is skipped, so the 248k-row LM head ran over every catch-up
  row and was discarded (~1 ms of a ~41 ms Q4_0 round). The head is now not built without output rows. Same output
  (acceptance counts identical). 27B TP2 MTP: Q4_0 chat 66.6 -> 69.5, tg at 2K 68.3 -> 77.3; Q8_0 chat 46.6 -> 47.9,
  tg at 2K 50.1 -> 54.3 (one lane pair each).
- Canonical Q8_0 at 2-4 columns with LDS-staged activations (mmvq-q8nc.cu, GGML_CUDA_MMVQ_Q8NC=1, default off): passes
  test-backend-ops (plain and gate+SwiGLU/GeGLU) but is no faster than the stock mmvq on 27B Q8_0 MTP (matvec time 1420
  vs 1395 ms in the profile window; the 8704 x 5120 gate/up at 3 columns 131 us, ~360 GB/s: canonical 34-byte blocks
  are only 2-byte aligned, and Q8_0's activations are no larger than its weights). Decode at 2K 54.5 -> 53.0.
- MTP status (2x MI50, n-max 2): Q4_0 chat 69.5, tg at 2K 77.3 (plain 50.2); Q8_0 chat 47.9, tg at 2K 54.3 (plain 37.3).
- Shape sweep of the staged 2-4 column kernels on repacked Q8_0 MTP (GGML_CUDA_RP_NC_SHAPE, default 0 = unchanged):
  32 rows x 32 lanes (3) is best: fused gate/up 218 -> 176 us (~534 GB/s), staged total -6%. Repacked Q8_0 MTP is only on
  par with the canonical path, and it needs non-default repack settings: not enabled.
- MTP round breakdown, LLAMA_SPEC_TIMING=1, 27B Q4_0 (~34 ms a round): verify + host accept ~30.5 ms (87%); draft
  phase 3.6 ms, of which GPU 1.4 ms and host ~2.2 ms (catch-up 0.5, two graph submits 0.64, sampling 0.16, syncs).
- How quartz gets > 2x from MTP (qwen35_cycle.hip, qwen35_mtp.hip): one persistent kernel per card runs a round end to
  end (verify of T rows, accept on device, MTP catch-up and drafts with on-device argmax merged across cards, no host
  sync); hand-written 2-4 row GEMVs that read each weight once for all rows; 3 drafts with an acceptance-adapted width.
  ~2.4-2.7 tokens a round at ~1.2x a plain step. Ours: ~2.36 tokens at ~1.7x. The verify pass is the gap.
- Fewer sync points per layer: the 2 allreduces per layer are inherent to the TP split; replicating the mixer to drop
  one would save ~1.2 ms of allreduce per token but add ~2.2 GB of weight reads per card (~3 ms). Not pursued.

## 27B Q4_0 MTP verify: where the 3-row pass costs more than a plain step
Profiled, 3-row verify 28.7 ms vs plain step 21.1: mat-vecs +4.7 ms, other small kernels +1.6 (193 get_rows + 192
buffer copies per verify: the GDN rollback snapshots, 4 per SSM layer, mostly rocprof-inflated tiny kernels), allreduce
+1.0 (3 rows of payload), GDN +0.3. The staged mat-vecs ran at ~535 GB/s: 8704 rows x 16 lanes is ~1.13 row-slices
per lane slot of the 60 CUs, so the last round of blocks ran nearly empty.
- Staged shape sweep (GGML_CUDA_RP_NC_SHAPE): 32 rows x 32 lanes best (staged total 491 -> 435 ms in the profile
  window); 64 lanes is pathological for the fused kernel (690 us/call). Now the default for both staged kernels.
- The staging floor lowered to half a 32-row block per CU (rows >= 960): attn_gate (3072 rows per card) and the like
  now stage too (staged total 435 -> 417 ms).
- End to end, 27B Q4_0 MTP n-max 2: chat 69.5 -> 74.0-74.9, tg at 2K 77.3 -> 81.7 (the floor is most of it; 32x32 vs
  64x16 ~1% at 2K). Plain Q4_0 decode is 50: MTP now +48% chat, +63% at 2K.
- Repacked Q6_K output head and attn_q (GGML_CUDA_REPACK_KQUANT=1) on Q4_0 MTP: chat 73.9 -> 75.3, tg at 2K 81.3 -> 78.7:
  mixed, left off.
- 27B Q8_0 MTP with repacked Q8_0 and the staged path (GGML_CUDA_REPACK_Q8_0=1 GGML_CUDA_REPACK_Q8_0_STOCK_ACC=0; the
  staged route for repacked Q8_0, GGML_CUDA_RP_NC_LDS_Q8, is now on by default): chat 48.0 -> 51.3, tg at 2K 54.4 ->
  59.9 (both lane orientations), pp unchanged, acceptance 0.681 -> 0.673, PPL (12 x 2048) 3.6967 vs 3.6961 canonical.
  The two repack settings stay a launch choice: STOCK_ACC=1 is the bit-identical-to-stock default for Q8_0.

## 27B Q4_0 MTP draft depth: why adaptive depth (p_min) halves chat speed
Sweep (2 lanes in parallel, tg at 2K / chat median):

| config | tg 2K | chat | acceptance | mean len |
|---|---|---|---|---|
| n-max 2, p_min 0 (current) | 81.5 | 73-74 | 0.658 | 2.28 |
| n-max 3, p_min 0 | **89.6** | 68.7 | 0.552 | 2.57 |
| n-max 4, p_min 0 | 74.1 | 56.4 | 0.447 | 2.76 |
| n-max 3, p_min 0.5 | 73.8 | 43.4 | 0.716 | 2.69 |
| n-max 3, p_min 0.7 | 67.5 | 37.2 | 0.862 | 2.70 |
| n-max 4, p_min 0.8 | 58.6 | 36.8 | 0.884 | 2.84 |

Cause: every change of ubatch width is a full llama graph rebuild plus a meta-backend re-split. llama reuses a graph
only when it is the last one the (single) scheduler allocated, and the meta backend keeps one compiled split state
(backend_ctx->uid). Adaptive depth varies the verify width 1..n+1 and the drafter catch-up width, so most decodes
rebuild: graph build 1.4-9.3 ms and compute-submit 1.5-5.6 ms per decode (LLAMA_DEC_TIMING) vs 0.29 / 0.7 ms when
reused. Each new shape also needs 2 warm runs + a token-graph capture (~45 ms) per KV padding bucket, which short chat
replies keep paying.
- Meta token-graph cache thrash: 8 entries; p_min 0.7 made 1065 captures (1049 evictions) vs 73 at fixed depth
  (GGML_GRAPH_DIAG). GGML_META_TG_CACHE=32 cuts it to 382 but changes neither speed number: the rebuilds dominate.
- Tried one scheduler per decode shape in llama_context (patch kept in internal/artifacts/sched-per-shape-wip-20261213.patch,
  LLAMA_SCHED_PER_SHAPE, default off). Aborts under -sm tensor: GGML_ASSERT(bcj.nodes[i]) in meta graph_compute. The meta
  buffer rotates two containers for per-device views of external views (stc_compute[2]); a rebuild for graph B drops
  graph A's views, so reusing A afterwards finds them missing. Needs per-graph view/split state in the meta backend
  before per-shape reuse can work.

### Per-shape schedulers + token-graph fast replay (follow-up)
- LLAMA_SCHED_PER_SHAPE=1 (needs LLAMA_GRAPH_RES_PER_SHAPE=1): one ggml_backend_sched per decode shape (<= 8 tokens,
  keyed on the gf_res_prev slot), so a width flip is a graph reuse instead of a rebuild. The earlier abort is fixed
  in the meta backend: a lookup that misses a per-lane slice (dropped by the stc_compute rotation) re-creates it from
  the tensor (ggml_backend_meta_buffer_simple_tensor).
- GGML_META_TG_FAST=1: a uid that differs from the last split one replays its complete token-graph capture directly
  instead of re-splitting first (single stage only). Captures are dropped when the meta temp buffers grow.
- Output-identical: temp-0 acceptance counts match the stock runs exactly in every config (3136/4763 at depth 2 etc.).

| config (both on unless noted) | tg 2K | chat t0 | chat t0.7 |
|---|---|---|---|
| depth 2, stock | 81.2 | 73.5 | 70.1 |
| depth 2, per-shape sched only | 81.9 | 74.6 | 71.2 |
| depth 2 | **82.1** | **75.5** | **72.4** |
| depth 3 | **90.1** | 69.7 | 67.1 |
| depth 3, per-shape sched only | 89.4 | 69.0 | 65.0 |
| depth 4 | 74.8 | 55.5 | 50.0 |
| depth 3, p_min 0.7 | 74.4 | 41.0 | 42.4 |
| depth 3, p_min 0.5 | 79.1 | 48.3 | 45.0 |

Depth 3 loses on chat because of acceptance there, not rebuild overhead. Per-token p_min stays slow: about ten
shapes rotate per KV padding step, each paying two uncaptured runs plus a capture. A round-level depth switch
(depth 3 while recent rounds accept everything, else 2) would keep two shapes per context.

### Q4_0 LM head for the MTP drafter
The 27B Q4_0 GGUF ships no nextn.shared_head_head, so each drafted token runs the target's Q6_K output head (995 MiB,
~80% of a draft step's weight bytes). internal/scripts/add_mtp_head.py copies a GGUF and adds
blk.<nextn>.nextn.shared_head_head.weight requantized from output.weight (Q4_0 by default, 682 MiB); the target
head is untouched, so target outputs cannot change. The new head is split by vocabulary like output.weight
(llama-model.cpp rule ahead of the MTP block mirror); mirrored it would cost each lane the whole head per token.
VRAM: +~340 MiB per card at TP2. Same-run A/B, per-shape sched + fast replay on both lanes:

| | tg 2K | chat t0 | chat t0.7 | acceptance | draft call |
|---|---|---|---|---|---|
| depth 2, Q6_K head | 81.8 | 75.1 | 72.2 | 0.658 | 3.48 ms |
| depth 2, Q4_0 head | **82.9** | **76.6** | **73.0** | 0.656 | 3.17 ms |
| depth 3, Q6_K head | 90.4 | 68.3 | 67.0 | 0.552 | 5.24 ms |
| depth 3, Q4_0 head | 88.8 | 70.9 | 66.1 | 0.551 | 4.83 ms |

Acceptance is unchanged; the draft step is 0.3-0.4 ms faster. Depth 3 moves are within lane noise (lanes swapped).

### Round-level draft depth, repacked drafter, all-int4 drafter (27B Q4_0 + Q4_0 draft head, per-shape sched + fast replay)
- LLAMA_MTP_DEPTH_LO=<d> (common/speculative.cpp): draft n_max after a round where every draft was accepted, else d.
  Works as a policy (mean len 2.42 vs 2.27) but is slow: 3:2 gave chat 56.7 vs 76.0. The target's verify width
  alternates and the target gets no per-shape scheduler (it runs pipeline_parallel); with one scheduler every flip
  rebuilds the 6279-node graph (1073 rebuilds vs 80, 2-4 ms each). Enabling per-shape schedulers for the target
  aborts in get_rows (invalid configuration): after the meta compute-container rotation, re-created slices of the
  recurrent rollback-cache views (cache_spk_l*) come back empty on every lane. Needs per-graph view lifetimes in the
  meta backend; the target stays excluded (comment in process_ubatch). Opt-in, off by default.
- LLAMA_MTP_REPACK=1: repack the MTP block like the trunk (it was kept canonical on the assumption that repacked is
  slower at draft width; it is not). Draft call 3.27 -> 2.82 ms, acceptance unchanged (3131 vs 3132 of ~4770);
  tg 2K 82.7 -> 83.8, chat 76.3 -> 77.6, chat t0.7 72.8 -> 74.3.
- GGML_CUDA_W4A4_DRAFT=1 (with LLAMA_MTP_REPACK=1): graphs of an MTP context carry GGML_CGRAPH_FLAG_MTP_DRAFT; their
  Q4_0 mat-muls take the W4A4 u4-activation kernels at every width (past GGML_CUDA_W4A4_MIN_TOKENS) and the q8_1
  fusions step aside. GGML_CUDA_W4A4_DRAFT_DEBUG=1 prints where each draft mat-mul goes: all 9 draft weights ran u4.
  Draft call 2.88 ms (int8 repacked 2.82), acceptance 0.652 vs 0.656; tg 2K 84.2 vs 82.3, chat 78.1 vs 75.8,
  chat t0.7 73.2 vs 72.6 (vs its own baseline lane). Same speed as the int8 repacked drafter within noise: draft
  steps are weight-read bound, and the u4 decode kernel is a plain 2-row/64-lane shape, not the tuned slice.

### W4A4 draft mat-vec tuning: no headroom
27B Q4_0 MTP depth 2, repacked W4A4 drafter, tg at 2K (one lane, sequential):
GGML_CUDA_U4_SHAPE 0 (2/1/2/64, shipped) 83.4, 1 (4/1/2/32) 83.8, 2 (8/2/2/32) 83.4, 3 (16/4/2/32) 83.3,
4 (32/16/1/32) 83.6, 5 (16/4/1/16) 35.3 (pathological), 6 (8/1/1/8) 81.5; GGML_CUDA_U4_NC_LDS=1 (LDS-staged u4 at
2-4 columns, mul_mat_vec_repacked_nc_lds_u4) 83.3. Acceptance identical in every config. The draft step is not
bound by its mat-vec kernel: per card it reads ~570 MB (the whole mirrored 228 MB MTP block + half the Q4_0 head),
about 1.4 ms of a ~30 ms round. Fewer bytes per draft step is the only lever left there (split the MTP block, or a
vocab-trimmed draft head).

### Target per-shape schedulers: still unsafe
- GGML_META_STC_DEBUG=<name>: traces per-lane splits at creation and re-creation. Re-created slices of the
  cache_spk rollback views match their originals (names are not unique; the empty [0,1] views are legitimate), so
  the get_rows abort is a stale reference: a compiled per-lane graph points at a slice object freed by a container
  rotation, whose memory now holds a different (empty) view.
- GGML_META_STC_EPOCH=1: a global epoch bumped on every container reset forces a full rebuild (no fingerprint skip)
  of any backend whose compiled state predates it. Did not fix it: with LLAMA_SCHED_PER_SHAPE=2 and
  LLAMA_MTP_DEPTH_LO=2 the server still died mid-chat (no error in the log this time). Left opt-in, unproven.
- Host-level observation, three times today: when a server on one GPU pair dies, the server on the OTHER pair logs
  "cleaning up before exit" (a shutdown signal) and hangs in a futex until a second TERM. Separate processes,
  disjoint GPUs. Avoid crash-prone configs in parallel lanes until this is understood.

### Splitting the MTP block across the TP lanes (LLAMA_MTP_SPLIT=1)
The MTP block was mirrored whole on every lane (each lane read all 228 MB per drafted token). Its attention/FFN tensors
carry trunk names, so the trunk split rules apply unchanged; nextn.* stays mirrored (head: own vocab-split rule).
27B Q4_0 + Q4_0 draft head, depth 2, LLAMA_MTP_REPACK=1, per-shape sched + fast replay, both lane orders:
mirrored tg 2K 83.6/83.7, chat 77.7/77.8, chat t0.7 73.8/74.2, draft call 2.79 ms;
split    tg 2K 86.8/86.8, chat 78.4/78.4, chat t0.7 74.8/75.0, draft call 2.52-2.55 ms; acceptance unchanged.
The two extra allreduces per drafted token cost less than the halved block reads save.

### Target per-shape schedulers, continued
- The abort is the get_rows of the recurrent replay branch (rep_cols over the cache_spk rollback views).
- Graph reuse did not check the replay mode (has_rep vs get_rs_replay()); now checked in every recurrent/hybrid
  can_reuse (output-neutral on the default path: depth-2 temp-0 acceptance 3131/4774 unchanged).
- GGML_META_STC_VALIDATE=1: compute-container entries carry a signature of the tensor they were made for and are
  re-created on mismatch (address reuse across rebuilt graph results).
- Neither, nor GGML_META_STC_EPOCH=1, nor all three together stop the abort (LLAMA_SCHED_PER_SHAPE=2 +
  LLAMA_MTP_DEPTH_LO=2 still dies within ~6 chat requests). Open.

### Quick probe: DFlash2 drafter on 27B Q4_0 (Qwen3.8-27B-DFlash2-Q4_K_M, --spec-type draft-dflash2)
Same harness, per-shape sched + fast replay, no DFlash-specific tuning:

| n-max | tg 2K | chat t0 | chat t0.7 | acceptance | mean len |
|---|---|---|---|---|---|
| 7 | 85.7 | 42.9 | 38.7 | 0.343 | 3.31 |
| 4 | 78.5 | 52.3 | 46.3 | 0.495 | 2.99 |

Longer accepted runs than MTP (3.31 vs 2.27 tokens/round) and near MTP's best at 2K (86.8), but chat is roughly half
of MTP's 78: the selector truncates the block at varying lengths, so the target's verify width varies every round,
the same rebuild/warm-up penalty that sinks adaptive MTP depth (target per-shape schedulers are still unsafe).
Worth revisiting once the target can keep a graph per verify width.

### Target per-shape schedulers: fixed (GGML_META_SRC_REFRESH=1)
Root cause, confirmed with GGML_META_CHECK=1: a meta re-split edits per-lane tensors in place (the gather re-points a
consumer's sources at a gathered copy or an aux view from a reused pool, zeroes get_rows row offsets, sets COMPUTE).
With one scheduler every graph is re-allocated, so its lane tensors are re-created pristine. A graph reused across
re-splits (one scheduler per decode shape) kept an earlier re-split's edits; the check showed lane sources of the
recurrent replay get_rows (cache_r/s/spk/spv/spgb views) and an attention K view pointing at stale objects, and the
5th chat request aborted. GGML_META_SRC_REFRESH=1 compares every lane tensor with a fresh registration before
partitioning and re-creates drifted ones: 20/20 chat requests clean (drift restored 9 times).
Same-run A/B, Q4_0 draft head, LLAMA_MTP_REPACK=1, LLAMA_MTP_SPLIT=1, fast replay; "target sched" =
LLAMA_SCHED_PER_SHAPE=2 GGML_META_SRC_REFRESH=1:

| config | tg 2K | chat t0 | chat t0.7 | acceptance | mean len |
|---|---|---|---|---|---|
| depth 2, drafter-only sched (previous best) | 86.3 | 78.2 | 74.7 | 3132/4772 | 2.27 |
| depth 2, target sched | 91.7 | 77.9 | 76.0 | 3132/4772 | 2.27 |
| depth 3, target sched | 98.5 | 73.9 | 69.0 | 3443/6244 | 2.55 |
| depth switch 3/2 (LLAMA_MTP_DEPTH_LO=2), target sched | **100.5** | 74.5 | 72.6 | 3325/5415 | 2.42 |
| DFlash2 n7, target sched (stock Q4_0 target) | 87.1 | 43.7 | 39.1 | 3946/11492 | 3.31 |
| DFlash2 n5, target sched | 81.0 | 51.8 | 47.9 | 3861/8323 | 3.34 |

Depth 2 + target sched is output-identical to the previous best (same acceptance counts) and the best all-round
config; the 3/2 switch is +16% on long contexts but -5% on chat. DFlash's chat deficit is not target rebuilds
(unchanged by the fix); next suspect is the drafter's own per-round cost on short prompts.

### The same stack on Qwen4-35B-A3B and Flash-Next
"New stack" = LLAMA_SCHED_PER_SHAPE=2 GGML_META_SRC_REFRESH=1 GGML_META_TG_FAST=1 GGML_META_TG_CACHE=32
LLAMA_MTP_SPLIT=1 (+ LLAMA_MTP_REPACK=1 on Qwen4), on top of each model's preset; MTP sidecars as before.

Qwen4-35B-A3B Q4_0 (MX_PRESET=qwen4-tp2, mtp-Qwen4-35B-A3B-Q4_0-newweights, two lanes, both lane orders):

| config | tg 2K | chat t0 | chat t0.7 | acceptance | mean len |
|---|---|---|---|---|---|
| preset, MTP n-max 2 | 73.3 / 72.8 | 92.2 / 88.2 | 93.1 / 91.4 | 3072/5046 | 2.14 |
| new stack, n-max 2 | **83.5** | **96.3** | **101.1** | 3072/5046 | 2.14 |
| new stack, depth switch 3/2 | 81.1 | 92.3 | 94.9 | 3219/5714 | 2.24 |

Outputs identical (same acceptance counts). The sidecar's block (blk.40 of 41, MoE) showed no sign of the repack or
split engaging (bit-identical drafts); the gain is the target-side scheduling. Its output head is already Q4_0.

Flash-Next Q4_0 (MX_PRESET=flash-next-tp4-q8wire GGML_CUDA_REPACK_Q4_0=0, four cards, sequential):

| config | tg 2K | chat t0 | chat t0.7 | acceptance | mean len |
|---|---|---|---|---|---|
| plain | 84.3 | 92.4 | 92.5 | - | - |
| preset, MTP n-max 2 (mtp-...-Q8_0) | 107.9 | 94.4 | 84.0 | 3098/4661 | 2.37 |
| new stack, n-max 2 | **126.4** | **102.4** | **96.6** | 3098/4661 | 2.37 |
| new stack, depth switch 3/2 | 119.5 | 82.7 | 87.3 | see log | |

Outputs identical again. The depth switch only pays on the 27B dense model; on both MoE models depth 2 wins.

Qwen4-35B-A3B Q8_0 (unsloth, MX_PRESET=qwen4-tp2, mtp-Qwen4-35B-A3B-Q8_0, two lanes, both lane orders):

| config | tg 2K | chat t0 | chat t0.7 | acceptance |
|---|---|---|---|---|
| preset, MTP n-max 2 | 106.1 / 97.6 | 92.8 / 93.1 | 87.2 / see log | 3061/5060 |
| new stack, n-max 2 | **128.7 / 124.2** | **97.9 / 102.0** | **96.4** / see log | 3060/5062 |

Acceptance within 2 of 5060 (not bit-identical on Q8_0: a draft-side switch engages on the Q8_0 sidecar).

### Qwen4 levers: draft file and the Q4_0 kernel path
New stack on every lane, MTP n-max 2, both lane orders where paired.
- Q8_0 target, draft file: mtp-Qwen4-35B-A3B-Q4_0-newweights (head Q4_0 273 MiB) vs mtp-...-Q8_0 (head Q8_0 515 MiB):
  tg 2K 132.8/132.8 vs 128.9/128.2, chat 110.2/111.3 vs 101.4/100.0, chat t0.7 103.7/103.7 vs 98.9/99.2;
  acceptance 0.656 vs 0.605, draft call 2.02 vs 2.32 ms. The newweights drafter is better trained as well as smaller.
- Q4_0 target (newweights draft), kernel path, same run:

| path | tg 2K | chat t0 | chat t0.7 | acceptance | verify gap |
|---|---|---|---|---|---|
| default (GGML_CUDA_REPACK_Q4_0=1) | 84.7 | 97.4 | 101.7 | 0.609 | 20.9 ms |
| GGML_CUDA_MOE_CANONICAL=1 | 101.7 | 105.5 | 106.8 | 0.622 | 19.8 ms |
| GGML_CUDA_REPACK_Q4_0=0 | **137.0** | 115.5 | 120.1 | 0.646 | 18.1 ms |
| both | 136.5 | **121.2** | **121.5** | 0.646 | 17.6 ms |

- Perplexity (corpus.txt, -sm tensor, MX_PRESET=qwen4-tp2): ub 2048 x24 chunks REPACK_Q4_0=1 4.476 +-0.076 vs
  REPACK_Q4_0=0 3.754 +-0.057; ub 4 x8 chunks 3.764 vs 3.776. The repacked prompt path (W4A4 "speed" profile: u4
  activations in the GEMMs from 128 tokens, DOT8=3) costs real quality on this model; the narrow paths agree.
  The canonical path is faster and more accurate here. Open: check the 27B Q4_0 prompt path the same way (its MTP
  runs above used GGML_CUDA_REPACK_Q4_0=1).

### Prompt-path quality: W4A4 int4 activations (GGML_CUDA_W4A4_PROFILE, default "speed")
Perplexity, corpus.txt, 24 chunks at ub 2048, -sm tensor:

| model | REPACK_Q4_0=1 (W4A4 prompt GEMMs) | REPACK_Q4_0=0 (canonical) | REPACK_Q4_0=1 + W4A4_PROFILE=off |
|---|---|---|---|
| Qwen4-35B-A3B Q4_0 | 4.476 +-0.076 | 3.754 +-0.057 | 3.770 +-0.058 |
| Qwen3.8-27B Q4_0 | 3.347 +-0.044 | 3.316 +-0.044 | 3.315 +-0.044 |

The loss is the u4 activations in the prompt GEMMs, not the repacked weights. Speed on the 27B best config
(depth 2, target sched): repacked+W4A4 pp 598 / tg 2K 93.2 / chat 78.2; canonical pp 597 / 73.3 / 59.0;
repacked with W4A4 off pp 169 / 80.2 / 77.8 (the repacked GEMM is only fast through the u4 path).
- Qwen4 Q4_0: run canonical (GGML_CUDA_REPACK_Q4_0=0, + GGML_CUDA_MOE_CANONICAL=1): faster and correct.
- 27B Q4_0: repacked decode is worth 27-33%; the W4A4 prompt path costs ~0.9% perplexity for no prefill gain over
  canonical. Getting both needs a fast q8_1-activation GEMM on repacked Q4_0 weights (today 169 t/s pp).

### 27B Q8_0 with the new stack (repacked Q8_0 env, Q8_0 file's own MTP head)
| config | tg 2K | chat t0 | chat t0.7 | acceptance |
|---|---|---|---|---|
| previous best (depth 2, no new stack) | 59.9 | 51.3 | 50.7 | 3210/4769 |
| new stack, depth 2 | 66.3 | 52.9 | 54.3 | 3210/4769 |
| new stack, depth switch 3/2 | 82.2 | 54.7 | 56.0 | 3408/5409 |
| new stack, depth 3 | 81.0 | **59.2** | **59.1** | 3513/6240 |
Unlike the Q4_0, the Q8_0 target's slower verify makes depth 3 pay on chat too. Best settings per model are kept in
internal/status/BEST-SETTINGS.md.

### Engine comparison, 2026-12-14 (latest Quartz a12f198, llmx bd8fc268; same client run/uni.py, cards 0-1)
Prefill = prompt tokens / time to first streamed token; decode after the prompt; chat = median over 6 prompts, temp 0.

| engine, 27B Q8_0 | prefill 2K | prefill 9K | prefill 18.5K | decode 2K | decode 9K | decode 18.5K | chat |
|---|---|---|---|---|---|---|---|
| ours (depth 3, new stack) | 607 | 574 | 547 | 79.3 | 77.0 | 62.5 | 57.8 |
| Quartz a12f198 (MTP default) | **688** | **725** | **702** | **120.6** | **116.2** | **114.0** | **96.0** |
| llmx bd8fc268 | load failed: hipErrorLaunchFailure in the tensor-group peer-sum check (see below) |

**Hardware event (00:55):** after llmx's load failure on cards 0-1 (`set_device failed with hipErrorLaunchFailure`),
cards 0 and 1 report N/A temperature/power/clocks and hold ~376 MB VRAM with no process attached; cards 2-3 read
normally. All GPU work stopped pending an owner check (a host restart cleared the last wedged card). llmx was run
with the production env bundle (HSA_FORCE_FINE_GRAIN_PCIE=1, custom-AR env); whether llmx's peer path conflicts with
that bundle is unknown. Remaining comparison runs (27B Q4_0, Qwen4 Q8_0/Q4_0, Flash-Next) not yet taken.

### Engine comparison, completed 2026-12-14 (after the host restart; llmx not re-run, see memory rule)
Same client (run/uni.py), same cards, one engine at a time, -c 20480 (or the engine's equivalent). Prefill/decode at
prompts of 2057 / 9063 / 18537 tokens; chat = median of 6 prompts at temp 0. llmx = its own published 0.3.0 figures
(ext/llmx/README.md, 4x MI50, **no drafter**), not re-measured here.

| model | engine | prefill 2K / 9K / 18.5K | decode 2K / 9K / 18.5K | chat |
|---|---|---|---|---|
| 27B Q8_0 (2 cards) | ours (depth 3) | 607 / 574 / 547 | 79.3 / 77.0 / 62.5 | 57.8 |
| | Quartz a12f198 (MTP) | **688 / 725 / 702** | **120.6 / 116.2 / 114.0** | **96.0** |
| 27B Q4_0 (2 cards) | ours (depth 2) | 581 / 577 / 552 | 86.2 / 74.3 / 72.8 | 79.6 |
| Qwen4-35B-A3B Q8_0 (2) | ours (newweights draft) | 1923 / 1894 / 1707 | 129.0 / 106.9 / 74.4 | 100.9 |
| | Quartz a12f198 (MTP) | **2868 / 2736 / 2931** | **227.2 / 212.4 / 199.8** | **225.8** |
| | llmx 0.3.0 published (plain) | 3139 @2K / 2736 @17K | 136.0 @2K / 134.9 @17K | serve 144.4 |
| Qwen4-35B-A3B Q4_0 (2) | ours (canonical) | 1945 / 1906 / 1707 | 123.4 / 130.5 / 92.2 | 112.1 |
| Flash-Next (4 cards) | ours Q4_0 (MTP) | 1592 / 1614 / 1482 | 112.9 / 94.9 / 86.5 | 97.4 |
| | llmx 0.3.0 published UD-Q4_K_XL (plain) | 2208 @2K / 1771 @17K | 84.0 @2K / 83.6 @17K | - |

Readings: Quartz's current release is far past its own docs (27B: 96 chat vs the 90-100 it documents; Qwen4: 226
chat with MTP alone). Our Qwen4 decode falls with context (129 -> 74) where Quartz and llmx stay flat (sparse
attention past ~2K keys); our prefill is 1.4-1.7x behind on Qwen4; on Flash-Next our MTP setup costs prefill
(1592 vs 2124 plain earlier today).

### MTP's cost to prefill (TODO item, 2026-12-14)
Same context (-c 20480), MTP on vs off, prefill t/s at 2K / 9K / 18.5K:
| model | MTP off | MTP on | cost |
|---|---|---|---|
| 27B Q4_0 | 587 / 581 / 544 | 580 / 562 / 545 | 0-3% (drafter replay 36 ms of a 3.57 s prompt) |
| Qwen4 Q4_0 | 2132 / 2127 / 1832 | 1890 / 1877 / 1511 | 11-18% |
| Flash-Next Q4_0 | 1889 / 1921 / 1708 | 1590 / 1600 / 1478 | 13-17% |
- LLAMA_MTP_DEFERRED_PREFILL=1 (the existing one-pass replay): HSA memory aperture violation on the 27B with the
  new stack; not usable. Did not move 2K prefill before faulting (562 vs 574).
- LLAMA_MTP_KV_ONLY_CHUNKS=1 (new, opt-in): multi-token drafter chunks store only the MTP block's K/V (and, for a
  QSA block, its index keys via build_qsa_sel(store_only)) and skip attention/FFN/head; skipped graph inputs are
  kept allocated (mask, k-pool selection inputs, out_ids). Acceptance unchanged (Qwen4 1724/2639 vs 1724/2640,
  Flash 1817/2448 vs 1820/2447). Prefill: Qwen4 +1-2%, Flash-Next +1% / +4.5% / +6.6%, Flash chat 95.5 -> 100.0.
- rocprofv3, Qwen4 Q4_0, 4 prompts: MTP adds ~300 ms GPU per card (~75 ms per 2K prompt) + ~40 ms host per prompt:
  drafter prompt GEMMs (gcn_kq4_gemm +164 ms), the first speculative round inside time-to-first-token (mmvq +258 ms,
  mostly the draft head), layout copies (cpy_scalar_transpose +32, concat_non_cont +22), quantize +20, attention +23.
- Remaining lever (owner decision): catch the drafter up on only the prompt's tail; flat cost, possible acceptance
  loss on long prompts, outputs unaffected.

### Qwen4 prompt path profile (TODO item, 2026-12-14)
Qwen4-35B-A3B Q4_0, canonical path, no MTP, rocprofv3 over 4 prompts (~1.9-2K tokens each), card 1, ~0.97 s per
2K prompt (2130 t/s). Share of kernel time:
- gcn_kq4_gemm 37.6% (dense + expert GEMMs, ~350 ms per 2K prompt)
- ggml_cuda_ar_p2p_kernel 23.2% (~210 ms per 2K prompt): 2 allreduces x 40 layers x 2048 x 5120 on a bf16 wire
  (already the P2P default above 128 KB) = ~1.7 GB over PCIe per prompt; link-bound.
- gated_delta_net_colthread 6.1%, moe_vec_q 4.8%, mul_mat_q 2.8%, rocBLAS Cijk 2.6%, flash_attn_tile 2.5%,
  gcn_q8x_quantize 2.1%, then many small ops (hc pre/post, bin_bcast, conv, copies) at 1-1.5% each.
Levers, rough size (targets: Quartz Q8_0 ~2870-2930, llmx published 3139):
1. 8-bit wire in the P2P allreduce kernel for prefill-sized payloads (the RCCL path has q8 wire; the P2P path
   only bf16): ~-100 ms per 2K prompt (~+10%), lossy, needs a perplexity check.
2. Overlap the allreduce with the next block's compute (split the ubatch into halves, reduce one while computing
   the other): up to the full ~210 ms (+20%+), structural.
3. GEMM efficiency: ~6 TFLOP-equivalent per card in ~350 ms is about a third of the MI50's int8 dot peak;
   kernel tuning, open-ended.
- LLAMA_MTP_PREFILL_TAIL=<n> (new, opt-in; server passes the prompt end via common_speculative_set_prompt_end):
  prompt chunks ending before (end - n) skip the drafter decode; their drafter cells are dropped and the last hidden
  row is carried as pending_h. With KV-only chunks on in both arms, n=2048:
  Flash-Next prefill 1604/1672/1576 -> 1653/1691/1721 (18.5K now equals MTP-off, 1708), acceptance 0.742 -> 0.702,
  chat 100.0 -> 101.1. Qwen4 prefill 1922/1945/1763 -> 1854/2004/1837 (2K: no chunk skipped, lane noise),
  acceptance 0.627 -> 0.598. Flattens the long-prompt growth of MTP's prefill cost at a draft-quality cost on long
  prompts; outputs unaffected. Opt-in; owner decision whether to deploy.

### Prefill allreduce (Qwen4 Q4_0, canonical, no MTP, 2 cards, prefill t/s at 2K / 9K / 18.5K)
| arm | prefill |
|---|---|
| bf16 P2P wire (default) | 2148-2166 / 2120-2126 / 1905-1906 |
| GGML_CUDA_AR_SKIP=1 (timing only, wrong results): the ceiling | **2768 / 2709 / 2388 (+28%)** |
| GGML_CUDA_AR_P2P_Q8=1 (new 8-bit P2P wire, 16-byte peer writes) | 1987 / 1969 / 1778 (-7%) |
| 8-bit wire + GGML_CUDA_AR_P2P_LARGE_BLOCKS=256 | 2007 / 1990 / 1799 |
| bf16 + GGML_CUDA_AR_P2P_LARGE_BLOCKS=256 | 2120 / 2098 / 1887 |
- The allreduce costs ~22% of prefill wall time, but not as link bandwidth: halving the bytes (8-bit wire, PPL
  3.7541 -> 3.7694) made prefill slower, and a wider launch helped neither wire. Each prefill AR moves ~21 MB
  (bf16) in ~2.6 ms against ~1.7 ms of pure transfer at the measured 12.5 GB/s; the rest is per-call
  serialization (the next layer waits on the sum) and card-to-card skew.
- The lever is overlap: split a prompt ubatch into two halves per layer and reduce one half on a second stream
  while the other computes (micro-batch pipelining in the meta backend). Ceiling +28% (2K prefill ~2770, near
  Quartz Q8_0's 2870 and llmx's published 3139). Structural change; not started.
- GGML_CUDA_AR_P2P_Q8 stays opt-in and off (slower); kept for a future bandwidth-bound case.
- f32 P2P wire (GGML_CUDA_AR_BF16_THRESHOLD=0, i.e. upstream's wire): 1817/1778/1627 and 1789/1762/1609 vs bf16
  2148/2109/1894 and 2162/2119/1902 (both lane orders): -15%. The fork's bf16 wire is a real win, so bytes on the
  link DO matter; the first 8-bit kernels lost because of uncoalesced access (each thread owned 128 consecutive
  values, so neighbouring threads' reads and PCIe writes were 512 B apart). Rewritten coalesced (thread = 4 floats,
  8 threads per 32-value block, shuffle amax, 4-byte packed writes); results below.
- **Coalesced 8-bit P2P wire (GGML_CUDA_AR_P2P_Q8=1): a win.** Qwen4 Q4_0 prefill 2K/9K/18.5K, both lane orders:
  2364/2320/2064 and 2346/2303/2053 vs bf16 2163/2121/1902 and 2163/2135/1919 (+8-9%); decode and chat unchanged
  (decode payloads stay under the 1 MB floor). 27B Q4_0 (MTP depth 2): 606/601/570 vs 575/570/542 (+5%),
  acceptance 0.733 vs 0.722. Perplexity: Qwen4 3.7694 vs 3.7541, 27B 3.3513 vs 3.3467 (both within error).
  Applies to 2-card tensor groups (the P2P path); Flash-Next's 4-card groups go through RCCL (preset q8 wire).

### Qwen4 prefill collectives (GGML_META_RUN_DEBUG, one 1771-token forward, 2 cards)
Producing node of each collective: hc_mixed (CONT, token-split join = all-gather) 74; ffn_out (ADD) 39;
linear_attn_out (MUL_MAT) 30; attn_output (MUL_MAT) 10. With MX_PRESET=qwen4-tp2's LLAMA_TP_HC_TSPLIT=2 the
hyper-connections run token-split: block outputs become reduce-scatters (GGML_TP_TS_REDUCE) and the mixed stream is
re-joined by all-gathers before attention/MoE, both on the RCCL path (ggml_backend_cuda_comm_ts_nccl): reduce-scatter
bf16 (q8_0 with GGML_TP_AR_QWIRE=1 GGML_NCCL_AR_WIRE=q8_0), all-gather f16 (q8_0 with GGML_TP_TS_WIRE=q8_0). The
Flash-Next q8wire preset sets those; qwen4-tp2 does not. The P2P 8-bit wire only covers the remaining allreduces.
- Qwen4 Q4_0 prefill with the 8-bit P2P wire, two more knobs (2K/9K/18.5K, vs the same config without them):
  + 8-bit RCCL wires (GGML_TP_AR_QWIRE=1 GGML_NCCL_AR_WIRE=q8_0 GGML_TP_TS_WIRE=q8_0): 2375/2320/2064 vs 2357/2308/2058;
  LLAMA_TP_HC_TSPLIT=0: 2303/2287/2065 vs 2351/2319/2071. Both no change.

### Overlap Step 1 implemented: GGML_TP_AR_OVERLAP=1 (closed, no measurable gain)
Meta backend (ggml-backend-meta.cpp, ovl_split): an AR subgraph whose last node is a large row-major F32 MUL_MAT
(>= GGML_TP_AR_OVERLAP_MIN_ROWS rows, default 512) runs as pre + row half A + row half B; A's allreduce runs on the
CUDA side stream (ggml_backend_cuda_side_stream fork/join, new proc "ggml_backend_side_stream") while B computes,
then B's allreduce on the side stream, and the compute stream joins before the next subgraph. Graphs using it are
not token-graph captured. 2-card groups only.
- Exact: Qwen4 Q4_0 perplexity 3.7694 with and without it (8-bit wire on; row halves keep whole 32-value blocks).
- Engaged: 40 of 155 AR subgraphs split per 1771-token prefill forward (linear_attn_out, attn_output).
- Hardware overlap confirmed by rocprofv3: 160 of 934 AR kernels ran concurrently with compute kernels (side queue),
  66.7 ms over 4 prompts (~17 ms per 2K prompt).
- Prefill (8-bit wire on in both arms, 2K/9K/18.5K): 2366/2327/2070 vs 2347/2308/2051 and 2347/2309/2061 vs
  2351/2318/2069 (both lane orders): within noise. Concurrent AR and GEMM slow each other; only 40 of 155
  collectives are eligible. Left opt-in, off. The fork/join machinery is the base for Step 2.

### Overlap: 27B dense check and Step 2 (row pipelining, GGML_TP_AR_OVERLAP=2) - 2026-12-14
**27B Q4_0 (MTP depth 2, 8-bit wire), server prefill 2K/9K/18.5K:**
- GGML_CUDA_AR_SKIP=1 (timing only): 648/648/616 vs 601/599/572 -> the allreduce ceiling on the dense model is **+7-8%**
  (Qwen4: +28% before the 8-bit wire).
- Step 1 (GGML_TP_AR_OVERLAP=1) did not engage in the 27B server graph ("0 of 128 AR subgraphs split"); its on/off
  pairs were A/A (607/611/581 vs 604/600/569, 601/606/580 vs 606/604/576). In llama-perplexity's graph it splits 65 of
  128.
**Step 1 profile, contention** (rocprofv3, Qwen4, side-queue AR concurrent with compute): gcn_kq4_gemm 470 -> 600 us
(+28%) when an AR runs beside it; the half-payload AR takes ~400 us. Overlap hides an AR at ~1/3 of its cost; Step 1
netted ~0 because AR(B) was never hidden (the next subgraph joined on it).
**Step 2 implementation** (ggml-backend-meta.cpp; design in DESIGN-prefill-ar-overlap.md):
- Row-wise AR subgraphs (Qwen4 FFN/MoE blocks with LLAMA_TP_HC_TSPLIT=0; the 27B's FFN) run as two token halves.
  Intermediates go to a per-lane scratch buffer (Qwen4 336 MiB, 27B 142 MiB per card) because the allocator's reuse
  inside the MoE block made 37 of 40 in-place splits unsafe (byte-range hazard check). Nodes read outside the subgraph
  stay in place. The next whole-split subgraph waits per half (side-stream marks) instead of joining.
- Engagement (2K ubatch): Qwen4 76 of 80 collectives split (36 whole, 40 last-matmul, 36 lazy); 27B 128 of 128
  (63 whole, 65 last-matmul, 63 lazy).
- Correctness: 27B perplexity 3.3513 = the 8-bit-wire baseline exactly. Qwen4 3.7491 vs 3.7700; KLD vs the same config
  without the split: mean 0.0234, same top 94.3% - the same as the baseline at -ub 1024 (0.0239, 94.0%), Step 1 for
  control 0.000000 / 100%. Lazy waits change nothing (3.7491 with GGML_TP_AR_OVERLAP_NO_LAZY=1). Reading: Qwen4's
  FFN kernels change numerics with batch size (not the row-lane MoE kernel: GGML_CUDA_MOE_VEC_MAX_AVG=31 gives the
  same 3.7491); the split itself is exact on the dense model.
**Step 2 prefill A/B** (server, 2K/9K/18.5K, both lane orders):
- Qwen4 Q4_0 (no MTP, TSPLIT=0, 8-bit wire): on 2301/2259/2057 vs off 2311/2292/2059; on 2285/2243/2039 vs off
  2322/2299/2078: **-1 to -2%**.
- 27B Q4_0 (MTP depth 2): on 591/597/581 vs off 601/590/571; on 587/600/567 vs off 605/603/564: neutral.
**Why (rocprofv3, Qwen4, 3 prompts + warmup, card 0, busy GPU time):**
| config | compute | exposed AR | busy |
|---|---|---|---|
| off | 3331 | 262 | 3593 |
| Step 2 | 3469 | 89 | 3558 |
| off, GGML_CUDA_GCN_GEMM_SPLIT=1 (no split-K) | 3216 | 301 | 3518 |
| Step 2, no split-K | 3408 | 85 | 3493 |
| Step 2, no split-K, no lazy | 3358 | 143 | 3501 |
| Step 2, no split-K, AR 16 blocks | 3473 | 113 | 3586 |
| Step 2, no split-K, AR 8 blocks | 3390 | 161 | 3551 |
| off, no split-K, AR 16 blocks | 3138 | 323 | 3461 |
- The overlap works (exposed allreduce 262 -> 85 ms), but the compute grows by about as much: half-batch GEMMs fall
  into split-K (gcn_q8_splitk_reduce 2 -> 83 ms), the hc_post_norm kernel at the head of each split FFN block runs
  ~2x slower next to the in-flight allreduce (90 -> 204 ms), and 6400 more launches.
- Fewer allreduce blocks do not reduce the interference (the GEMMs still slow, the allreduce gets longer): it sits in
  the memory/PCIe path (the peer's writes landing in HBM), not in CU occupancy. On MI50 an allreduce overlapped with
  compute costs about what it hides, so neither overlap step can pay on these models.
- **Step 2 closed** (opt-in GGML_TP_AR_OVERLAP=2, off). Side findings A/B'd separately: no split-K, 16-block AR.
- Side findings, server A/B (Qwen4 Q4_0 production config, 8-bit wire, prefill 2K/9K/18.5K): GGML_CUDA_GCN_GEMM_SPLIT=1
  (no split-K) 2335/2286/2028 and 2345/2298/2054 vs base 2358/2314/2057 and 2342/2304/2049: neutral.
  + GGML_CUDA_AR_P2P_LARGE_BLOCKS=16: 2270/2232/1996 and 2258/2215/1983: -3%. Both rejected; the profile-level
  differences above (single profiled run each) were within run-to-run noise.

## 2026-12-17 - D1: Qwen4 base decode gap - one card decodes almost as fast as two
Qwen4 Q4_0, BEST-SETTINGS env (incl. router NMAX), f16 KV, -c 12288, build-rccl. Plain decode = 256 tokens after a
short prompt (run/basedec.py, server timings); MTP = uni 2K/9K + chat. Two rounds with the cards swapped (run/d1tp1.sh):
| | plain decode t/s | MTP 2K prefill / decode | MTP 9K prefill / decode | MTP chat |
|---|---|---|---|---|
| 1 card (ROCm0 / ROCm3) | 99.5-101.5 / 102.0-103.1 | 1665 / 132, 1664 / 124 | 1611 / 124, 1613 / 125 | 105.4 / 107.2 |
| TP2 (ROCm2,3 / ROCm0,1) | 103.5-105.7 / 105.9-107.5 | 2177 / 155, 2165 / 138 | 2206 / 141 | 114.8 |
(The second TP2 MTP lane hit the compute-buffer replay fault fixed the same day, see the prefill notes.)
- TP2 buys only ~4-5% plain decode and ~8% MTP chat over one card (prefill +30%). At ~1.7 GB of active weights per
  token, 10 ms per token is ~170 GB/s effective: the step is bound by kernel count and latency, not bandwidth and not
  mainly by the allreduce (one card has none and is barely slower).
- Plain-decode profile (TP2, rocprofv3, card 0, 256 tokens): 1433 kernels per token. Per token: mat-vecs 372 launches,
  allreduce kernels 80 (2.7 ms traced, mostly waiting on the peer), quantize_q8_1 243 (0.9 ms traced; most are distinct
  activations - the q8_1 cache already shares identical ones), hc ops ~160, norms/adds/GLUs ~300. Traced 12.8 ms vs
  9.5 ms untraced; as recorded above for the 27B, small-kernel fusions recover far less than rocprof suggests.
- llmx's ~119 t/s plain decode (published figure) vs our ~105: the gap is per-step overhead. Closing it needs far fewer
  launches per token - a persistent per-layer or whole-step decode kernel as Quartz does (see D4) - not more tuning of
  individual kernels. D1 closed as analysed; no cheap lever found.
