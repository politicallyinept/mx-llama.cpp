# Forward Plan
**Date:** 2026-12-08 · Supersedes the 2026-09 plan (disposition table at bottom; the
verbatim September text is preserved in git history — parent of this rewrite).
State index: `docs/current_state.md`. Open-item canonical list: workstation
`~/workspace/MY-OPEN-ITEMS.md`.

## In flight
- **KV sweep** [per 2026-12-08 mission brief; no ledger pointer located — pointer UNVERIFIED].
- **i8narrow correctness closure** — m3-i8narrow-q40 gate-ON arm measured +19.5% pp4096 /
  +15.6% tg256, but gate-ON and control smoke outputs are degenerate repeats → NOT
  adoption-grade until greedy-identity + ≥80-token coherence probe closes on the current
  tip (build 13380). → MY-OPEN-ITEMS §97 addendum 86.
- **A2 DSpark KLD lane** — divergence reproduces at tip (greedy first-divergence token 1/3,
  spec live, acceptance 0.669/0.603); next session: KLD + upstream-control +
  kernel-routing-log; keep the ledger warning, do NOT un-flag; n-max 1 is not a remedy.
  → MY-OPEN-ITEMS §96 addendum 85.

## Goals (realigned with the owner 2026-12-17)
Where we stand (BEST-SETTINGS fleet section) vs the other MI50 engines (published or measured here):
| | ours | others | gap |
|---|---|---|---|
| Qwen4 prefill 2K / ~18K, 2 cards | ~2260 / ~2260 (Q4_0, MTP on) | llmx 3139 / 2736 (Q8_0, no drafter); Quartz 2868 / 2931 (Q8_0) | ~20-28% |
| Qwen4 plain decode, 2 cards | ~105 (Q4_0) | llmx 136 (Q8_0), Quartz 227 (Q8_0) | 1.3x / 2.2x |
| Qwen4 chat with drafter, 2 cards | ~117 (MTP) | Quartz 226 | ~1.9x |
| Flash-Next, 4 cards | Q4_0: plain decode 84, MTP prefill ~1770 / chat ~101 | llmx UD-Q4_K_XL: prefill 2208, decode 84; Llaminar UD-Q4_K_XL: prefill 2471, decode 149 plain / 201-221 MTP | decode ~1.8-2x vs Llaminar |
(A Q8_0 plain run of ours is needed for a like-for-like Qwen4 comparison with llmx and Quartz.)
Both decode leaders run persistent or per-layer cooperative megakernels with captured graphs (Quartz: one kernel per
card per token/round; Llaminar: per-layer megakernels). Our decode step is ~1400 small kernels per token and one card
is barely slower than two (D1), so the decode gap is launch/latency structure, not bandwidth.
Priorities now: (1) decode structure (E1 below), (2) prefill GEMM (P4), (3) drafter options (D3), (4) the deferred
redesigns (sparse decode, Flash-Next 3-head layout).

### E1. Decode engine: fewer, fatter kernels per step (new, owner go 2026-12-17)
**Status 2026-12-18: incremental levers done, owner decision pending** (internal/notes/E1-decode-structure-20261218.md,
"E1 status"): Qwen4 Q8_0 plain decode 95-98 -> 102-105, MTP 2K 127-134 -> 141-150, MTP chat 104-107 -> 114-116 with
GGML_CUDA_MMVQ_WIDEK=8 GGML_CUDA_MOE_COAL_Q8=16 GGML_CUDA_MOE_COAL_Q8_PRE=1 GGML_CUDA_MMVQ_Q8W=1 (in BEST-SETTINGS).
Parity (148.5 plain / 230 MTP chat) needs the Quartz-style persistent decode engine: options (a)/(b)/(c) in the note.
Target: Qwen4 TP2 plain decode ~105 -> 150+ t/s. Budget from the 2026-12-11 measurements (decode-latency notes):
a dependent step costs ~1.65 us whether it is a graph-replayed kernel or a persistent-kernel grid barrier, so ~1400
steps per token are a ~2.3 ms floor of a ~9.5 ms token (Quartz runs Qwen4 at ~6.25 ms); tiny kernels largely overlap
their neighbours (removing 159 saved 0.1 ms); small mat-vecs bottom out at ~3.5 us and Q4_0 mat-vecs run at 240-440
GB/s; the allreduce is ~9.3 us x 80 per token. Per decode token (TP2 trace, card 0): 30 GDN segments of 17 kernels,
40 MoE segments of 14, 10 attention segments of 27. So the lever is fewer DEPENDENT steps (merge independent mat-vecs
and the elementwise chains between them into wider kernels) plus faster small Q4_0 mat-vecs, not launch count as such.
Approach to scope first: per-layer fused decode kernels (one
cooperative kernel per layer segment between the two allreduces) recognised as fusion patterns in the CUDA backend, so
the ggml graph and the meta backend stay intact; measure kernel count and step time per segment type (GDN mixer,
attention mixer, MoE block) before writing kernels.

## Open TODO (rewritten 2026-12-16; context: BEST-SETTINGS.md, notes/prefill-compute-20261214.md,
## notes/research-review-20261216.md, workspace HANDOFF-REVIEW-2026-12-16.md). Ordered by owner priority: prefill at depth.

### Prefill (owner priority)
- [x] **P1. STEPPIPE: fixed, verified, measured - rejected (2026-12-16).** Default kernels instruction-identical to the
  pre-STEPPIPE build; with STEPPIPE on (no spills now) prefill is -7-8% (2 blocks/CU). Stays default off.
- [x] **P2. Profiled Qwen4 prefill at 21K (2026-12-16).** The depth cost is attention: flash_attn_tile 10.5 -> 93 us
  per token from 2K to 21K, computed DENSELY although QSA selects only top_k = 2048 keys per query (the selection is
  a dense mask; gfx906's tile kernel skips nothing but the tail). Indexer +8.7 us/token, top-k +3.6.
- [x] **P2b. Sparse attention at depth (done as P2d).** Measured 2026-12-16: QSA mask tile density is high (union of pooled
  selections), so a block skip in the tile kernel only saves ~31% of attention work at 21K (~+5-6% prefill). The full
  ceiling (~+16-19% at 21K) needs per-query sparse attention (each query reads its own 2048 keys); prior art: the CV
  fork's fattn-qsa-gcn (outside the working area - owner OK needed to read it).
- [x] **P2c. f16 KV cache for Qwen4: adopted in BEST-SETTINGS (2026-12-16).** Engages fattn-dense-gcn. With MTP:
  prefill +3-5% at 18.5K, chat +2-7% (Q4_0 and Q8_0, both lane orders). Fleet adoption is the owner's call.
- [x] **P2d. Sparse QSA attention: adopted in BEST-SETTINGS (2026-12-16).** GGML_CUDA_FA_QSA=1 + f16 KV: with MTP
  prefill 18.5K +9-11% (Q4_0 and Q8_0), 35K +21%; prefill now ~flat from 2K to 35K. Fleet adoption is the owner's call.
  Follow-ups: decode at depth (D2) still runs dense attention for 1-3 token steps (fallback T < 16) - a decode-width
  sparse path is the next lever there.
- [x] **P3. Chunkwise GDN prefill: closed, not in range on gfx906 (2026-12-17).** The graph-level chunkwise builder was
  removed upstream (ccd360f06); the in-tree chunkwise kernel needs MMA hardware. Production colthread is 6.5% of kernel
  time at ~18% fp32 peak; chunkwise needs ~2.75x the FLOPs and >50% fp32 peak to break even (f16 state would be
  needed to win; upstream splits it into bf16 hi + lo for accuracy). Best case ~1.5%, not worth a kernel.
- [ ] **P4. GEMM efficiency, deep-K shapes - scoped 2026-12-17, needs a dedicated redesign (owner decision).** The
  Q4_0 GEMM's K loop is LDS-bandwidth-bound by construction (512 dot4 vs ~592 LDS cycles per K step); more reuse per
  LDS byte needs a bigger per-thread tile, which must still fit 84 VGPRs / 3 blocks per CU (MINB=2 and STEPPIPE were
  -5-8%). Multi-day kernel project; details in the prefill notes (2026-12-17 02:55).
- [x] **P5. MoE routing (2026-12-17): router GEMM fixed for 9-384 tokens, fusion not worth it.** Route/count/scatter
  kernels are only ~1% of kernel time. The F32 router GEMM went to rocBLAS, 3-15x slow at 9-384 tokens:
  GGML_CUDA_MM_TILE_F_F32_NMAX=384 (mm_tile_f) adopted, +0.6-1.7% at 2K. Open: the full 2048-token router GEMM (rocBLAS
  ~3.6 TFLOP/s, ~2% of kernel time) - a tuned fp32 GEMM for M=256 K=2048 could save ~1%.
- [x] **P6. MTP prefill cost (2026-12-17).** LLAMA_MTP_EH_2D=1 (drafter projections as GEMMs, +3-4% with MTP) and
  LLAMA_CONV_STRIDED=1 (no transposed conv copy per GDN layer, +0.5-1%) adopted. Remaining MTP prefill overhead is the
  drafter's own KV pass (~13 ms per 2K prompt, needed) and host gaps.
- [x] **Cross-card sums: closed on this platform (2026-12-15/16).** Qwen4 compute is on par with Quartz; the gap is
  the TP sums. Results: q8 push wire +8-9% (adopted); PUSHEV exact but neutral; overlap Steps 1/2 neutral/negative;
  fused-epilogue FUSED=2 exact but -15% (SM remote writes too slow); PULL wedged a GPU pair; copy-engine D2D
  (FUSED=1/3) wedged a card and crashed the host twice - all three refused in code. Reopen only with new hardware or
  a new transport idea that uses SM-kernel remote writes only.

### Decode
- [x] **D1. Qwen4 base decode gap - analysed (2026-12-17).** One card decodes ~100 t/s, TP2 ~105 (MTP chat 106 vs
  115): the step is bound by ~1400 small kernels per token (~170 GB/s effective), not bandwidth or the allreduce.
  llmx's ~119 needs far fewer launches per token (persistent per-layer/whole-step decode kernel, see D4); no cheap
  lever. Details: notes/decode-latency-20261211.md (2026-12-17).
- [ ] **D2. Qwen4 long-context decode - profiled 2026-12-16.** Growth per token 2K -> 20K: dense decode attention +322 us,
  QSA top-k +310 us (fixed: one block per row at decode widths, 359 -> 218 us, exact), all-reduce +153, indexer +79.
  CV's sparse decode attention ported (GGML_CUDA_FA_SPARSE_GCN=1): attention kernel 381 -> 174 us/token at 20K but the
  compact + gather kernels eat it (632 -> 626): neutral, off. Remaining idea: picks-based list + kv_rows reads (~4% max).
  Old note: 129 -> 74 t/s from 2K to 18.5K (Quartz 227 -> 200, llmx flat ~135). Check
  whether verify/draft use the QSA index at depth. Shares the profiling of P2.
  2026-12-17: tried the sparse QSA prefill kernels at decode widths (GGML_CUDA_FA_QSA_MIN_T=1): inconclusive - the
  depth probe re-prefills 20K each request (recurrent cache not reused), so its t/s is prefill-dominated (7.9 vs 8.0);
  greedy differs, acceptance noisy. Needs a decode-only at-depth harness (one long request with many output tokens).
- [ ] **D3. Qwen4 + DFlash2 drafter (owner go 2026-12-17).** RadixArk/Qwen4-35B-A3B-Dflash2 converted to Q8_0 (workspace
  models/qwen4-dflash2/; converter fixed for the Qwen4 target vocab). Quartz runs this file at chat ~225 t/s here.
  Root cause of our poor acceptance found and fixed (2026-12-17 23:20): qwen4exp handed DFlash drafters an unweighted
  mean of the hyper-connection streams (upstream's shape fix); Quartz taps the layer's own mixed input after PLE and the
  attention hc mix. Now the default (LLAMA_QWEN4_DFLASH_TAP_MEAN=1 restores the mean): acceptance at position 1
  0.55 -> 0.71, mean accepted length 2.01 -> 2.61, chat 77 -> 95-100 at depth 4.
  Depth sweep with the fix (Qwen4 Q4_0, cards 0-3 lanes): MTP chat 116 / 2K decode 142; DFlash2 depth 2 chat 104, depth
  4 chat 100, depth 7 chat 70 but best on repetitive text (157 vs 140). Per round at depth 4: target verify of 5 rows
  ~20.6 ms (2x a plain step) + drafter forward ~6.4 ms. DFlash2 needs a cheaper multi-row verify (same work as E1)
  and a faster drafter forward before it can replace MTP; MTP stays the fleet drafter.
- [x] **D4. 27B round fusion: scoped (2026-12-17) - out of scope for this tree.** Quartz's decode is one persistent
  kernel per card that runs the whole model for the round's rows and verifies drafts on the device, synchronizing its
  blocks with a grid barrier (qwen35_cycle.hip ~2.3K lines + engine ~0.9K). That is a separate decode engine with its
  own weights layout and scheduler, not a fusion of ggml graph nodes; porting it means bypassing the graph for decode.
  Owner decision if wanted.

### Correctness / method (cheap, protect every item above)
- [x] **C1. Batch invariance - measured (2026-12-17).** Runs are deterministic for a fixed config. Qwen4 has a KLD
  noise floor of ~0.027 for ANY numeric change (ubatch split, summation order, 8-bit wire), with or without TP and with
  no PPL change; the dense 27B shows 0.0005. Likely near-tie router flips (MoE property). Not making kernels
  batch-invariant; method change: gate Qwen4 kernel changes on greedy identity + PPL ratio, KLD only above ~0.03.
- [x] **C2. Kernel differential tests (2026-12-17).** test-backend-ops with the Qwen4 preset kernels: MUL_MAT,
  FLASH_ATTN_EXT, TOP_K, ARGSORT, GATED_DELTA_NET, SSM_CONV, RMS_NORM, SOFT_MAX all pass; MUL_MAT_ID found a real bug
  (repeated expert ids -> GPU memory fault in our MoE id helper), fixed, 1108/1108. Rerun run/tbo.sh after kernel work.
- [x] **C3. Absolute baseline + second prompt (2026-12-17).** run/uni.py UNI_PREFILL_FLOOR (absolute floor check)
  and UNI_SHAPE=code (source-code prompts at 1.5K / 6K / 13K); used for the strided-conv A/B.

## Queued
- **taskL4 Q8_0 DFlash2 chat entry live load test** on build 13380 — QUEUED (separate GPU
  agent; not run as of 2026-12-08; do not claim it ran). Determines whether the draft-load
  OOM at `-c 65536` TP2 is binary-independent VRAM capacity or a real regression. If it
  fails again the entry stays out and that is documented as intentional.
  → `taskL4-LEDGER.md` §4.3/§4.5/§5.2/§7.1; `docs/reviews/REVIEW-LEDGER.md` 2026-12-08
  addendum.
- **B1 units audit** [per 2026-12-08 mission brief; no repo/ledger pointer found —
  details UNVERIFIED].
- **D5 config validator** [per 2026-12-08 mission brief; no repo/ledger pointer found —
  details UNVERIFIED].
- **Optional history rewrite** (filter-repo / metadata scrub) — optional; requires human
  approval before any push or rewrite.

## Standing constraints (still in force)
- Upstream-PR discipline: any upstream PR must be human-authored by the user; agents only
  prepare patches (ASCII style, no auto-PR). [carried from September plan]
- Every perf claim needs a measured baseline vs control; root-cause/verify first.
  [carried from September plan]
- Ledger discipline: BENCH.md + task-star LEDGERs are append-only historical records.
- Privacy-scrub rules of `0c7fa2328e` apply to every doc change (no LAN IPs, no home-dir
  usernames; `~` / REDACTED placeholders).

## Disposition of the 2026-09 plan (nothing deleted — each item marked)
| September-plan item | Disposition |
|---|---|
| Goal: tune fork for 123B-dense-ft-v2 q4_0 on 3× MI50, `-sm layer` vs `-sm tensor` | SUPERSEDED as a planning goal — program moved on; the layer-vs-tensor question was re-answered repeatedly since (BENCH §83 corrected TP matrix, §87 tensor sharding activated); measurement record lives in BENCH.md §30+ |
| Fixed facts (hardware, model arch, VRAM math, runtime env, cmake flags) | SUPERSEDED as planning inputs — historical rig/model facts; current fleet facts are in `docs/current_state.md` §1 |
| Repo state (Gitea master @ `1f4cdc5`, fork @ `50d5fdeb`) | SUPERSEDED — current lineage is `merge-int4-noquant-20261207` @ `114d7c1d83` (current_state §1) |
| DECISION: re-point Gitea master to fork `50d5fdeb` | DONE/superseded by later syncs — see BENCH §41 (post-upstream-merge baseline) and later merge records |
| Tuning lever 1 (mmq tile config for q4_0) | SUPERSEDED — Q4_0 repack/tiled-gate work shipped since (README flag table; MY-OPEN-ITEMS addenda 70–71) |
| Tuning lever 2 (q8_repack-style path for q4_0) | SUPERSEDED — same Q4_0 repack lineage; tile-table port measured neutral (BENCH §88) |
| Tuning lever 3 (`-sm tensor` viability) | SUPERSEDED — answered: tensor sharding activated with one-line fix, peer-write loses to RCCL ring (BENCH §87) |
| Tuning lever 4 (AllReduce / custom AR) | SUPERSEDED — custom AR active on fleet; bf16 wire port neutral at TP2; transport gap decomposed (BENCH §86, §89; addendum 85 CHECK 1) |
| Phases P0–P6 | SUPERSEDED — planning phases served their purpose; everything after them is recorded in BENCH.md (§30+) and the campaign LEDGERs |
| Constraints (upstream-PR authorship; measured baselines) | STILL IN FORCE (see standing constraints above) |
