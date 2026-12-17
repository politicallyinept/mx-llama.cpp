# Prefill compute profile (owner priority: prefill at depth) - working log, started 2026-12-14

Context: allreduce levers are exhausted (8-bit wire taken; overlap Steps 1/2 closed, see
DESIGN-prefill-ar-overlap.md). Remaining prefill gap: Qwen4-35B-A3B Q8_0 ours ~1.7-1.9K vs Quartz 2.7-2.9K t/s;
Qwen4 Q4_0 ours ~2.35K; 27B Q8_0 ours ~0.55-0.6K vs Quartz ~0.7K. This file is appended as work proceeds; the
newest entry is at the bottom. Harness scripts live in the workspace run/ dir (pprof_*.sh, kernel-trace analysis).

## Plan
1. Kernel-time breakdown per 2K prompt, production config, Qwen4 Q4_0 (2 cards): GEMM vs MoE vs GDN vs small ops.
2. Achieved throughput of the big GEMMs vs MI50 int8 dot peak; find the worst offenders.
3. Same for 27B Q4_0 / Q8_0 (dense, GEMM-dominated).
4. Pick levers by size; A/B each with run/uni.py both lane orders, perplexity where numerics change.

## Log

### 2026-12-14 15:45 - kernel breakdown, ours vs Quartz (Qwen4-35B-A3B Q8_0, 2 cards, 2K prompts, no drafter)
rocprofv3 kernel traces, card 0, totals over the same 4 prompts (one warmup + 3 x 2057 tokens), per prompt:
| category | ours (production, 8-bit wire) | Quartz a12f198 |
|---|---|---|
| dense GEMM (incl. our MoE expert tiles) | 461 ms | 265 ms (+ MoE GEMM 125) |
| collectives (allreduce kernels) | **279 ms** | **0** (no kernel, see below) |
| GDN | 63 | 81 |
| hyper-connection ops | 24 | 111 (its hc kernels include the hc matmuls) |
| MoE other (router, sort, reduce) | 23 | 87 |
| attention | 30 | 18 |
| quantize + small ops | 75 | 25 |
| **total kernel time** | **977 ms** (698 without collectives) | **713 ms** |
| launches | 7280 | 1212 |
Wall per 2K prompt (profiled): ours ~0.83-0.89 s, Quartz ~0.70 s.
**Finding: without the collectives our compute is about Quartz's.** The Qwen4 prefill gap is the cross-card sum.
How Quartz does the TP2 sum (quartz/arch/qwen4/qwen4_prefill.h exchange_combine, P2P link mode): each card's GEMM
epilogue writes its partial in bf16; each card records an event, the other card's stream waits on it (cross-device
hipStreamWaitEvent, no spinning kernel); the next kernel (k4_combine / k4_combine_mixnorm: residual + hc combine +
next mix-norm) reads the peer's partial **directly over PCIe** and adds both in card order. ~80 sums per forward;
k4_combine_mixnorm totals ~40 ms per prompt. Ours: a push kernel per collective (quantize, write to the peer inbox,
spin on a flag, add), 155 collectives with the qwen4-tp2 preset (74 are token-split joins), each billed with the
cross-card skew while it spins.
Note: profiling Quartz under rocprofv3 hangs it on shutdown after the trace is written; a second TERM clears it
(run/extp.sh does this now).
**Next:** a pull-mode allreduce in ggml-cuda (event sync, each card quantizes its partial locally, the sum kernel reads
the peer's copy directly), with LLAMA_TP_HC_TSPLIT=0 so every collective takes the P2P path (80 per forward).

### 2026-12-14 15:55 - pull-mode allreduce: first run WEDGED GPUs 0-1 (stopped; owner restart needed)
Implemented GGML_CUDA_AR_P2P_PULL=1 in ggml-cuda/allreduce.cu (opt-in, with GGML_CUDA_AR_P2P_Q8=1): per collective,
each GPU quantizes its partial into its own P2P inbox half (local writes), records an event; the peer stream waits on
it (cross-device hipStreamWaitEvent); a sum kernel on each GPU reads both inbox halves (its own locally, the peer's
over PCIe) and adds them in GPU order; reuse of a half waits on the peer's "done reading" event from two collectives
earlier. Expected bit-identical to the push 8-bit wire (a+b = b+a).
**Result:** the first llama-perplexity run (Qwen4 Q4_0, cards 0,1) hung at its first compute (GPU use 0%). After TERM
the process exited, but GPUs 0 and 1 lost their temperature sensors and kept 13 GB of VRAM: wedged. All GPU work
stopped, run/STOP left in place; the owner has to restart the host.
**Suspects** (not yet tested): (1) peer *reads* of the inbox, which is allocated hipDeviceMallocUncached (fine-grained,
uncached); the working push path only ever *writes* to the peer. Quartz reads the peer's partial in its own
allocations (qwen4_prefill.h exchange_combine) without trouble, so the allocation type is the first suspect.
(2) the cross-device event waits. **Do not re-enable** without an isolated test (a tiny standalone HIP program on one
pair: allocate like Quartz does, read the peer, then like our inbox) and the owner's go-ahead. Code left in place,
default off, with a warning comment.
**Status of the analysis (still valid):** Qwen4 prefill gap to Quartz is the collectives, not the compute (table above).

### 2026-12-14 16:05 - correction: Quartz never READS the peer; its GEMM epilogue WRITES the partial to the peer
quartz/arch/qwen4/qwen4_prefill.h gemm_part(): the row-parallel GEMM (p4_gemm, qwen4_gemm.h) gets C2 = the peer's
PEER[xbuf] buffer and its epilogue stores each bf16 partial tile twice: to the local PART[xbuf] and to the peer's
PEER[xbuf] (remote write, line ~125 `if (C2) *(pf_u32x4 *)(C2 + off) = v;`). Then exchange_combine: event record on
both cards, each stream waits on the peer's event (cross-device hipStreamWaitEvent), and k4_combine(_mixnorm) adds
the local PART and the local PEER (both local reads). Buffers: plain device allocations (alloc<>), peer access enabled.
So: (a) the transfer is fused into the GEMM and overlaps its compute; no separate pass, no spinning; (b) only remote
WRITES cross the bus, as in our working push path. This makes the pull path's remote READS of the uncached inbox the
prime suspect for the wedge; cross-device event waits are used by Quartz on the same cards.
**Design for the next attempt (needs the owner's OK after the restart):**
1. Safe first step: "push + event" - keep the push kernel's remote writes (quantize own partial into the peer's inbox),
   replace the flag spin with event sync (record after the push kernel, peer stream waits, then a local sum kernel).
   Removes the spinning kernel; only constructs Quartz already uses on these cards. Test on one pair alone, with a
   tiny standalone program first.
2. Bigger win (Quartz's): fuse the peer write into the producing GEMM's epilogue (gcn_kq4_gemm / mmq paths for the
   attention-out, linear-attn-out, ffn_out producers): the transfer overlaps the GEMM. Needs the meta backend to give
   the producing op a peer destination pointer; with LLAMA_TP_HC_TSPLIT=0 every collective is such a sum (80/forward).

### 2026-12-15 - push+event wire (GGML_CUDA_AR_P2P_PUSHEV=1): safe, exact, perf-neutral; step 1 closed
The 2026-12-14 "safe first step" is implemented and measured. Design: keep the push kernel's remote WRITES into the
peer's inbox (the only P2P construct production already uses), drop the in-kernel flag spin, and order the phases with
cross-device hipEventRecord/hipStreamWaitEvent: per collective and inbox half, push (remote writes only) -> event ->
sum kernel re-quantizes the local partial (deterministic, identical code to phase 1) and adds the peer's values read
LOCALLY. No remote reads anywhere (the PULL wedge suspect is never exercised). Two kernels per GPU per collective
instead of one; halves alternate with token parity with "peer done reading" back-pressure, mirroring the PULL branch.

**Isolated validation first** (standalone two-GPU harness, one pair, same ROCm runtime as production):
- event-only control (cross-device event waits, no remote access): 300 collectives, 0 mismatches.
- uncached inbox (hipExtMallocWithFlags, like the AR pipeline) + remote writes + local reads, alternating halves:
  600 collectives at 1/4/16 MB payloads, bit-exact vs a CPU reference modulo q8-sum FMA contraction (1-2 ulp;
  the reference models separate rounding), 0 transport mismatches. Wedge signatures checked between phases: clean.
- raw-HIP lesson: kernel-level peer access needs hipDeviceEnablePeerAccess (what vendors/hip.h maps
  cudaDeviceEnablePeerAccess to); the ctx-based enable API silently does not grant it to kernels.

**Exactness** (llama-perplexity, same corpus and flags as the 2026-12-14 legs, both TSPLIT modes):
- push ts2 3.7694, pev ts2 3.7694; push ts0 3.7700, pev ts0 3.7700 - identical to every printed digit, i.e. the
  path is bit-identical to the flag-spin q8 wire (same deterministic quantization, same phase-2 statement).
- Engagement now observable via one-time stderr markers in allreduce.cu: "arinit] p2p=1", "ar-pushev] engaged"
  (pev arm) vs "ar-q8push] engaged" (baseline arm) - confirmed in per-run logs. (GGML_LOG_INFO from this TU does
  not reach server/ppl logs; the stderr markers do.)

**Prefill/decode A/B** (server, uni.py at 2K/9K/18.5K prompts + chat median, single pair, ABA x2):
- prefill t/s push 2344/2352 vs pev 2345/2346 (2K); 2309/2303 vs 2298/2299 (9K); 2053/2057 vs 2057/2056 (18.5K)
- decode t/s and chat medians: all within +/-0.5% (noise). Zero ROCm errors / asserts in all arms; no wedges;
  cards healthy after every phase.

**Verdict:** the event-sync mechanism is production-safe and numerically exact, but step 1 alone moves nothing:
the spin and the event wait bill the same cross-card skew, so the wall time per collective is unchanged (the
second launch per GPU is hidden behind the wait). This closes the open question from the PULL post-mortem:
cross-device event waits between the two cards are NOT the wedge mechanism; remote reads remain the prime suspect.
Do not enable PUSHEV by default (neutral, extra launches); keep it as the validated building block for the
next attempt. The prefill gap to Quartz still lives in the transfer structure: fusing the peer write into the
producing GEMM's epilogue (overlap transfer with compute) and cutting the collective count per forward remain
the levers; see the 2026-12-14 design note (step 2).

### 2026-12-15 (later) - step 2 (GEMM-epilogue fusion, GGML_CUDA_AR_P2P_FUSED): implemented; exactness PASS, two perf findings, ONE WEDGE (stop-the-line; host restart needed)

Design (from the 2026-12-14 note): the producer op of each P2P AR closure writes a bf16 partial into a 2-slot
parity ring (own fuse_part slot, locally) and into the peer's fuse_inbox slot (remote write), the transfer
overlapping the producer's compute; the AR closure then only records producer-done events, waits for the peer,
and runs a local combine: out[k] = __fadd_rn(f32(own bf16), f32(peer bf16)) - the same two operands on both
GPUs (fadd commutes), so the pair stays bit-identical. No flag spin, no skew billing, no remote reads.

Implementation (env GGML_CUDA_AR_P2P_FUSED, default off; 7 files):
- allreduce.cu: fuse rings/events in the pipeline (plain cached cudaMalloc, 2 x fuse_cap bytes per GPU per
  kind, default cap 128 MB/slot, GGML_CUDA_AR_P2P_FUSED_BYTES), ggml_cuda_ar_fused_combine kernel,
  ggml_cuda_ar_fuse_arm/disarm exports (arm enqueues the ring-reuse wait on fuse_rd[peer][h]), fused dispatch
  branch ahead of the pull/pev branches (records fuse_ev after the lanes are enqueued, waits peer, combines,
  records fuse_rd + slot ker events, flips parity). Armed-but-not-engaged falls back to the normal path
  (the producer's dst always holds its F32 result, so the fallback is exact).
- common.cuh: per-context ar_fuse_* fields (dst/part/peer/ne/engaged), set by the arm proc, cleared by the
  pipeline after the collective and on every refusal path.
- gcn-q8-gemm.cu: gcn_kq4_gemm gains fuse_part/fuse_peer args (dense epilogue, per-element bf16 double-store
  at the same flat index as dst); launch site hands the ctx fields when dst == ar_fuse_dst, nsplit == 1;
  the MoE/split-K paths decline (fallback).
- binbcast.cu: k_add_f32_ar_fuse for the ffn_out ADD producer (contiguous F32+F32 gate).
- ggml-cuda.cu: proc ggml_backend_comm_ar_fuse_arm (lane lookup via comm_ctx->backends).
- ggml-backend-meta.cpp: proc lookup + the arm block at per_subgraph_dispatch (closure==AR, tps==2, not
  gathered, not ovl); refusal disarms all lanes. Token-graph capture is safe by construction: comm_ar_prepare
  refuses ne >= 32768, so prefill shapes never capture (they run per-subgraph dispatch, where the arm lives);
  decode keeps its captured graphs and is below the fuse_min gate anyway.
- bf16 conversions: __float2bfloat16 (RN-even) via bit helpers, identical on both cards.

**Bug found and fixed by the ppl gate (the gate worked exactly as designed):** the first arm handed the producer
its OWN inbox slot, so every write stayed local and each GPU summed its own partial with itself (PPL 13.03).
Fixed to fuse_inbox[1 - lane][h]; the fixed exactness leg then read PPL 3.7616 vs the BF16-wire reference
3.7518 and the q8 wire 3.7700 (TSPLIT=0), i.e. inside the bf16-partial band. Exactness: PASS.

**Perf findings (uni.py, TSPLIT=0, pair ROCm2,3, ABA x2):**
- Baseline q8 push (reference): 2304/2306 t/s at 2K, 2280/2281 at 9K, 2045/2059 at 18.5K prefill.
- FUSED=2 (direct per-element remote bf16 stores in the epilogue): 1930-1934 at 2K = **-16%**: uncoalesced
  2-byte peer writes strangle the GEMM instead of hiding behind its compute. The transport/combine machinery
  itself is cheap: with the remote stores accidentally all-local (the arm bug), the same arms measured
  2356/2356 at 2K (+2.2% = the spin/skew removal the design predicted).
- FUSED=1 (copy-engine variant: producer writes the LOCAL bf16 part only; the closure D2D-copies the peer's
  part into the own inbox via cudaMemcpyAsync after a cross-device event wait): **HUNG at the first fused
  collective** (ppl leg, 18 min at one combine; TERM left GPU2 wedged - see below). This is the exact
  construct the meta backend already warns about: with GPU_MAX_HW_QUEUES=8 (production env), cross-device
  stream waits on ordinary HIP events are not reliable for the dedicated memcpy path. Do not re-run FUSED=1
  in this form; if retried, invert the copy direction (push from the producer's own stream: local read +
  remote DMA write, as the competitor engine's qz_xcopy does on the source stream) with a post-copy event -
  the producer-side wait then never feeds a memcpy.

**INCIDENT (stop-the-line):** the FUSED=1 ppl leg hung; aborting it (TERM mid-collective with an in-flight
peer copy) left card 2 wedged: rocm-smi shows Temp/Power/clocks N/A, Perf unknown, ~13 GB orphaned VRAM on
card 2, and HIP enumeration is dead box-wide ("no ROCm-capable device is detected" from --list-devices under
the wrapper env). Textbook SMC wedge; no in-guest recovery exists. All GPU work stopped; STOP file removed;
no processes remain (only the llama-swap daemon, idle). OWNER DECISION NEEDED: host restart (a guest reboot
does not clear it). Fleet loads will fail until then.

**State / next steps (after the host restart):**
- Step 2 is committed as WIP (opt-in, default off; FUSED=1 hangs - do not enable; FUSED=2 is exact but slower
  than the q8 push as written). Nothing is enabled in any production/fleet config.
- The remaining lever for the prefill gap: vectorize the remote epilogue stores (stage the bf16 tile in
  shared memory, emit coalesced 128-bit stores to the peer - the competitor engine's epilogue does an
  LDS transpose so each thread owns 8 consecutive outputs per 16-byte store, and drops its group size for
  peer-writing GEMMs to hide remote-store latency with more concurrent workgroups). The +2.2% all-local
  measurement bounds the machinery overhead; a coalesced remote store is the missing piece.
- Re-verify engagement markers (ar-fuse] armed/combined) after any restart; the ppl gate caught the arm bug
  in one leg - keep it first in any future sequence.

## 2026-12-15 (main-fork agent): vectorized fused epilogue - built, exact, still -15%

The handoff task (vectorize the remote epilogue stores in gcn_kq4_gemm) is
implemented and measured. Design: bf16 partials staged through the DEAD aq LDS
buffer (64x64 bf16 is exactly its 8 KiB - zero occupancy cost, G3_MINB=3 kept),
one barrier, then each 8-row run of a column (the contiguous run in the
column-major-flat dst layout) leaves as one 128-bit store per ring; 16B
alignment gate with the per-element form kept as fallback; M-edge partial
groups scalar from the tile; MOE path untouched (returns before the epilogue).

- ppl exactness leg FIRST (W2): 3.7616 - bit-identical to the scalar FUSED=2
  reference. Mechanism correct.
- uni.py A/B, two lane orders (pev3.sh, TSPLIT=0, qwen4-tp2 pair ROCm2,3):
  fused-vec 1972/1901/1750 @2K/9K/18.5K vs push 2311/2283/2054; decode
  96.9/92.8/87.0 vs 96.9/93.3/86.8; chat 99.6-100.8 vs 101.4; rocm_err=0,
  no wedges, both orders replicate.
- VERDICT: -15% vs push. Coalescing recovered only ~2% of the scalar form's
  -16% (1930 -> 1972). The cost is NOT transaction count: it is the SM-issued
  remote write to the peer's CACHED memory itself. The all-local accident
  (+2.2%, 2356) shows the machinery is a net win; the remote write stream
  (~1.3 GB/forward) is the entire remaining gap.
- NEXT (the handoff fallback, W1 fix direction): source-side DMA push - the
  epilogue writes only the LOCAL ring (all-local speed class), a DMA engine
  copies local ring -> peer inbox asynchronously, post-copy event recorded,
  the combine waits on THAT (cross-device event waits on the compute stream
  are PUSHEV-proven safe; the combine reading peer CACHED memory is
  push-wire-proven safe). FUSED=1 as committed stays forbidden (W1).

## 2026-12-15/16 (main-fork agent): copy-engine D2D between the GPUs crashes the host (scrubbed summary)

(Condensed 2026-12-16 to keep host details out of the repo; the original entries with the raw machine-check
records stay in the workspace handoffs.)
Test_dma v1 AND v2 (standalone copy-engine D2D push between the two GPUs) hard-crashed the whole hypervisor host,
twice. Incidents by mechanism:
- SM-path remote access (PULL wedges aside): push wire, PUSHEV, test_pev, RCCL peer copies (SM kernels) - all
  safe, hundreds of cycles.
- FUSED=1: memcpy D2D queued behind a cross-device event wait - the wait deadlocked the queue before the DMA
  executed; TERM teardown wedged a card. Host survived (soft class, no machine check).
- test_dma v1/v2: the D2D memcpy EXECUTED - host crash both times, including v2 with the full abortable-spin
  protocol. The protocol protects against hangs and bad teardown, not against the DMA itself.
**Signature:** both crashes were an uncorrected, fatal machine check (same MCA bank, identical status word, on
different CPUs), logged by the next boot's MCE scanner; no IOMMU errors. The host journal of crash #2 shows the
chain: D2D push -> the GPU's command processor unrecoverable (queue preemption failure) -> the kernel
automatically resets the GPU (BACO) -> resetting the inconsistent card raises the fatal machine check -> host
death. The earlier soft wedges (e.g. FUSED=1, 2026-12-15 11:30) left no machine check.
**Consequence:** the escalation runs through the kernel's own recovery path, so no careful-test variant exists.
Copy-engine D2D between the GPUs is permanently closed on this platform: FUSED=1 and FUSED=3 are refused in
allreduce.cu (2026-12-16), not just default-off. Static gate: the workspace's bin/check_crossgpu_safety.sh
(K1 wait-feeding-memcpy, K2 peer D2D copy-engine = BLOCK, K3 unbounded spins, K4 teardown discipline).
The prefill result stays the q8 push wire (GGML_CUDA_AR_P2P_Q8=1, +8-9%). The vectorized aq-overlay epilogue
(FUSED=2, exact, -15%) stays in the tree. Correlation caveat: n=2, both immediately after executing D2D pushes;
no machine checks across all prior boots/campaigns.

### 2026-12-16 (review) - STEPPIPE as committed (a0a23c195) spilled in every launch; fixed, result withdrawn
- Code-object metadata (llvm-readelf --notes on the gfx906 code object in libggml-hip.so; no GPU needed):
  build-rccl and build-pev: gcn_kq4_gemm dense Q4_0/Q8_0 80-83 VGPRs, 0 spills (one MoE variant 3 spills / 16 B).
  build-sp (a0a23c195): every variant ~336-365 VGPR spills, ~0.9-1.2 KB scratch per thread. Cause: the pipeline was
  a runtime kernel argument, so its registers (the next step's raw data) were allocated in every launch, at
  G3_MINB=3's 84-VGPR cap. This is the "build-sp prefill ~8x below baseline" anomaly (not a CMake difference).
- The recorded STEPPIPE A/B ran inside that build (both arms ~250 t/s vs ~2300 in production: off 234-254, on
  253-260), so its "+4-9% at 9K/18.5K" is withdrawn: it only says the pipelined loop spills slightly less badly.
- Fix (2026-12-16): STEPPIPE is now a template parameter SP; with GGML_GCN_KQ_STEPPIPE unset the kernels compile
  statement-for-statement as before the change. The SP variants launch with 2 blocks per CU (G3_MINB=2's 128-VGPR
  budget). NOT YET BUILT OR MEASURED (a server was running at review time). Before any A/B: build, then check the
  code-object metadata - SP=false variants must match build-rccl (80/83 VGPRs, no spills), SP=true variants must
  show no spills. Note the v3 kernel's existing G3_GPF (next-step global prefetch at G3_MINB=2) is the same idea.

### 2026-12-16 19:30 - STEPPIPE fix verified in the compiled code (build-sp2 at 038770f64, no GPU used)
- Default (env off) gcn_kq4_gemm: all 43 variants have the same VGPR count, spill count and scratch as build-rccl,
  and are instruction-identical to build-pev (b1a64020b, pre-STEPPIPE) except one s_add_u32 PC-relative constant in
  the 15 i-quant variants (address of the codebook table, shifted because the code object now holds more kernels).
- STEPPIPE (SP) variants: 72-107 VGPRs, 0 spills, 0 scratch in all 43 (2 blocks per CU).
- The spill regression in a0a23c195 is closed. STEPPIPE itself is still unmeasured: next is an A/B on this build
  (absolute baseline first, ~2300 t/s at 2K on Qwen4 Q4_0), together with G3_MINB=2 on the same build (PLAN P4).
- build-sp (root-owned) still holds the spilling binary; use build-sp2.

### 2026-12-16 19:47 - STEPPIPE and G3_MINB=2 measured: both slower, both rejected
Qwen4 Q4_0 TP2, TSPLIT=0, 8-bit wire, no MTP; build-sp2 (HEAD 898aff05c) and build-mb2 (same + -DG3_MINB=2).
Absolute baseline sane: 2299-2322 / 2283-2305 / 2048-2082 t/s (known ~2304 / 2280 / 2045-2059).
| arm | prefill 2K / 9K / 18.5K | vs paired base | PPL |
|---|---|---|---|
| STEPPIPE (GGML_GCN_KQ_STEPPIPE=1), paired | 2107 / 2104 / 1911 | -8.4 / -8.2 / -6.7% | 3.7700 (exact) |
| STEPPIPE, solo lane (its pair's base failed to load) | 2099 / 2095 / 1901 | ~-9 / -8 / -7% vs known base | |
| G3_MINB=2, order 1 | 2180 / 2151 / 1953 | -6.1 / -6.7 / -6.2% | 3.7456 |
| G3_MINB=2, order 2 | 2178 / 2170 / 1956 | -5.6 / -4.9 / -5.0% | |
Decode and chat unchanged in every arm; rocm_err 0 everywhere; no wedges.
- STEPPIPE without spills is still -7-8%: its SP variants run 2 blocks per CU (95-107 VGPRs), and the lost occupancy
  costs more than the hidden load latency gains. Consistent with the November counters (issue/latency-bound at
  6 waves/SIMD) rather than the Dec 16 "global-load latency per K-step" hypothesis.
- G3_MINB=2 is -5-7% (the Dec 16 handoff's "+5-8%" did not reproduce; the catalog's -1.03% was closer in sign).
  For the v4 kernel it mostly lowers occupancy (dense Q4_0 80 -> 85 VGPRs = 3 -> 2 blocks/CU). Its PPL also moves
  (3.7456) because G3_MINB feeds the split-K heuristic (bpc), changing accumulation order.
- Decision: keep STEPPIPE default off (code stays, compile-time SP variant, harmless when off); G3_MINB stays 3.
  Any future pipelining idea for gcn_kq4_gemm must fit 3 blocks per CU (<= 84 VGPRs).
- Harness note: a llama-perplexity run that just exited can still show ~10 GB VRAM for a few seconds; spmb.sh's first
  `up` hit cc-run's VRAM guard (FATAL ... holds bytes VRAM). Drain VRAM before the first server after PPL legs.

### 2026-12-16 20:10 - P2: what grows with depth on Qwen4 prefill = attention computed densely despite QSA
rocprofv3 kernel trace, card 0, build-sp2, Qwen4 Q4_0 TP2 (TSPLIT=0, 8-bit wire, -c 24576), prompts of 2060 and
20930 tokens, each twice (run/pprof_depth.sh, run/depthprobe.py; trace run/out/prof-depth). Per token:
| | 2K | 21K | delta |
|---|---|---|---|
| wall | 417 us | 497 us | +80 |
| flash_attn_tile | 10.5 | **93.2** | **+82.7** |
| lightning_indexer_kernel_tile | 2.3 | 11.0 | +8.7 |
| gcn_kq4_gemm | 210 | 222 | +12 |
| top-k (radix + mask) | ~0.7 | ~4.3 | +3.6 |
| GDN, hc, MoE, everything else | | | ~0 |
- Attention per token grows ~9x for 10x context: it is DENSE. Qwen4's indexer top_k is 2048 keys (GGUF
  qwen4exp.attention.indexer.top_k = 2048), so past ~2K keys each query attends to at most 2048 (+ tail) keys.
- Cause: the graph turns the selection into a dense F16 mask (ggml_top_k_mask, [n_kv, n_tokens]) and on gfx906 the
  attention runs flash_attn_tile over all n_kv columns; it skips nothing but the trailing masked range (KV_max).
  The fattn "use_sparse"/KV indirection path belongs to the MMA (NVIDIA) kernels; kv_rows (src[5]) is not used by
  qwen4exp; GGML_CUDA_FA_SEL is decode-only (1 query) and needs f16 K/V (the configs use a q4_0 KV cache).
- **Lane (new P2b): block-sparse skip in flash_attn_tile** - for each (query tile x KV tile), skip the KV tile when the
  mask is -inf for every query of the tile (exact: a fully masked tile adds nothing to the online softmax). A per-tile
  "any visible" bitmap can be built from the mask in one cheap pass (like flash_attn_mask_to_KV_max does for the tail).
  Ceiling: attention back to ~its 2K cost -> ~80 of 497 us per token at 21K = **~+16-19% prefill at 21K**, more at
  longer contexts; nothing at <= 2K. Actual gain depends on how many KV tiles a query tile's union of selections
  touches (pooled selection, neighbouring queries share pools): measure that density first (a counter in the kernel
  or an offline pass over a dumped mask). Same mechanism likely explains D2 (decode 129 -> 74 t/s at 18.5K).
- Harness: rocprofv3 hung our own llama-server in its chained SIGTERM handler after finalizing (as with Quartz on
  12-14); a second TERM cleared it. pprof_depth.sh now sends it automatically.

### 2026-12-16 20:35 - P2b sizing: QSA mask tile density (GGML_CUDA_FA_MASK_STATS=1, new diagnostic in fattn.cu)
Qwen4 Q4_0, 21K prompt, per attention call (dev 0, 180 calls): fraction of the key tiles the tile kernel walks
(up to the last visible key of a query tile) that hold at least one visible key, at 8-token x 32-key tiles
(the gfx906 tile config for D=256 is ~8-32 tokens x 32-64 keys):
n_kv 4096: 1.00 | 6-10K: 0.89-0.93 | 12-16K: 0.67-0.76 | 18-20K: 0.43-0.51 (coarser tiles: higher).
Each query's 2048 selected keys come in pools spread over the whole context, so a tile's union of selections
covers most key tiles. Weighted by attention cost over a 21K prompt only ~31% of the attention work is skippable
at tile granularity: ~0.6 of ~1.95 s attention per 21K prompt -> **block skip ~+5-6% at 21K** (not the 16-19%
ceiling). The full ceiling needs per-query sparse attention (each query reads only its own 2048 keys).
- Prior art (RAG docs): the CV fork's fattn-qsa-gcn ("exact sparse QSA prefill", claimed +16%) lives outside the
  working area (owner OK needed to read/port). Our tree has CV's fattn-dense-gcn (D=256 GCN prefill attention,
  default ON) but it requires an f16 KV cache, so the Qwen4 configs (-ctk/-ctv q4_0) silently fall back to
  flash_attn_tile. A/B of f16 KV (dense-gcn engaged) vs q4_0 KV running now (run/fdgkv.sh).

### 2026-12-16 20:35 - f16 KV cache on Qwen4 engages fattn-dense-gcn: +2-5% prefill at depth, +4-6% decode
run/fdgkv.sh, build-sp2, Qwen4 Q4_0 TP2 (TSPLIT=0, 8-bit wire, no MTP, -c 20480), both lane orders:
| | prefill 2K / 9K / 18.5K | decode 2K / 9K / 18.5K | chat |
|---|---|---|---|
| q4_0 KV (flash_attn_tile), order 1 | 2333 / 2302 / 2072 | 97.2 / 93.3 / 87.2 | 101.3 |
| f16 KV (fattn-dense-gcn), order 1 | 2337 / 2346 / 2154 | 102.1 / 97.2 / 92.3 | 105.1 |
| q4_0 KV, order 2 | 2308 / 2286 / 2069 | 96.9 / 93.6 / 87.3 | 101.8 |
| f16 KV, order 2 | 2348 / 2359 / 2179 | 101.4 / 96.5 / 92.6 | 106.6 |
=> prefill +0-2% at 2K, +2-3% at 9K, **+4-5% at 18.5K** (grows with depth); decode +4-6%; chat +4-5%.
rocm_err 0. Engagement verified (GGML_CUDA_FA_DENSE_GCN_STATS=1): f16 lanes "dense-gcn FA port ACTIVE" (fallbacks only
for T < 64, i.e. decode/verify calls); q4_0 lanes 0 active, 2400 fallbacks "K/V type/shape".
- Config-only change: -ctk f16 -ctv f16 instead of q4_0. Cost: KV memory ~4x for the 10 attention layers only
  (Qwen4's GDN layers keep their recurrent state), small at these contexts. Quality: f16 KV is more precise than q4_0
  (the PPL references in this log already use the f16 default of llama-perplexity).
- Not yet measured with the MTP drafter on (BEST-SETTINGS' Qwen4 config) or on Qwen4 Q8_0; same mechanism applies.
- Attention is still dense (P2b): f16 KV + a sparse/skipping variant of fattn-dense-gcn is the follow-up.

### 2026-12-16 21:00 - f16 KV with the MTP drafter (BEST-SETTINGS configs, build-rccl): adopted
run/fdgmtp.sh, preset token split (RCCL), MTP depth 2 with the newweights draft, -c 20480, both lane orders.
| | prefill 2K / 9K / 18.5K, f16 vs q4_0 | chat f16 vs q4_0 | acceptance f16 / q4_0 |
|---|---|---|---|
| Qwen4 Q4_0 order 1 | 2106/2081, 2061/2046, 1877/1824 | 121.8 / 113.5 | 0.690 / 0.652 |
| Qwen4 Q4_0 order 2 | 2105/2044, 2077/2030, 1887/1809 | 120.2 / 114.8 | 0.641 / 0.661 |
| Qwen4 Q8_0 order 1 | 2015/2057, 2055/2020, 1884/1820 | 102.3 / 99.7 | 0.679 / 0.701 |
| Qwen4 Q8_0 order 2 | 2081/2058, 2051/2015, 1892/1804 | 105.5 / 103.9 | 0.690 / 0.654 |
=> prefill +1-3% at 2K/9K (one Q8 2K point -2%), **+3-5% at 18.5K**; chat +2-7%; acceptance moves both ways (noise);
MTP decode at depth noisy as usual. rocm_err 0. Smaller than without MTP (+4-5% at 18.5K) because the drafter's
prompt catch-up adds fixed cost. Adopted in BEST-SETTINGS for both Qwen4 entries.

### 2026-12-16 22:00 - P2d: sparse QSA attention (port of the CV fork's fattn-qsa-gcn) - +8-10% prefill at 18.5K
Code (GGML_CUDA_FA_QSA=1, default off): ggml/src/ggml-cuda/fattn-qsa-gcn.cu/.cuh (CV's builder unchanged, attention and
combine templated on G = query heads per KV head: CV 12, Qwen4/TP2 8 -> 2 heads per 16-lane group, 32 rows per block),
new qsa_expand (our TOP_K_MASK picks -> per-token cell lists), dispatch at the top of ggml_cuda_flash_attn_ext when the
mask is (a RESHAPE of) a TOP_K_MASK, and alloc deps keeping the TOP_K_MASK inputs alive up to the attention
(ggml-cuda.cu fusion_alloc_deps; the meta backend runs that hook when GGML_CUDA_FA_QSA=1). Needs f16 K/V (P2c).
Code objects: qsa_attn<8> 105 VGPRs, 0 spills; builder 117 VGPRs, 0 spills.
Bugs found on the way: the FA mask is RESHAPE(TOP_K_MASK) (fixed: look through reshape/view with equal data);
the stats path synced during HIP graph capture (fixed: capture check).
**Correctness** (llama-perplexity, Qwen4 Q4_0, -c 8192, 8 chunks, f16 KV, sparse vs dense logits): engaged on every
call with n_kv 4096/6144/8192 (40 each per card; n_kv < 2304 falls back); 4-token unions ~2400 of 4096 cells.
KLD mean 0.0192, 99% 0.297, same top 95.4%; PPL ratio 1.0031 +- 0.0016. Same visible set, different summation order;
the size matches Qwen4's own batch-size sensitivity (-ub 1024 vs 2048: KLD 0.0239), so read as numerically
equivalent, not bit-exact.
**Speed** (server, build-sp2, f16 KV, TSPLIT=0, no MTP, both lane orders):
| | prefill 2K / 9K / 18.5K | chat |
|---|---|---|
| sparse, order 1 | 2345 / 2436 / 2388 | 104.1 |
| dense (fattn-dense-gcn), order 1 | 2333 / 2356 / 2166 | 107.4 |
| sparse, order 2 | 2332 / 2421 / 2344 | 107.4 |
| dense, order 2 | 2343 / 2362 / 2179 | 106.6 |
=> 2K equal (falls back), 9K +2.5-3.4%, **18.5K +7.6-10.2%**: prefill is now ~flat from 2K to 18.5K (2332-2345 ->
2344-2388). Decode/chat unchanged (decode calls stay dense). rocm_err 0. On top of P2c (f16 KV), vs the old q4_0-KV
baseline at 18.5K (~2070): ~+14%.
Next: MTP A/B with the BEST-SETTINGS configs (RCCL build), Q8_0, longer contexts (32K+), then adopt.

### 2026-12-16 22:50 - sparse QSA attention with MTP (BEST-SETTINGS configs) and at 35K: adopted
build-rccl at 0ea83a7c7 (preset token split, RCCL), f16 KV, MTP depth 2 newweights draft, run/qsamtp.sh, both lane orders.
| | prefill 2K / 9K / 18.5K sparse vs dense | chat sparse / dense | acceptance sparse / dense |
|---|---|---|---|
| Qwen4 Q4_0 order 1 | 2116/2101, 2150/2070, 2089/1882 | 117.2 / 117.7 | 0.651 / 0.669 |
| Qwen4 Q4_0 order 2 | 2085/2088, 2146/2089, 2068/1890 | 121.5 / 124.2 | 0.664 / 0.655 |
| Qwen4 Q8_0 order 1 | 2066/2058, 2143/2071, 2073/1877 | 100.0 / 104.6 | 0.673 / 0.701 |
| Qwen4 Q8_0 order 2 | 2058/2070, 2135/2083, 2073/1895 | 105.8 / 105.3 | 0.687 / 0.673 |
=> 2K +-0.7%, 9K +2.5-3.9%, **18.5K +9.4-11.0%**; chat and acceptance noise (sparse never runs for chat prompts
< 2304 keys or decode steps < 16 tokens; one Q8 decode-at-depth gap reversed between lane orders). rocm_err 0.
Long context, no MTP (run/longprobe.py, -c 40960), 35116-token prompt, two runs: sparse 2176 / 2255 vs dense
1795 / 1854 t/s = **+21-22%** (sparse prefill at 35K is still at its 2K rate; dense falls 10%+).
Adopted in BEST-SETTINGS (GGML_CUDA_FA_QSA=1 with f16 KV) for Qwen4 Q4_0 and Q8_0.

### 2026-12-16 23:45 - sparse QSA attention on Flash-Next (qwen4exp, 4 cards): +3.5% at 18.5K
Flash-Next has 24 query / 2 KV heads, but under the 4-card split each card holds 6 query heads and BOTH KV heads, so the
per-card ratio is 3 (first run: every call fell back on "GQA ratio"). The kernel now pads the head layout to a multiple
of 4 (real ratio gr runtime, layout G in {4, 8, 12}; padded rows stage a real head's Q and are never written) and
guards the first Q-staging piece for R = 16 rows. qsa_attn<4>: 82 VGPRs, 0 spills. Qwen4 (G = 8) regression after
the change: KLD vs dense 0.019205 / same top 95.406% - identical to before.
Correctness (Flash-Next Q4_0, -c 8192, 8 chunks, f16 KV): engaged on every call at n_kv 4096/6144/8192 on all 4 cards;
PPL ratio 1.0001 +- 0.0013, KLD 0.0162, same top 94.8% (same class as Qwen4).
Speed (BEST-SETTINGS Flash-Next config with MTP + prompt tail, sequential off/on/on/off):
| | prefill 2K / 9K / 18.5K | chat | acceptance |
|---|---|---|---|
| dense 1 | 1656 / 1696 / 1725 | 101.6 | 0.733 |
| sparse 1 | 1662 / 1694 / 1787 | 101.3 | 0.730 |
| sparse 2 | 1656 / 1693 / 1784 | 101.5 | 0.705 |
| dense 2 | 1654 / 1695 / 1725 | 101.6 | (see log) |
=> 2K and 9K unchanged, **18.5K +3.5%**, chat unchanged. Smaller than Qwen4 because attention is a smaller share of
Flash-Next prefill (4-card split, larger model, prompt-tail already flattening MTP's cost) and the padded layout
wastes 25% of the attention rows; it should grow at longer contexts. rocm_err 0, no wedges.

### 2026-12-16 23:50 - D2 (decode at depth): profile + first fix (QSA top-k at decode widths)
Decode kernel trace, Qwen4 Q4_0 BEST-SETTINGS (f16 KV, sparse QSA, MTP), 2K vs 20K context (run/pprof_dec.sh,
run/decprobe.py; the probe's cache reuse does not work with checkpoints off, so each decode request re-prefills: the
analysis splits each request at its last prefill GEMM). Per generated token, 2K -> 20K:
decode attention (flash_attn_tile 4-col + 1-col + combine) ~253 -> ~575 us (+322; decode/verify steps are 1-3 tokens,
below the sparse path's 16-token minimum, so attention stays dense); QSA top-k selection ~0 -> ~310 us (+310: the 6-kernel
radix path at 2-4 rows); k_broadcast_reduce +153; lightning indexer +79; get_rows +65; MoE/GEMV flat. Total growth ~0.9 ms
on a ~10 ms step (~9%), consistent with plain decode's ~-10% from 2K to 18.5K. The larger MTP drop in uni runs is
mostly acceptance noise (decode prompts differ per run).
Fix 1 (top-k.cu): top_k_one_row (GGML_CUDA_TOP_K_ONE=1, set by the presets) now runs one block per row for up to
GGML_CUDA_TOP_K_ONE_ROWS rows (default 16; was 1 row only). Kernel trace: top-k per token at 20K 359 -> 218 us
(2K unchanged, below the 1024-column threshold): ~+1.4% decode at 20K. Exact: greedy 64-token outputs at ~18K context
identical to the radix path in both lane orders; acceptance 1776/2657 vs 1774/2658 and 1788/2631 vs 1786/2631. The uni
decode A/B is inside MTP noise (18.5K: 94.8 vs 84.7 and 101.0 vs 102.5).
Next lever for D2: sparse decode attention (+322 us/token at 20K, 3x the top-k share). Prior art in the CV copy:
fattn-sparse-gcn.cu (decode / MTP verify up to 8 tokens, f16 K/V; CV: 222 -> 72 us per call at 33K).

### 2026-12-17 00:00 - D2 fix 2: sparse decode attention (port of CV's fattn-sparse-gcn, decode part) - neutral, kept off
Code: ggml/src/ggml-cuda/fattn-sparse-gcn.cu/.cuh (CV's compact + gather + tile-kernel-on-gathered-rows, opt-in
GGML_CUDA_FA_SPARSE_GCN=1), a KV_max override hook in fattn-common.cuh (ggml_cuda_fattn_kv_max_override: skips the mask
scan and replaces the per-tile KV lengths), dispatch in fattn.cu after the QSA prefill path.
Engaged as intended (decode n_q 1: 2051 of 20480 cells gathered; verify n_q 3: union 3041), no errors.
Decode kernel trace at 20K context (Qwen4 Q4_0, BEST-SETTINGS, run/pprof_dec_sp.sh vs the top-k-fixed trace):
flash_attn_tile 381 -> 174 us per token, but spg_compact +133 and spg_gather +121: attention total 632 -> 626 us per
token = no gain. CV's +3x came with 24 query heads sharing each gathered row on 2 cards; ours has 8 per card, so the
attention per call is cheap next to the fixed compact/gather cost. To pay here the selection list would have to come
from the QSA picks (no mask scan) and the tile kernel would read K/V through an index list (its kv_rows mode) instead of
a copy - ceiling ~0.4 ms per token at 20K (~4%). Left opt-in, default off.

### 2026-12-17 00:00 - P6 (MTP prompt catch-up cost): the drafter's input projections ran as per-token mat-vecs
Kernel traces, Qwen4 Q4_0 BEST-SETTINGS (f16 KV, sparse QSA), 2K prompts, MTP on vs off (run/pprof_mtpcost.sh):
wall per prompt 0.995 vs 0.877 s (+118 ms); kernel time 866.6 vs 791.6 ms (+75). The largest part: mul_mat_vec_q
+32 ms in 4 launches of ~35 ms (grid y = 3148-4096 channels). Cause: graph_mtp ran eh_proj and fc_hidden on 3D
[n_embd, hc, T] operands, so the T prompt tokens were matmul channels with hc columns each - the backend picked the
mat-vec kernel and re-read the weights once per token; eh_proj also multiplied the repeated embedding hc times.
Fix (LLAMA_MTP_EH_2D=1, opt-in, src/models/qwen4exp.cpp): eh_proj once per token on [n_embd, T] then broadcast over the
streams; fc_hidden on [n_embd, hc*T] (2D, GEMM path). Mathematically identical; drafter-only (target outputs cannot
change - every draft is verified). Trace with the fix: mul_mat_vec_q 34.6 -> 1.5 ms per prompt, GEMM +6: kernel time
866.6 -> 836.7 ms: MTP's prefill overhead 75 -> 45 ms per 2K prompt.
A/B (BEST-SETTINGS Qwen4 Q4_0 + MTP, both lane orders; greedy outputs identical in every pair):
- 2D form for every drafter call: prefill +2.7-3.9% but acceptance 0.645 vs 0.673 (both pairs lower; the decode/verify
  steps moved to a different kernel family with hc*T columns).
- 2D form for prompt catch-up only (n_tokens >= 16; decode/verify keep the 3D form): prefill 2K / 9K / 18.5K
  +3.1-3.8% / +2.8-4.0% / +2.6-3.7% (2169/2165 vs 2089/2099, 2225/2211 vs 2140/2150, 2141/2131 vs 2064/2076);
  acceptance 0.674 vs 0.669 (3565/5287 vs 3552/5312: no cost); chat 122.6/123.4 vs 124.3/122.0. Adopted in
  BEST-SETTINGS for Qwen4 (LLAMA_MTP_EH_2D=1); Flash-Next uses the same graph (qwen4exp) - not separately measured.
Remaining MTP prefill overhead after the fix: ~45 ms per 2K prompt, mostly the drafter layer's own GEMMs over the prompt
(KV for the drafter's attention plus its MoE) - candidates: KV-only processing for all rows but the last few.

### 2026-12-17 00:25 - P6 remainder: what MTP still costs in prefill (full documented config)
Config: BEST-SETTINGS Qwen4 Q4_0 + LLAMA_MTP_EH_2D=1 + the prompt-tail addition (LLAMA_MTP_KV_ONLY_CHUNKS=1
LLAMA_MTP_PREFILL_TAIL=2048). 2K prompts (2048-token chunk + 9-token tail chunk).
- Wall (server prompt eval): 0.914-0.926 s vs 0.877 s without MTP: **~36-46 ms (~4-5%)** - was ~118 ms (~13%) before
  EH_2D with the plain config.
- Kernel time 813.6 vs 791.6 ms per prompt (+22): the drafter's KV-only pass between target chunks ~13 ms (5 GEMMs:
  its K/V and hc projections over the prompt - needed); per-GDN-layer concat_non_cont + cpy_scalar_transpose in the
  2048-token target chunk ~7 ms (30 layers, MTP-only: recurrent-state snapshot copies for draft rollback, which a
  prompt chunk never needs - skipping them would save ~7 ms, <1%); the rest is host-side gaps around the drafter pass.
Decision: P6 mostly closed; the snapshot skip is a small optional item.

### 2026-12-17 01:10 - LLAMA_MTP_EH_2D on Flash-Next: +6.5-7% prefill at 2K/9K, adopted
Flash-Next Q4_0, 4 cards, BEST-SETTINGS (MTP + prompt tail + sparse QSA), build-rccl, sequential off/on/on/off (run/fneh.sh):
| | prefill 2K / 9K / 18.5K | chat | acceptance |
|---|---|---|---|
| off 1 | 1659 / 1698 / 1789 | 101.6 | 0.706 |
| EH_2D 1 | 1774 / 1812 / 1800 | 101.0 | 0.717 |
| EH_2D 2 | 1767 / 1815 / 1803 | 101.3 | 0.701 |
| off 2 | 1661 / 1694 / 1787 | 102.1 | 0.726 |
=> **2K +6.6%, 9K +6.9%**, 18.5K +0.7% (the prompt tail already limits the drafter's catch-up to the last 2K tokens, so
the saving is a fixed amount per prompt); chat and acceptance unchanged; greedy outputs of all four runs identical;
rocm_err 0. Larger than on Qwen4 (+3-4%): Flash-Next's drafter projections are larger.

### 2026-12-17 00:45 - Flash-Next native 3-head sparse layout: sized and deferred
Flash-Next prefill kernel trace (BEST-SETTINGS incl. sparse QSA + EH_2D, 4 cards, card 0, run/pprof_fnqsa.sh): per ~21K
prompt, sparse QSA kernels 811 ms of ~10.95 s kernel time (7.4%; qsa_attn<4> 766 ms); at 2K the sparse path never runs.
The padded G=4 layout wastes a quarter of the rows: removing only that saves ~190 ms (~1.5% at 21K), at best ~3% if a
native layout also doubled efficiency. A native layout needs 16-token groups (48 rows = 16 x 3, the builder's bitmap
4 -> 16 bits per cell), whose larger unions could eat the gain. Deferred: several hours for <= 1.5-3% at very long
prompts only.
For comparison, GDN + conv per prompt: Flash-Next 5.9% (2K) / 5.4% (21K); Qwen4 Q4_0 7.8% / 6.3% - at every depth.
Next: chunkwise GDN prefill (P3).

### 2026-12-17 01:20 - P3 chunkwise GDN prefill: sized, not in range on gfx906
- The planned cheap first test is gone: upstream removed the graph-level chunkwise builder (ccd360f06 "remove non-fused
  GDN and ubatch-dependent graph nodes"); cparams.fused_gdn_ch no longer selects anything. The only chunkwise kernel in
  the tree (gated-delta-net-mma.cu) needs MMA/WMMA/MFMA hardware, which gfx906 lacks.
- Measured (Qwen4 Q4_0 BEST-SETTINGS trace, card 0): production GDN prefill is gated_delta_net_colthread (GGML_GDN_COLTHREAD=1),
  886 us per layer-call at 2K tokens = 6.5% of card kernel time (conv +1.1%). It runs the token recurrence at ~2.4
  TFLOP/s (~18% of fp32 peak).
- Chunkwise (WY form, chunk 64, D = 128) costs ~2.75x the FLOPs (~180 vs ~65 KFLOP per token-head). Even with the
  state-free products (QK^T, KK^T, T, W, U) in a parallel pre-pass, the state-dependent part alone (W*S, Q*S, K^T*U:
  ~3.2 GFLOP per call) must run at >50% of fp32 peak to break even with colthread. Going faster needs the state in
  f16 for v_dot2_f32_f16; upstream's MMA kernel instead splits it into bf16 hi + lo for accuracy, which doubles the
  cost again. Best case ~1.3x on GDN = ~1.5% prefill, with a numerics risk.
Decision: P3 closed as not worth it on this hardware (estimate, no kernel written).

### 2026-12-17 01:25 - P5 MoE routing: the router GEMM is the real target
Same trace: route/count/offsets/scatter/topk kernels total ~1% of kernel time (fusion would save ~0.5%). The MoE
router GEMM (F32 weights 256 x 2048, expert_router_f32) goes to rocBLAS for every batch >= 9 tokens:
- 2048-token ubatch: Cijk_..._SB_MT128x128x16, 32 workgroups, ~580 us per layer (~3.6 TFLOP/s), 2.1% of kernel time.
- 9-token remainder ubatch (2057-token prompt): Cijk_..._SB_MT32x64x16, 179 us per layer for ~9 MFLOP.
Isolated (run/ub/router.hip, 1 card, M=256 K=2048, us per call; max abs diff vs rocBLAS 4-9e-6 for all):
| N tokens | 9 | 16 | 64 | 128 | 256 | 384 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|
| rocBLAS | 215 | 172 | 276 | 289 | 291-344 | 178 | 189-193 | 347 | 687 | 846-862 |
| mm_tile_f 8x8 (in tree) | 15 | 13 | 35 | 58 | 104-112 | 147 | 198-206 | 405-414 | 820-829 | 1648-1665 |
| LDS sgemm 128x128 split-K 4 | | | | | 173 | 190 | 229 | 375 | 590 | 1017 |
mm_tile_f wins 3-15x up to ~384 tokens. For full ubatches a naive LDS sgemm only reaches ~590 vs ~690 us; a real
fp32 GEMM for this shape is a separate project (worth ~1% at best). Added GGML_CUDA_MM_TILE_F_F32_NMAX (default 0 =
unchanged): F32-weight GEMMs with 9..NMAX tokens take mm_tile_f. A/B pending (run/rtab.sh).

### 2026-12-17 01:45 - router GEMM fix measured: small prefill gain, adopted (GGML_CUDA_MM_TILE_F_F32_NMAX=384)
Qwen4 Q4_0 BEST-SETTINGS + MTP, build-rccl, two pairs in swapped lane order (run/rtab.sh). uni prompts are 2057 / 9063 /
18537 tokens = remainder ubatches of 9 / 871 / 105 tokens; the fix only reaches remainders <= 384 tokens.
| | prefill 2K / 9K / 18.5K | chat | acceptance |
|---|---|---|---|
| on 1 / off 1 | 2201 / 2227 / 2147 vs 2164 / 2215 / 2137 | - | 0.685 / 0.694 |
| on 2 / off 2 | 2185 / 2210 / 2137 vs 2171 / 2220 / 2150 | 114.4 / 116.1 | 0.669 / 0.678 |
=> 2K +1.7% / +0.6%; 9K and 18.5K within noise (as expected: 871-token remainder untouched, 105-token one saves ~7 ms
of a ~8.5 s prompt). Greedy outputs identical in both pairs; rocm_err 0. KLD at -ub 256 vs rocBLAS 0.0287 - the Qwen4
noise floor (next entry), PPL ratio 1.005 +/- 0.003. Small, never negative in principle (only shapes where rocBLAS is
3-15x slower): adopted in BEST-SETTINGS. Full 2048-token ubatches still use rocBLAS (~580 us per layer, ~2% of kernel
time); a proper fp32 GEMM for M=256 K=2048 is a possible later item (~1% at best).

### 2026-12-17 01:45 - C1 batch invariance: Qwen4 has a KLD noise floor of ~0.027; the 27B does not
llama-perplexity, 12 x 2048-token chunks, f16 KV, KLD against a -ub 256 base (run/c1inv.sh, c1wire.sh, c1tp1.sh, c1d27.sh):
| model / setup | repeat, same config | -ub 512 | -ub 2048 | other perturbation |
|---|---|---|---|---|
| Qwen4 Q4_0, TP2, q8 wire | 0.000000 (max 6.5e-5) | 0.0268 | 0.0274 | router fp32 summation order: 0.0287 |
| Qwen4 Q4_0, TP2, exact wire | - | 0.0268 | - | router order 0.0269; q8 wire on: 0.0302 |
| Qwen4 Q4_0, 1 card | 0.000000 (max 5.8e-5) | 0.0270 | - | - |
| Qwen3.8-27B Q4_0, 1 card | 0.000000 (max 7.0e-5) | 0.0005 | - | - |
- Runs are deterministic for a fixed config. Any numeric change in Qwen4 - a different ubatch split, a ~1e-5 change in
  the router logits' summation order, or the 8-bit allreduce wire - lands at the SAME KLD (~0.027, same-top-p ~93.7%),
  with no PPL change. Not tensor parallelism (one card is the same), not the wire. The dense 27B shows 50x less.
  Most likely cause: near-tie expert choices in the 256-expert router flip under any perturbation (an MoE property,
  not a kernel bug); a per-component localization was not done.
- Consequences: (1) for Qwen4, a KLD of ~0.03 is NOT evidence of a kernel error - gate Qwen4 kernel changes with
  greedy identity + PPL ratio, and treat only KLD clearly above ~0.03 (or a PPL shift) as a signal; use the 27B when a
  sensitive numerics check is needed. (2) Making kernels batch-invariant would not reduce quality differences that
  matter (PPL unchanged) and would touch nearly every GEMM/attention path: not pursued.

### 2026-12-17 01:55 - C2 kernel differential tests: one real bug found and fixed (MoE id helper, repeated ids)
test-backend-ops (ROCm0 vs CPU) with the Qwen4 preset kernel envs on (run/tbo.sh; the suite covers unaligned M/N/K,
partial tiles, odd token counts): MUL_MAT 2827/2827, FLASH_ATTN_EXT 4433/4433, TOP_K 663/663, ARGSORT 77/77,
GATED_DELTA_NET 94/94, SSM_CONV 75/75, RMS_NORM 121/121, SOFT_MAX 241/241 passed.
MUL_MAT_ID: GPU memory fault (moe_rowlane<q8_0>, and gcn_kq4_gemm<q8_0> with MOE_VEC=0) in test_mul_mat_id_dup -
a token listing the same expert more than once. Also with the plain production env. Cause: the CV-legacy expert-bounds
helper shared by our MoE paths (mmid.cu mm_ids_bounds_helper, < 128 tokens) staged one entry per (token, expert), so
repeats left rows of the expert's range unwritten (garbage ids_dst -> wild dst writes); the >= 128-token counting-sort
scatter did a non-atomic off[e]++ from several lanes (race on repeats). A router's top-k never repeats an expert, so
production was not affected, but the op allows it (upstream's helper handles it).
Fix: the helper now counts slots in a first pass and writes every matching slot in a second (ballot + popcount, no
shared memory); the scatter ranks repeats by slot and advances the offset once per expert. For distinct ids the
order is unchanged (token-major, slot-minor). Added a 160-token case to the dup test (counting-sort path).
After the fix: dup tests 19/19 (production env and MOE_VEC=0), full MUL_MAT_ID 1108/1108 (production and preset envs).
Cost check (kernel trace, 2K prompts, card 0): mm_ids_bounds_scatter 48.1 -> 52.9 us per call (the per-chunk repeat
check: one thread per token, ids in registers; chunks without repeats take the original single-pass loop), helper
5.1 -> 5.4 us: ~0.2 ms per 2K prompt. Production numerics unchanged: KLD vs the pre-fix -ub 256 base at repeat level
(max 6.5e-5), greedy output identical to the pre-fix server run.

### 2026-12-17 02:40 - GPU memory fault found and fixed: captured graphs replayed into a freed compute buffer
Symptom (D1 run, then reproduced on both card pairs): Qwen4 Q4_0 TP2 + MTP + sparse QSA + router NMAX at -c 12288:
uni's 4 x 2K prompts, then 9K prompts - the second 9K prompt faults in its first kernels (rms_norm_f32, "Memory Fault
Error"). Bisection (run/bis.sh + run/two9k.py, all at -c 12288): needs QSA, MTP, the 2K prompts first,
LLAMA_SCHED_PER_SHAPE=2 and (by address layout) the router route; GGML_META_TG_CACHE=0, GGML_META_STC_EPOCH=1 and
GGML_META_STC_VALIDATE=1 do not help; -c 20480 never showed it.
Root cause (GGML_CUDA_MALLOC_TRACE=1, new): the fault address lies in a 491 MB compute buffer allocated during the 2K
prompts and freed when sparse QSA first engaged in the first 9K prompt (its alloc-deps lengthen lifetimes: the
scheduler grew the buffer +4 KB, twice). With GGML_SCHED_STABLE_UID=1 (production) the post-alloc uid hashes tensor
addresses as the meta backend sees them - offsets into its own buffer - which did not change, so the next prompt's
first chunk matched a capture made against the old buffer and replayed it. The scratch generation (mixed into that
hash) is only bumped for pool frees.
Fix (ggml-backend.cpp): ggml_backend_buffer_free bumps the scratch generation for device buffers (not pinned host
staging, which comes and goes while serving): ~100 bumps per server run, each costing at most a re-capture.
Verified: the failing sequence passes (two9k warm x2, uni at -c 12288); BEST-SETTINGS at -c 20480 unchanged (prefill
2193 / 2220 / 2150, chat 117.3), greedy identical to the pre-fix run. Larger contexts reserve enough up front, which is
why -c 20480 runs never hit it; any setting that grows the compute buffer mid-session could.

### 2026-12-17 02:55 - P4 deep-K GEMM: scoped (LDS-bound by construction), needs a dedicated redesign
Per 2K prompt (card 0 trace): MoE gate/up tiles (gcn_kq4_gemm<q4_0, MoE, BN 32>) ~1.08 ms x 2 per layer, the 30 GDN
qkv projections (<q4_0, dense, BN 64>, grid 8192 x 96) 2.6 ms each, MoE down ~1.25 ms per layer: ~70% of GEMM time.
ISA of the dense Q4_0 variant (llvm-objdump of the gfx906 code object; main K loop): 512 v_dot4_i32_i8 against 60
ds_read2st64_b64 + 16 ds_read2_b32 + 6 ds_read_b128 per K step. Per CU: dot4 issue ~512 cycles (4 SIMDs, 4 cycles per
wave instruction) vs LDS ~592 cycles at 128 B/clk: the loop is LDS-bandwidth-bound even with perfect overlap; the
measured 38-47% of int8 peak adds barrier waits and the Q4_0 decode into LDS (ds_write_b16_d16_hi x16).
More dot4 per LDS byte needs a larger per-thread register tile (64x64 block, 256 threads -> 4x4 now; 8x4 doubles the
reuse) or a 128-row block - both raise VGPRs past the 84 that keep 3 blocks per CU, and STEPPIPE / MINB=2 (2 blocks)
were -5-8%. A redesign that keeps 3 blocks (e.g. 8x4 tile with the K step halved and A held in registers across two
B fragments) is a multi-day kernel project with its own validation; not started. Owner decision.

### 2026-12-17 03:10 - P6 option: conv reads the channels-first view (LLAMA_CONV_STRIDED=1): +0.5-1%, exact, adopted
Under MTP (rs_replay) the GDN conv input was built channels-first and then copied transposed (cpy_scalar_transpose,
~55 us per GDN layer per 2K chunk). The CUDA long-token conv now reads a transposed view directly (thread = channel,
coalesced rows per time step); the graph hands it the view for prompt chunks > 32 tokens when LLAMA_CONV_STRIDED=1,
only at Qwen4's GDN call site (an explicit `strided` argument; the PLE conv and other models are untouched).
A/B (run/strab.sh, BEST-SETTINGS + MTP, swapped pairs; prefill 2K / 9K / 18.5K):
| | on | off |
|---|---|---|
| pair 1 | 2201 / 2235 / 2155 | 2190 / 2213 / 2134 |
| pair 2 | 2191 / 2221 / 2148 | 2185 / 2222 / 2144 |
| code prompts 1.5K / 6K / 13K | 2376 / 2240 / 2177 | 2351 / 2220 / 2156 |
=> +0.3-1.1% prefill, chat and acceptance unchanged, greedy outputs identical in both pairs (same sums, same order).

### 2026-12-17 03:10 - C3: second workload and absolute floor
run/uni.py: UNI_SHAPE=code runs C++/HIP source prompts at 1500 / 6000 / 12500 tokens (other remainder ubatches and
token statistics than the prose set); UNI_PREFILL_FLOOR=<t/s> prints "SANITY FAIL" when a median prefill falls below
an absolute floor (the broken-build case behind the withdrawn STEPPIPE result). Qwen4 Q4_0 BEST-SETTINGS on the code
set: 2351-2376 / 2220-2240 / 2156-2177 t/s, same direction as the prose set for the strided-conv A/B.
Suggested floors for this host (BEST-SETTINGS, MTP): Qwen4 Q4_0 prose 2K >= 2000 t/s, Flash-Next 2K >= 1600 t/s.
