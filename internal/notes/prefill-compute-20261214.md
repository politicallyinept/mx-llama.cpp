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
