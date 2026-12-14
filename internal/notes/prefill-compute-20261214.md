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
