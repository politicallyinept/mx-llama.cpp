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

## Open lead
Independent branches run one after another: in each MoE layer the shared expert's chain does not depend on the
router and routed experts until the final add. Overlapping them on a second stream inside the captured token
graph could hide a few steps per layer. Upstream's concurrency pass (GGML_CUDA_GRAPH_OPT) only handles a fork
named attn_norm with exactly three branches and does not run under the TP whole-token graph.
