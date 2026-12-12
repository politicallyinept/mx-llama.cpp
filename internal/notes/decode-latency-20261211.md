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
