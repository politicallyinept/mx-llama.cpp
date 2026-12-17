# Review of the external research in the mi50-research RAG collection (2026-12-16)

Reference for agents. Source: the read-only RAG proxy (collection mi50-research, family gfx906-research/: 31 arXiv
papers + 1 GitHub repo). Old campaign conclusions inside the collection are treated as hypotheses, not facts.

## Inventory
- LLM kernel-generation/optimization agents (~17): KernelPro 2606.26453, EGG 2606.26758, Kernel Forge 2607.24762,
  KernelBrain 2608.02611, KernelOPT 2609.30059, KernelZero 2609.33074, HIERA 2608.21157, D2K-Bench 2610.03226,
  AI lowering 2609.36800, Harness Engineering 2607.17979, Little Dragon 2610.20980, Less-Is-More profiling 2610.36576,
  Atrex-Bench 2607.14541, agent-loop efficiency 2606.17518, principle-level local optima 2610.24291,
  structure-vs-freedom agents 2611.03517, AMDKernelVault (repo).
- Validation / measurement (5): KernelBench-Verified 2607.16241, mutation analysis of checkers 2609.22220,
  batch invariance 2610.36623, KREX 2609.30057, low-overhead probes 2611.04331.
- AMD-specific (3): AsmEvo 2608.20711 (MI300X/MI308X code objects), multi-partition NUMA 2607.28824, Arbor 2606.12563.
- Speculative decoding (1): G-MTP 2611.25813 (Gemma 4).
- Surveys / off-topic (4): 2611.19061, 2609.10550, 2611.34584, 2611.19292.
Coverage gap: nothing on gfx906/Vega-era GPUs; nothing on PCIe-only tensor-parallel collectives, comm/compute
overlap, quantized collectives, GDN kernels, or MoE prefill on old GPUs - the bottlenecks our measurements name.

## Most useful
1. Batch invariance (2610.36623): our Qwen4 FFN numerics already change with batch split (Step 2 KLD 0.023 = the
   baseline at -ub 1024), so outputs depend on prompt chunking; our PPL gates are aggregate on one shape. Add a
   bitwise same-sample-different-batch-context check.
2. Mutation analysis (2609.22220): loose tolerance misses 78.6% of precision faults and 22.9% of boundary faults on
   aligned shapes. Our gates = PPL on aligned 2048-token batches; edge paths (M-edge, partial tiles) are untested.
   Add tensor-level differential tests at unaligned shapes before PPL.
3. KernelBench-Verified (2607.16241): agent-reported wins need absolute-baseline sanity checks (cf. STEPPIPE measured
   in a spilling build) and a second, differently shaped test prompt.
4. AsmEvo (2608.20711): realistic gain is the production 1.09x geomean (KernelBench L1 1.35x is naive kernels);
   premise (no source) does not fit our own kernels; empirical equivalence. Reusable: differential/ISA comparison
   of a rebuilt kernel against the reference binary.
5. G-MTP (2611.25813): zero-copy KV cross-attention removes drafter prefill (our 11-22% MTP prefill cost) but needs
   a newly trained drafter; MoE gain 1.34x vs 2-3x dense; clustered vocab nets ~1.01x end to end.

## Catalog corrections / conflicts
- R-091 (dp4a not a ceiling) and R-094 (LDS reads conflict-free; MINB=2 -1.03%) supersede the Nov "item 42".
- R-094 conflicts with HANDOFF-DEEPDIVE-2026-12-16 ("MINB=2 +5-8%"): needs a measurement.
- R-092 compares two different engines (confounded). R-090 rules out weight re-streaming only.

## Collection hygiene
Many chunks are arXiv HTML chrome or reference lists; strip before embedding. .abs.txt duplicates abstracts.

## Suggested additions
Fused comm/GEMM (Flux, TileLink), NanoFlow, Domino (TP overlap), quantized collectives (ZeRO++-style),
flash-linear-attention chunked GDN kernels, EAGLE-3 / HASS drafters, any Vega/MI50 measurements.

## Performance lanes derived from the research (2026-12-16; none measured yet)
The corpus offers few direct MI50 levers (nothing on PCIe TP collectives, the measured Qwen4 gap). What it does give:

1. **Chunkwise-parallel GDN prefill** (from 2607.17979: GDN prefill 13.7x over FlashInfer by switching to the
   chunked algorithm). Our gated_delta_net_chunked_cuda / colthread kernels are token-SEQUENTIAL ("chunk" is only a
   loop index): ~0.92 ms per call per card at 2K tokens = 2.1 GFLOP at ~2.3 TFLOP/s (~17% of fp32 peak), a 2048-step
   latency chain with ~4 waves/CU. Chunkwise (WY / flash-linear-attention) does ~3x the FLOPs but parallel, so it
   only wins on MI50 if the intra-chunk products run near v_dot2_f32_f16 rates (f16 inputs, f32 accumulate; state
   stays f32). Estimate: ~1.5-2x on GDN = ~3% Qwen4 prefill (GDN ~55 ms of ~818 ms per 2K prompt), ~1-2% 27B.
   Cheap first test: an env switch forcing cparams.fused_gdn_ch = false runs the existing graph-level chunkwise
   builder (build_delta_net_chunking, unfused batched SGEMMs) - not the final form, but it shows whether the
   chunkwise math is in range on this hardware and gives a numerics reference. The previous GDN work (colthread,
   LDS-resident port, DPP reductions) all tuned the sequential recurrence; no record of a chunkwise A/B.
2. **QSA indexer top-k at depth** (from 2607.17979's DSA top-k: near-single-block selector, biggest structural win).
   Our selection goes through ggml_top_k -> full bitonic argsort per row when the pool count is small
   (k_argsort_f32_i32: 7.6 ms / 20 calls per 2K prompt, ~1%), switching to radix above thresholds. Both the indexer
   and the selection grow with context; Qwen4 prefill falls ~13% from 2K to 18.5K. Needed first: a rocprofv3
   kernel trace at 18.5K to see what grows (indexer, top-k, attention) before choosing a kernel.
3. **MoE routing/pack fusion** (2607.17979's MoE: routing -> expert-major pack is the bottleneck; one fused
   route/count/prefix/pack kernel). Ours: argsort/topk + mm_ids_bounds_count/offsets/scatter + quantize +
   moe_weighted_reduction as separate launches, ~25-30 ms per 2K prompt on Qwen4 (~3%); fusing could save ~1-2%,
   plus launch count (ours ~7.3K launches per prompt vs Quartz ~1.2K).
4. Context, not a lane: Arbor (2606.12563) reports an overlap flag that regressed 35% when a fused kernel competed
   for memory bandwidth - the same interference our AR overlap Steps 1/2 measured. G-MTP's zero-copy drafter
   (removes drafter prefill) needs a newly trained drafter: out of scope with fixed GGUF heads.
