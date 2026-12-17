# Design: per-query sparse QSA prefill attention for Qwen4 on gfx906 (PLAN P2b) - draft 2026-12-16

## Problem (measured)
Qwen4 prefill falls from ~2300 to ~2050 t/s between 2K and 18.5K prompts. A kernel trace at 21K
(prefill-compute-20261214.md, 2026-12-16 20:10) puts almost all of the growth in attention: 10.5 -> 93 us per token.
QSA selects only 2048 keys per query, but `ggml_top_k_mask` turns the selection into a dense [n_kv, n_tokens] mask and
the attention kernel walks every key tile. A tile-level skip saves only ~31% of the work (the union of the selections
of neighbouring queries covers most tiles), so the selection has to be applied per query.

## What the selection looks like (Qwen4-35B-A3B)
- QSA layers: every 4th layer (compress_ratios = 4 at layers 3, 7, 11, ...): 10 per forward per card.
- Heads: 16 query, 2 KV, head size 256; under TP2 each card has 8 query heads for 1 KV head (G = 8).
- Per query row: indexer top_k = 2048 cells = 512 picks of compress_ratio 4 cells each (`blocks` [4, n_pick] maps a pick to
  its cells), plus `extra` cells kept without a pick (the recent tail), intersected with the causal mask.
- Inputs already in the graph at the `ggml_top_k_mask` call: mask (causal, f16), top_k [n_top=512, T] i32, score
  (live picks), blocks [4, n_pick] i32, extra [n_extra, T] i32 (qwen4exp.cpp ~1063-1070).

## Cost model
Dense today: 8 heads x 256 x 2 (QK, PV) x 2 flop per key per token = 8192 flop/key/token. Over a 21K prompt (mean
~11K keys) that is ~90 MFLOP per token-layer in ~9.3 us = ~9.7 TFLOP/s (~36% of fp16 peak).
Sparse: ~2048 + n_extra keys per token = ~17 MFLOP per token-layer (5.4x less on average, ~10x at the end of 21K).
Break-even at ~1.8 TFLOP/s; with only the 8 heads of a token sharing each gathered key row, a gather kernel on
v_dot2_f32_f16 should reach 5-8 TFLOP/s. Estimate: attention ~93 -> ~30 us per token at 21K, **~+12-14% prefill at
21K** over the q4_0-KV tile baseline (somewhat less over f16 KV + fattn-dense-gcn, which is already faster); nothing
at <= 2K (all keys selected there).

## Kernel sketch (new, gfx906, f16 K/V)
- Grid: one workgroup per (token block of TQ tokens, KV head). TQ = 1-4: neighbouring tokens share some picks, but
  the measured union density says sharing is weak; start with TQ = 1 (G = 8 rows per workgroup) and measure TQ = 2/4.
- Per workgroup: build the token's cell list (512 picks x 4 cells via `blocks`, plus `extra`, causal-clipped; dedup
  is not needed if picks are disjoint pools - verify), in chunks of 64 cells: gather K rows (256 f16 each) into LDS,
  QK for 8 heads with v_dot2_f32_f16, online softmax (f32), gather V rows, PV accumulate in f32.
- Exactness: same set of keys as the dense masked path -> same math up to summation order (not bit-identical to
  the tile/dense-gcn kernels); gate with perplexity + KLD against the dense path, as for the other kernels.
- Plumbing: a new ggml op (or FLASH_ATTN_EXT with the selection tensors as extra srcs) emitted by qwen4exp instead of
  top_k_mask + flash_attn_ext when the backend supports it; the dense path stays the fallback. Requires f16 KV
  (P2c), which fattn-dense-gcn needs anyway.

## Prior art
The CV fork's fattn-qsa-gcn ("exact sparse QSA prefill", claimed +16% prefill) lives outside the working area;
reading it needs the owner's OK. It may already solve the gather layout; check before writing from scratch.

## Validation plan
1. Unit: compare against the dense masked path on dumped tensors (unaligned T, n_kv not a multiple of 64, pick
   overlap with the tail) - bitwise is not expected; max abs error and per-row softmax mass.
2. PPL + KLD vs dense (llama-perplexity, 24 chunks, plus a long-context corpus where n_kv > 2048 so the selection
   is actually sparse - the usual 2048-token PPL chunks never exceed top_k).
3. Prefill A/B 2K / 9K / 18.5K both lane orders; decode check (verify width uses the same op).
