# Design: overlapping the prefill allreduce with compute (tensor-parallel, 2-card groups)

**Status:** Step 1 implemented and closed 2026-12-14 (GGML_TP_AR_OVERLAP=1: exact, engaged on 40/155
collectives, hardware overlap confirmed, net prefill gain within noise; details in decode-latency-20261211.md).
Step 2 (row pipelining, GGML_TP_AR_OVERLAP=2) implemented and closed 2026-12-14: exact on the 27B, engaged on
76/80 (Qwen4) and 128/128 (27B) collectives, hides ~2/3 of the allreduce, but compute slows by as much (memory/PCIe
interference, half-batch split-K); prefill Qwen4 -1-2%, 27B neutral. Both steps stay opt-in, off. Results in
decode-latency-20261211.md. Written 2026-12-14 (code state 81cf12dc6).
**Why:** on Qwen4-35B-A3B Q4_0 (2 cards), skipping the allreduce (`GGML_CUDA_AR_SKIP=1`, timing only) lifts prefill
+28% (2166/2126/1905 -> 2768/2709/2388 t/s at 2K/9K/18.5K). The allreduce is about a fifth of prefill wall time.
The coalesced 8-bit wire (`GGML_CUDA_AR_P2P_Q8=1`) recovers +8-9% by moving fewer bytes; the rest is serialization:
each layer's next op waits for the sum. Overlap targets that remainder. Owner priority: prefill at depth.

## How dispatch works today (ggml/src/ggml-backend-meta.cpp)
- A split graph is a list of subgraphs; each ends in a closure (`subgraph_closure::AR`, GATHER, TRANSFER, ...).
- `per_subgraph_dispatch:` for subgraph i: launch its compute on every lane's stream (worker pool for lanes > 0),
  then, for an AR closure, call `comm_allreduce` on the last node of each lane's subgraph. The CUDA P2P allreduce
  (`ggml/src/ggml-cuda/allreduce.cu`, `ggml_cuda_ar_p2p_kernel` / `ggml_cuda_ar_p2p_q8_kernel`) runs **on the
  compute stream**. So: compute(i) -> AR(i) -> compute(i+1), strictly serial on each card.
- The AR'd tensor is the output of the subgraph's producing op (attention output projection, FFN down / MoE
  combine): rows = tokens, row-major, so the first half of the rows is a contiguous prefix.
- Token graphs (`tg_cache`, HIP graph capture of a whole split graph) can capture prefill shapes that repeat
  (2048-token chunks). Captured graphs replay the AR kernels baked in.

## Revision 2026-12-14 (after tracing the collectives)
One 1771-token Qwen4 forward issues ~153 collectives: hc_mixed token-split joins 74, ffn_out ADD 39,
linear_attn_out MUL_MAT 30, attn_output MUL_MAT 10. Step 1 can only hide an allreduce behind a large producing
matmul: 40 of 153. Estimate revised to **+2-5%** (0.5-1 ms hidden per eligible collective, ~870 ms per 2K prompt).
Also measured: 8-bit RCCL wires for the token-split collectives (GGML_TP_AR_QWIRE/NCCL_AR_WIRE/TS_WIRE) no change;
LLAMA_TP_HC_TSPLIT=0 (no joins, replicated hyper-connections) equal. The bulk of the overlap ceiling sits in the
joins and the cheap ffn_out ADD, which only Step 2 (micro-batch interleave) can hide.

## Step 1 (contained, revised est. +2-5%): split the producing op, reduce the first half early
For an AR subgraph whose last node is a MUL_MAT (or MoE combine) with >= N_MIN rows (prefill only):
1. At rebuild (where lane cgraphs are partitioned), replace the lane's last node L (rows [0, n)) by two nodes over
   row views: L_A (rows [0, n/2)) and L_B (rows [n/2, n)), writing into the same output tensor (views of src1 rows
   and of dst rows; the weights are shared). Keep L as the tensor downstream subgraphs read.
2. Dispatch: compute the subgraph up to and including L_A; record event e_A on the compute stream; on a second
   per-lane "comm" stream: wait e_A, run the P2P allreduce over the row-prefix view (count = n/2 * ne0);
   meanwhile the compute stream runs L_B; then AR(B) on the compute stream (or the comm stream after AR(A));
   the next subgraph's compute stream waits on the comm stream's completion event.
3. The P2P inbox halves alternate with the token parity; AR(A) and AR(B) are two ARs in sequence, which the
   existing token/slot protocol (`ggml_cuda_ar_acquire_slot`) already supports. Both cards must issue AR(A) and
   AR(B) in the same order (they do: same graph, same split).
4. Gate: `GGML_TP_AR_OVERLAP=1` (default off), only for AR payloads >= GGML_CUDA_AR_P2P_Q8_MIN-like floor
   (prefill), only 2-card groups, only when the producing op is splittable by rows.
5. Token graphs: do not capture graphs that use the split closure (simplest: mark such uids failed/ineligible in
   tg_lookup), since prefill launch overhead is negligible next to the compute; or support capture with the
   two-stream fork/join (events inside capture are legal) as a follow-up.
Expected: hides AR(A) behind compute(L_B). The producing matmul is a large share of the subgraph's last stretch;
estimated ~half of the AR time recovered (~+10% prefill).

## Step 2 (row pipelining in the meta backend; GGML_TP_AR_OVERLAP=2) - design 2026-12-14
**What the Step 1 profile says** (rocprofv3, Qwen4 Q4_0, 2K prompts): a half-batch GEMM next to a concurrent allreduce
runs 470 -> 600 us (+28%); the half-payload allreduce takes ~400 us. Overlap hides an allreduce at about a third of
its own cost, so it does pay. Step 1 netted ~0 because AR(B) was always exposed (the next subgraph joined on it) and
only the attention/linear-attention output projections qualified.

**Design (no model-graph changes).** Every op of Qwen4's FFN block (hc combine, hc mix, router, top-k, experts, shared
expert, ffn_out) maps token row t of its inputs to token row t of its output. So:
1. *Whole-subgraph split:* an AR subgraph whose nodes are all row-wise runs as half A (rows [0,h)) then half B, each
   in place in the original tensors (cloned nodes with ne[token dim] halved and the data offset by r0 rows). AR(A) runs
   on the side stream while half B computes (Step 1's fork/join).
2. *Lazy waits:* if the previous subgraph was split, the next whole-split subgraph's half A waits only for AR(A) of
   the previous one (side-stream mark 0), and half B for AR(B) (mark 1), instead of a full join. Per layer, three of
   the four half allreduces are then hidden: AR_attn(A) behind out_proj(B), AR_attn(B) behind FFN(A), AR_ffn(A)
   behind FFN(B). AR_ffn(B) stays exposed (attention needs the whole batch). A later extension can split the
   attention subgraph's row-wise prefix too.
3. *Safety:* running all of A before B reorders work relative to the allocator's buffer reuse. At rebuild, the byte
   ranges of every reordered pair (y_A before x_B for x < y) and of every allreduce against the work that runs
   concurrently with it are checked; any overlap rejects that subgraph (or its lazy wait) and it falls back to Step 1
   or the plain path. Row-wise classification: token dim = outermost non-unit dim with T entries; weights (non-compute
   buffers) have none; whitelisted ops only (norms, elementwise, mul_mat, mul_mat_id, get_rows, top-k/argsort,
   softmax without mask, glu, views keeping the token stride, the hc pre/post ops).
4. Needs `LLAMA_TP_HC_TSPLIT=0` on Qwen4 (measured equal speed): with the token split the FFN block's collectives are
   RCCL reduce-scatters/joins, not P2P allreduces.
5. CUDA hook: `ggml_backend_side_stream` modes 16+k (record mark k on the side stream) and 32+k (compute stream waits
   for mark k).
**Costs:** the expert weights are read twice per FFN block (half batches): ~1-2% at ub 2048; ub 4096 halves it.
**Estimate:** with the 8-bit wire the allreduce is ~15% of Qwen4 prefill; hiding ~3/4 of it at ~1/3 cost: **+5-8%**.

## Validation for any step
- Perplexity (corpus, 24 chunks, ub 2048, -sm tensor) must match the non-overlapped run exactly for an exact
  reordering (same arithmetic), or within error if the split changes accumulation order.
- Temp-0 MTP acceptance counts must match exactly.
- Prefill A/B with run/uni.py on both lane orders; watch for the cross-lane crash hazard (run solo probes first).
- rocprofv3 trace should show AR(A) overlapping L_B on the timeline.
