# Quartz Q4 plan: 4-bit weights in the Quartz engine (Qwen4-35B-A3B first)

**Written:** 2026-12-18. **Executed by:** local agents. **Reviewed by:** Claude at every checkpoint below, or when stuck.
**Engine:** `/root/cc-workspace/gfx906-quartz` (upstream commit `a12f198`, MIT). Work on a local branch `q4`; never push,
never add remotes. Quartz has no test suite: every claim in a report must come with the command that produced it.

## 1. Goal and first target

Run 4-bit GGUF files in Quartz at **no less than Quartz's own Q8_0 speed**, stretch **+25%**, with quality bounded by
the quantisation itself (gates in section 5).

**First target: Qwen4-35B-A3B Q4_0 (bartowski), 2 cards.** Not Flash-Next UD-Q4_K_XL, because:
- Qwen4 Q4_0 keeps Quartz's existing architecture, model sizes, 2-card split and speculative paths. Only the weight
  format changes, and the Q8_0 file gives a direct A/B of the same model.
- Flash-Next needs everything here plus: Quartz hardcodes the 35B's sizes as compile-time constants; its 4-card mode
  is experimental and not validated on four physical cards; the 27 GB per-layer embedding table must be placed;
  UD-Q4_K_XL mixes K-quant formats (Q4_K/Q5_K gate/up, Q5_1 down, Q6_K, Q8_0), each needing its own path; and the
  UD file is no longer on disk (27 GB free). It becomes Phase 2, reusing this phase's 4-bit kernels.

## 2. Facts (do not re-derive)

**The Q4_0 file is mixed** (`/root/bench-quants/Qwen4-35B-A3B-bartowski/Qwen4-35B-A3B-Q4_0.gguf`, 32.2 GB, vs 60 GB Q8_0):

| type | tensors |
|---|---|
| Q4_0 | experts gate/up (41 layers), experts down (36), qkv_gate (30), ssm_beta_alpha (30), hc_* (all), attn_output, 7 attn_q, 16 ssm_out, token_embd, per_layer_token_embd, nextn/ple projections |
| Q4_1 | experts down + hc_ffn_down_inject in 5 layers |
| Q5_0 | shared expert gate/up/down in 20 layers |
| Q6_K | output.weight (LM head), attn_q in 4 layers |
| Q8_0 | attn_k/v (10 layers), shared expert in 20 layers, 14 ssm_out |
| BF16 / F16 / F32 | indexer q/k proj, output_hc_down/up (BF16 here, Q8_0 in the Q8 file), ple_conv1d, norms |

**How Quartz stores weights:** `quartz/repack.h` + `quartz/loader.cpp` turn each Q8_0 tensor at load into a values
plane (int8 `[N][K]`, K contiguous) and a scale plane (fp16 `[N][K/32]`); the loader refuses other quantised types
(`loader.cpp:39`). Kernels read the planes: `quartz/kernels/gemv.h` (295 lines), the int8 dot in `kernels/dev.h`,
prefill GEMM `kernels/pf_gemm.h` + `arch/qwen4/qwen4_gemm.h`. Weight reads in the Qwen4 engine (approximate
`gemv`/int8-dot call sites): `qwen4_cycle.h` ~69, `qwen4_verify_graph.h` ~23, `qwen4_wide.h` ~19, `qwen4_prefill.h`
~32. The engram rows (`per_layer_token_embd`, 21.8 GB at Q8_0) live in pinned host RAM (`qwen4_ple.h`).

**Reference numbers, Quartz Q8_0 on this host** (2026-12-17, `run/qref.sh`, client `run/uni.py`; prefill t/s at
2K / 9K / 18.5K, decode t/s after the 2K prompt, chat median t/s):

| mode | prefill | decode @2K | chat |
|---|---|---|---|
| plain (`QZ_QWEN4_MTP=0`) | 3019 / 2889 / 3090 | 148.5 | 160 |
| MTP (default) | 2875 / 2715 / 2921 | 228 | 230 |

Bandwidth arithmetic for the stretch goal: Q4_0 is 0.5625 bytes/weight against 1.0625 (ratio 0.53). Speedup =
1 / ((1 - f) + 0.53 f) for a weight-streaming fraction f: f = 0.5 gives +31%, f = 0.7 gives +49%. f is not measured
yet (M3 measures it), and it is lower under MTP (each round's weight reads serve several tokens), so the MTP gain will
be smaller than the plain one. +25% is the target, parity the floor.

## 3. Ground rules (non-negotiable; a violation stops the run)

- **GPU access:** Quartz only through `run/refrun.sh` under `flock /root/gpu.lock` (copy the pattern of
  `run/qref.sh`; it carries the gates of `/root/quartz-guarded.sh`, which launches a different Quartz tree outside the
  workspace and is not used here: gpu.lock, production env, TheRock runtime checked by `ldd`, VRAM-busy refusal, RAM
  guard, one load attempt with `QZ_START_RETRIES=0 QZ_RUN_RESTARTS=0`, TERM-only stop). The llama.cpp comparison legs (M0.3/M0.4, G1/G2) only through `run/lib.sh` `up` (it calls
  `bin/cc-run.sh`, the approved copy of `/root/mi50-run.sh` that sources the production env) inside a script run by
  `bin/cc-batch.sh` (which holds the lock), as `run/e1ab.sh` / `run/e1kl.sh` do. Never a bare `llama-server`,
  `llama-bench` or engine: on this host a bare-env launch can wedge the cards.
- **One engine at a time:** Quartz pins ~21.8 GB of host RAM for the engram table, so no llama.cpp leg may run while
  a Quartz server is up (and refrun refuses to start under 30 GB free). Run the Quartz and llama.cpp legs of a gate
  one after the other, never side by side. Stop only with TERM (refrun does it), never `kill -9` a loading process.
  `QZ_DEVICES=0,1` (or `2,3`); one engine per card pair.
- **Never add GPU peer READS** (one card reading another card's VRAM). They wedged cards 0-1 and needed host restarts.
  Quartz's card exchange uses peer writes; do not change `quartz/core/cards.h`, `quartz/kernels/xchg.h` or
  `quartz/core/link.h` at all in this plan.
- **Disk:** check `df -h /root/cc-workspace` before each milestone; stop and report below 15 GB free. Do not delete
  anything in `/root/bench-quants` (off limits) or other agents' build trees; ask for a cleanup instead.
- **Host RAM:** the box has 40 GB. Quartz pins the engram table (21.8 GB at Q8_0). refrun refuses to start under 30 GB
  free; do not build while an engine runs.
- **Build:** `run/qz-build.sh` (TheRock toolchain, gfx906). Keep the previous `build/bin/libquartz.so` as
  `build/lib-<milestone>-<shortsha>.so` before every rebuild, for A/B.
- **Git:** small commits on `q4`, message lists the files changed; no history rewrites.
- **Measuring:** untraced runs only for speed numbers (rocprofv3 traces exaggerate host gaps). Every speed claim =
  two runs, both numbers reported. A change is "faster" only if both runs beat both baseline runs.
- **Never** loosen a correctness gate to pass a milestone. Report the miss instead.

## 4. Milestones

Each milestone ends with a report (section 6) and a review by Claude before the next one starts.

### M0. Baseline and quality tooling (no engine changes)
1. Branch `q4` at `a12f198`, build, reproduce the reference table above on the Q8_0 file: every number within 3%.
2. Add `QZ_DUMP_TOPK=<path>`: for every generated position, append one JSON line `{"pos", "id", "top": [[id,
   logprob] x 20]}` (log-softmax over the full vocabulary, computed on the host from the logits the engine already
   has; off by default, zero cost when off).
3. Add `run/qzkl.py`: same 24 prompts x 96 greedy tokens as `run/deckl.py` (copy its prompt selection), against Quartz
   (dump) and llama-server (`n_probs` 20); KL over positions with identical context (up to and including the first
   differing token), same output format and the same KL definition as `deckl.py cmp`: KL(ref || cand) summed over
   the reference's top-20 tokens, not renormalised, a token missing from the candidate's top-20 taking the
   candidate's lowest listed logprob. Floors and gates all use this one tool.
4. Measure the floors: (a) Quartz Q8_0 vs llama.cpp Q8_0, same file; (b) llama.cpp Q4_0 vs llama.cpp Q8_0. Note: the
   Q8_0 file is unsloth's 2-file split, the Q4_0 is bartowski's, so floor (b) also carries the two quantisers'
   differences (imatrix, per-tensor type choices). G2 compares Quartz against the same pair, so it stays fair; just do
   not quote (b) as pure quantisation error.
5. Invariant check: Quartz greedy with MTP == greedy without MTP (`return_tokens`), 6 chat prompts, 256 tokens.

**Exit:** reference table reproduced; floors (a) and (b) recorded; MTP invariant holds on Q8_0.

### M1. Load the Q4_0 file by expansion (loader only, no kernel changes)
Expand at load into the existing Q8 planes: Q4_0 (value `q-8`) and Q5_0 (value `q-16`) exactly; Q4_1 and Q6_K by
dequantise -> requantise to Q8_0 blocks; BF16 `output_hc_*` through whatever path the BF16 indexer tensors use, or
expand to Q8 planes. Engram table: expand to Q8 rows (same host footprint as today).
- Host-side unit test `tests/q4_expand_test.cpp`: for every type, expanded values x scale == ggml's dequantisation
  (exact for Q4_0/Q5_0; within 1 Q8 step for Q4_1/Q6_K).

**Exit:** the Q4_0 file serves; quality gates G1-G3 pass; speed equals the Q8_0 reference within 3% (same bytes read).
This is the correctness baseline every later milestone is compared against.

### M2. Q4 device planes and shared kernels
1. **Plane format (write it down in `docs/q4-planes.md` before coding):** 4-bit values `[N][K/2]` bytes, fp16 scales
   `[N][K/32]` as today. The nibble order must let one dword of nibbles become two dwords of int8 with a mask, a
   shift and no shuffles, lined up with the activation int8 layout the Q8 kernels already use. Offset handling:
   prefer `dot(q, y) - 8 * sum(y)` with the activation block sums computed once per activation, over subtracting 8
   per value.
   **Optional per-block min plane:** the format carries an optional min plane (one value per 32-value block,
   alongside the scale), so a block decodes as `scale * q + min`. With the min plane the dot becomes
   `scale * dot(q, y) + min * sum(y)`, using the same activation block sums. This covers Q4_1 now (its 6-layer and
   5-layer tensors can then stay 4-bit instead of expanding to Q8) and Q4_K later: at load, Q4_K's per-256
   super-block (fp16 `d`, `dmin`, 6-bit sub-block scales and mins) converts to one scale and one min per 32-value
   block. Store the scale and min planes as fp32 when the source is Q4_K (`d * sc` is not exact in fp16), fp16
   otherwise. Without a min plane the kernel path is plain Q4_0 (no extra cost).
2. Q4 variants of the `gemv.h` entry points, templated on the plane format (Q8 code path byte-identical to before).
3. `tests/q4_gemv_test.cpp` + microbench: random Q4 weights; the Q4 kernel against the Q8 kernel run on the expanded
   weights must be **bit-identical** when the accumulation order is the same (all values are small integers, the
   int dot is exact). Microbench at the Qwen4 shapes (K x N: 2048x12288, 2048x4096, 4096x2048, 8192x260,
   2048x512 per expert, LM head 2048x124160; confirm each against the GGUF tensor table first, e.g. with
   `gguf-py`'s reader, which reads only the header) reporting us and effective GB/s for Q8 and Q4.

**Exit:** bit-identical vs the expanded path on all shapes; Q4 time <= 0.65x Q8 time on the large shapes (>= 1.5x
faster per matvec); no shape slower than Q8.

### M3. Plain decode on Q4 planes (`QZ_QWEN4_MTP=0`)
Per-tensor format flag in the engine's weight table. Q4_0 tensors use Q4 planes, Q4_1 tensors Q4 planes with the min
plane; Q5_0 / Q6_K / Q8_0 stay on Q8 planes (from M1). Format branches must be uniform per tensor (decided once per phase, never per lane or inside the
inner K loop). Wire every weight read of `qwen4_cycle.h`.

**Exit:** greedy output bit-identical to M1 on the 6 chat prompts and the 24 KL prompts (if M2 was bit-identical);
gates G1-G2 pass; plain decode @2K >= 148.5 (parity), stretch >= 186; VRAM per card reported (expect ~13 GB/card
freed vs Q8_0).

### M4. MTP, verify, wide and batch paths
Wire `qwen4_verify_graph.h`, `qwen4_wide.h`, `qwen4_batch.h` and the target-side reads of the DFlash2 path.

**Exit:** G3 (MTP greedy == plain greedy); batched streams give their solo tokens (Quartz's own guarantee: 2 and 4
streams, greedy); MTP decode @2K >= 228 and chat >= 230 (parity), stretch >= 285.

### M5. Prefill on Q4 planes
`pf_gemm.h` / `qwen4_gemm.h` / `qwen4_prefill.h`: unpack Q4 tiles to int8 in LDS, the GEMM core unchanged.

**Exit:** output unchanged from M4 (G1-G3); prefill 2K / 9K / 18.5K >= 95% of the Q8_0 numbers in both modes.

### M6. Engram table in Q4 (host RAM)
Keep `per_layer_token_embd` as Q4_0 rows in pinned host memory and decode them in the row reader.

**Exit:** output unchanged; host pinned memory reported (expect ~21.8 -> ~11.5 GB); decode within 2% of M5.

### M7 (optional). Native Q6_K LM head, Q4_1 / Q5_0 planes
Only if the M4 profile shows them worth it (the LM head is the largest single read per token).

### Phase 2 (separate plan after M6): Qwen3.8-27B Q4_0 (same kernels, `qwen35` engine wiring), then Flash-Next
(engine sizes as parameters, 4 cards, PLE placement, K-quant planes).

## 5. Quality gates

- **G1 (KL vs the reference engine):** `run/qzkl.py`, Quartz Q4 vs llama.cpp on the same Q4_0 file: mean KL <= max(2x
  floor (a), 0.01), p99 reported.
- **G2 (no added error beyond the quantisation):** KL(Quartz Q4 vs Quartz Q8) within 20% of floor (b) (llama.cpp Q4
  vs llama.cpp Q8).
- **G3 (speculative invariant):** Quartz greedy with MTP == greedy without MTP, token for token.
- Any change to an already-passing milestone re-runs G1-G3.

## 6. Report template (one per milestone, in this repo: `mx-llama.cpp/internal/notes/quartz-q4-M<n>.md`)

```
Milestone / commit range / build library name
What changed (files, one line each)
Correctness: unit tests (command, result), G1 / G2 / G3 (numbers, commands)
Speed: table vs the reference (two runs each), VRAM per card, host pinned memory
Known issues / shortcuts taken / what you were unsure about
```

## 7. Performance mistakes to avoid (the review will check these first)

1. Unpacking nibbles one value at a time or with byte loads: load dwords (or dwordx2/x4), unpack with mask + shift.
2. Dequantising to float and using FMA in the inner loop: stay on int8 dot (`dev.h`), scale once per 32-block.
3. Format checks inside the K loop or divergent per lane: decide per tensor, template where possible.
4. Breaking the loads-first order of existing kernels: weight loads are issued before anything that waits.
5. Raising VGPR use so that occupancy drops: report VGPR/SGPR/LDS per changed kernel (from the compiler's
   `--save-temps` metadata or rocprofv3), before vs after.
6. Uncoalesced scale-plane reads, or a scale read per value instead of per block.
7. Changing the reduction order anywhere in decode: breaks G3 and the batch == solo guarantee.
8. 64-bit index math in inner loops; `%` and `/` by non-constants in inner loops.
9. Measuring with the profiler on, or a single run, or against a different context size than the reference.
10. Touching the card exchange (section 3) to "simplify" a format path.

## 8. When to stop and ask for review

- A gate fails and the cause is not found within one working session.
- The plane format cannot meet the "mask + shift, no shuffles" rule for some kernel.
- Any GPU hang, `Memory access fault`, or a run that needs a TERM retry.
- A speed result below the baseline that persists after the checklist in section 7.
