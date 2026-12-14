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

## Open TODO (added 2026-12-14; context: internal/status/BEST-SETTINGS.md, internal/notes/decode-latency-20261211.md)
- [ ] **Qwen4 base decode gap.** Our Qwen4-35B-A3B MTP chat (~111-121 t/s) is about llmx's *plain* decode (~119 on
  2x MI50). Profile a plain Qwen4 decode step (MoE experts, router, allreduce) against llmx and close the base gap.
- [ ] **Qwen4 + DFlash2 drafter.** Quartz reports 216-227 t/s solo on Qwen4-35B-A3B Q8_0 with a DFlash2 drafter. No
  Qwen4 DFlash2 GGUF is on disk (owner decision: download). Then A/B against MTP with the new stack.
- [x] **Prefill allreduce overlap: closed 2026-12-14.** Step 1 (GGML_TP_AR_OVERLAP=1) and Step 2 (=2, row pipelining)
  both work and are exact (27B), but on MI50 an allreduce overlapped with compute slows that compute by about what
  it hides (memory/PCIe interference): Qwen4 -1-2%, 27B neutral. 27B allreduce ceiling is only +7-8% anyway.
  Details: internal/notes/DESIGN-prefill-ar-overlap.md, decode-latency-20261211.md. Do not reopen without a way to
  move the allreduce off the compute path (e.g. SDMA engines) or new hardware.
- [ ] **Prefill gap (owner priority).** 2026-12-14: Qwen4 Q8_0 compute is on par with Quartz; the gap is the
  cross-card sums (internal/notes/prefill-compute-20261214.md). Pull-mode allreduce attempt wedged GPUs 0-1 - see that
  log before touching it. Latest Quartz prefill: 27B Q8_0 688-725 vs ours 547-607; Qwen4 Q8_0 2736-2931
  vs ours 1707-1923; llmx publishes 3139 (Qwen4 Q8_0, 2K). Profile our prompt path per model.
- [ ] **MTP's prefill cost.** Flash-Next prefill 2124 plain vs 1592 with MTP on: the drafter's prompt catch-up (or
  its graphs) costs ~25% of prefill. Measure per model and make it overlap or skip.
- [ ] **Qwen4 long-context decode.** Ours 129 -> 74 t/s from 2K to 18.5K prompts; Quartz 227 -> 200, llmx flat at
  ~135 (sparse attention past ~2K keys). Check whether our verify/draft path uses the QSA index at depth.
- [ ] **Round fusion for the 27B (Quartz-style).** Quartz runs a whole MTP round in one persistent kernel per card
  (round ~1.3x a plain step vs our ~1.9x); our remaining 27B Q8_0 gap to Quartz. Large project; scope first.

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
