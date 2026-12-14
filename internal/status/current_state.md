# MI50 Fleet — Current State (index)
**Date:** 2026-12-08 · **Author:** Hermes (docs-consolidation pass, CPU-only)
**Repo:** mx-llama.cpp fork · **Branch:** `merge-int4-noquant-20261207` @ `114d7c1d83`
**Scope:** This file is an INDEX. It deliberately duplicates no ledger content — each
section routes you to the authoritative file (DOC MAP, §4). Supersedes the
2026-09-26/29 snapshots that previously lived here (preserved in git history).

> **Best launch settings per model:** see `internal/status/BEST-SETTINGS.md` (kept current; dated, with the
> measurement commit).

## 1. Code state
- Branch tip `114d7c1d83` ("merge: deferred MTP prefill dev_rows accum repair + real
  opt-in gate"), pushed to both remotes (gh + gitea, branch `INT4-noquant`). Tip stack:
  `114d7c1d83` ← `ad87b3c5fc` (mmvq width-invariance fix merge, `eef1247293`) ←
  `0c7fa2328e` (privacy scrub). [verified: git log at tip]
- Fleet binary: `/root/build-int4-ports/bin/llama-server` = **build 13380 @ `114d7c1d83`**
  (provenance: `/root/build-int4-ports/BUILD-PROVENANCE.txt`, "SWAP 2026-12-08" section).
- Binary lineage: `6348094563` → `408f94e8fa` (build 13371, tiled gate) → `2ac3590102`
  (build 13374, fleet-broken: stream-capture SIGABRT; kept as `bin.broken-2ac3590102-crashes`)
  → `5225ba847b` (build 13375, crash fix-forward) → `114d7c1d83` (build 13380, current).
- llama-swap serves **33 entries** (config count, 2026-12-10). The `llama-server` macro in
  `/llama-swap/config.yaml` points at `/root/build-int4-ports/bin/llama-server`, so every
  macro-based entry rides the current fleet binary. Older docs framing an "old setup" are
  stale on this point.
- Worktree map: primary = `/root/wt-review1207` (this branch). Full map = `git worktree
  list` (17 registered trees; 41 `/root/wt-*` dirs exist on disk, some unregistered;
  notable: `wt-tiledgate` @ `408f94e8fa`, `wt-q6kfix` @ `eef1247293`,
  `wt-defpp` @ `22f2fc79f0`, `wt-ports` @ `e0b741a11e`). [verified live 2026-12-08;
  BENCH.md does not carry a worktree list — use `git worktree list`]

## 2. Adopted-decision snapshot (one line each; pointer → record)
- **Tiled gate auto**: `GGML_CUDA_REPACK_Q4_0_TILED` default `auto` @ `408f94e8fa` —
  dense keeps tiled, MoE-id degrades to generic MMQ; fleet MoE Q4_0 prefill recovered.
  → MY-OPEN-ITEMS §81–82 (addenda 70–71); BUILD-PROVENANCE 2026-12-07T11:4x section.
- **MTP head 20261207 adopted**: both Qwen4 entries' drafts swapped to the
  Qwen4-35B-A3B-MTP-updated-20261207 heads (Q4_0 requant + Q8_0 official).
  → MY-OPEN-ITEMS §79 addendum 68.
- **n-max 2**: fleet serving rule `--spec-draft-n-max 2` at np≤2; n-max 3 tested and
  rejected for fleet 2026-12-08 (pooled +3–4%, threshold-fragile; prose −13.5%).
  → BENCH §92 serving guidance; MY-OPEN-ITEMS §88 addendum 77 item 1.
- **TENSOR_2D default ON**: `GGML_CUDA_REPACK_SET_TENSOR_2D` kept ON — byte-identity
  through load evidenced 6/6 seals, triple agreement across 2 builds.
  → MY-OPEN-ITEMS §88 addendum 77 item 2; README flag table.
- **Deferred prefill fixed-but-off** (`22f2fc79f0`): dev_rows accum repair + real opt-in
  gate landed at tip; verdict FIX-WORKS-NO-GAIN → stays disabled.
  → MY-OPEN-ITEMS §94 addendum 83; §88 addendum 77 item 3; merge commit `114d7c1d83`.
- **DFlash2 champion entry SHALLOW=2**: `Qwen3.8-27B-DFlash2-ownhead-adaptive` —
  Q4_0 target + DFlash2 ownhead-Q4_0 draft, `LLAMA_DFLASH_ADAPTIVE=1` +
  `LLAMA_DFLASH_SHALLOW=2`; 2026-12-07 re-baseline, adaptive 2–4 vs fixed-4 =
  +17.9% tg8k (52.43 vs 44.47 t/s). → `/llama-swap/config.yaml`; MY-OPEN-ITEMS §89
  addendum 78.
- **mmvq width fix** (`eef1247293`): Q6_K@4 + Q3_K@2–3 2-warp restore — width-invariance
  regression fixed and verified. → MY-OPEN-ITEMS §91 addendum 80; merge `ad87b3c5fc`.
- **Privacy scrub** (`0c7fa2328e`): LAN IP + username paths scrubbed from tracked ledgers;
  residue checks documented. → `/root/taskABC/privacy-scrub/REPORT.md`; MY-OPEN-ITEMS §93
  addendum 82.

## 3. Open items (index → canonical list)
Canonical running open-item ledger: workstation `~/workspace/MY-OPEN-ITEMS.md`
(append-only; addenda through §97 / addendum 86, 2026-12-08). Named items:
- **add.29–38 era RED row** — head-split campaign verdict: KLD RED (token divergence at
  prefill row 0, KL 14 nats) → NOT ADOPTED; follow-up: design impossible for GQA +
  mirrored KV. Kept as record. → MY-OPEN-ITEMS §76 addenda 39–40.
- **taskL4 Qwen3.8-27B Q8_0 DFlash2 chat entry** — status: DE-FACTO SUPERSEDED. Absent
  from the current fleet config; de-facto replaced by the Q4_0 DFlash2 champion entry and
  the `Huihui-Qwen3.8-27B-abliterated` Q8_0 draft-mtp entry. Live load test on build
  13380 is QUEUED (separate GPU agent; had not run as of 2026-12-08) to determine whether
  the draft-load OOM at `-c 65536` TP2 is binary-independent VRAM capacity or a real
  regression. → `internal/ledgers/taskL4-LEDGER.md` §4.3/§4.5, §5.2, §7 item 1;
  `internal/reviews/REVIEW-LEDGER.md` 2026-12-08 addendum.
- **A2 DSpark KLD lane** — queued: divergence reproduces at tip (first-divergence token 1
  / 3); KLD gate required before any spec-quality claim; ledger warning stays.
  → MY-OPEN-ITEMS §96 addendum 85.
- **KV sweep** — in flight [per 2026-12-08 mission brief; no ledger pointer located —
  pointer UNVERIFIED].
- **i8narrow correctness** — in flight: m3-i8narrow-q40 gate-ON arm +19.5% pp / +15.6% tg
  but smoke outputs degenerate → correctness UNRESOLVED, not adoption-grade until
  greedy-identity + ≥80-token coherence probe closes on the current tip.
  → MY-OPEN-ITEMS §97 addendum 86.

## 4. DOC MAP — which file is authoritative for what
| Question | Authoritative source |
|---|---|
| Measurement history | `internal/bench/BENCH.md` — ~94 numbered sections + dated entries, ends §94 (2026-11-09); append-only |
| Per-campaign raw records | `internal/ledgers/task*-LEDGER.md` (63 files at audit time; moved from repo root 2026-12-08); append-only |
| External review cycle | `internal/reviews/REVIEW-LEDGER.md` (compiled 2026-11-23 + CORRECTIONS + 2026-12-08 addendum) |
| Current state index | `internal/status/current_state.md` (this file) |
| Forward plan | `internal/status/PLAN.md` (rewritten 2026-12-08) |
| Running open-item ledger | workstation `~/workspace/MY-OPEN-ITEMS.md` (append-only, addenda) |
| Fleet binary provenance | `/root/build-int4-ports/BUILD-PROVENANCE.txt` |
| Live fleet config | `/llama-swap/config.yaml` (33 entries, 2026-12-10) |

Ledger discipline: task-star LEDGERs and BENCH.md are historical records — never edit
existing content; append addenda only. Privacy-scrub rules of `0c7fa2328e` apply to every
new doc (no LAN IPs, no home-dir usernames; `~` / REDACTED placeholders).

## 5. Stale-doc audit (docs/ only at audit time — those files now live under internal/notes/ and internal/data/; 2026-12-08, CPU-only)
Flagged with a one-line SUPERSEDED-BY header at top (bodies untouched):
- `internal/notes/upstream-merge-plan-20260926.md` — "PLANNED (not started)" is stale: the merge
  deployed 2026-09-26 (BENCH §41) and the lineage has since moved to INT4-noquant.
- `internal/notes/mtp-reverify-findings-2026-09-26.md` — September snapshot on a retired
  branch/binary; the MTP head was re-adopted 20261207 (addendum 68).

Audited, NOT flagged (historical records or still-current, no contradiction):
`ANALYSIS-np4-dflash-hang.md` (historical analysis; fleet rule is now n-max 2),
`E4-GEMM-restyle-plan.md` (open planning artifact — tip README confirms the prefill GEMM
is still not restyled at dispatch sites), `KLD-LADDER-w4a4-forced.md`,
`r4-tiled-sweep-rootcause.md`, `w4a4-gauntlet-v2.txt`, `w4a4-kernel-notes.md`,
`w4a8-census.md` (still authoritative: packed-int8 NO-GO, cited by addendum 86).
Remaining `docs/` files are upstream llama.cpp docs — out of audit scope.
