# internal/ — internal tracking docs (not upstream surface)

**Created:** 2026-12-08 (janitorial reorganization, owner-approved policy).
Everything under `internal/` was authored by this fork and is NOT part of the
upstream source repo's surface. Repo root and `docs/` keep only upstream-owned
files. All moves were done with `git mv`, so full history follows each file.
No content was deleted; ledger bodies were not edited.

## Directory map

| Directory | Contents | Discipline |
|---|---|---|
| `internal/ledgers/` | 63 `task*-LEDGER.md` campaign ledgers (moved from repo root) | **append-only historical records — never edit existing content; append addenda only** |
| `internal/bench/` | `BENCH.md` — measurement history (~94 numbered sections) | append-only, same rule as ledgers |
| `internal/reviews/` | external review cycle: `REVIEW-LEDGER.md`, `hardware-events.md`, `taskR8`/`R9`/`R10`/`R11` reviews | historical records |
| `internal/status/` | `current_state.md` (index), `PLAN.md` (forward plan), `BEST-SETTINGS.md` (best launch settings per model) | current-state docs — updated in place |
| `internal/notes/` | design notes, findings, plans; `FIXLOG.md`, `PROF-PLAN-dflash-step.md`, `RESOLUTION-B7.md`, `RESULTS-*.md`, `RUN-CARD-*.md`, `FEATURES.md` | mixed — check headers for SUPERSEDED flags |
| `internal/data/` | evidence/result data: E4/E5/E6 CSV+TXT, `w4a4-gauntlet-v2.txt`, task telemetry CSV/TSV/log files | raw data — do not edit |
| `internal/scripts/` | 17 non-upstream task-harness scripts (`task*-drive.sh`, `task*-agg.py`, etc., from repo root) | historical tooling for past campaigns |
| `internal/artifacts/` | 3 whole-bundle campaign artifact dirs moved from repo root (`taskD1-mb/`, `taskK2-mb/`, `taskPMC/`), internal structure preserved | bundles kept intact — do not split |

## Scrub status

Content was privacy-scrubbed at commit `0c7fa2328e` (LAN IPs → `REDACTED-LAN-IP`,
home-directory usernames → `REDACTED-USER`) and verified clean. Re-verified at
this move (2026-12-08): zero residual LAN-IP / home-username hits across
`internal/`; four drive scripts under `internal/scripts/` carried residual
home-username model paths and were normalized to the `REDACTED-USER`
convention in the same commit as this move.

## Old path → new path (complete table, 132 files)

| Old path | New path |
|---|---|
| `taskD1-mb/d1-build-mb.sh` | `internal/artifacts/taskD1-mb/d1-build-mb.sh` |
| `taskD1-mb/d1-cpu-seal.cpp` | `internal/artifacts/taskD1-mb/d1-cpu-seal.cpp` |
| `taskD1-mb/d1-mmvq.cuh` | `internal/artifacts/taskD1-mb/d1-mmvq.cuh` |
| `taskD1-mb/mb-full.log` | `internal/artifacts/taskD1-mb/mb-full.log` |
| `taskD1-mb/mb-quick.log` | `internal/artifacts/taskD1-mb/mb-quick.log` |
| `taskD1-mb/mb-quick2.log` | `internal/artifacts/taskD1-mb/mb-quick2.log` |
| `taskD1-mb/rp_d1_vecdot_test.cu` | `internal/artifacts/taskD1-mb/rp_d1_vecdot_test.cu` |
| `taskK2-mb/k2-mb-sweep.py` | `internal/artifacts/taskK2-mb/k2-mb-sweep.py` |
| `taskK2-mb/mb_k2_head.cu` | `internal/artifacts/taskK2-mb/mb_k2_head.cu` |
| `taskPMC/REPORT.md` | `internal/artifacts/taskPMC/REPORT.md` |
| `taskPMC/trace-base/pp.json` | `internal/artifacts/taskPMC/trace-base/pp.json` |
| `taskPMC/trace-base/srv_agent_info.csv` | `internal/artifacts/taskPMC/trace-base/srv_agent_info.csv` |
| `taskPMC/trace-pmcA/pp.json` | `internal/artifacts/taskPMC/trace-pmcA/pp.json` |
| `taskPMC/trace-pmcA/srv_agent_info.csv` | `internal/artifacts/taskPMC/trace-pmcA/srv_agent_info.csv` |
| `taskPMC/trace-pmcB/pp.json` | `internal/artifacts/taskPMC/trace-pmcB/pp.json` |
| `taskPMC/trace-pmcB/srv_agent_info.csv` | `internal/artifacts/taskPMC/trace-pmcB/srv_agent_info.csv` |
| `docs/BENCH.md` | `internal/bench/BENCH.md` |
| `docs/E4-step0-isa-evidence.txt` | `internal/data/E4-step0-isa-evidence.txt` |
| `docs/E4-step0-results.csv` | `internal/data/E4-step0-results.csv` |
| `docs/E4-step1a-bytegen-results.csv` | `internal/data/E4-step1a-bytegen-results.csv` |
| `docs/E5-gcnkq-results.csv` | `internal/data/E5-gcnkq-results.csv` |
| `docs/E6-hasids-results.csv` | `internal/data/E6-hasids-results.csv` |
| `taskK2-mb.tsv` | `internal/data/taskK2-mb.tsv` |
| `taskK3-mb-full.log` | `internal/data/taskK3-mb-full.log` |
| `taskK3-mb-quick.log` | `internal/data/taskK3-mb-quick.log` |
| `taskL3-telemetry.csv` | `internal/data/taskL3-telemetry.csv` |
| `taskL3b-telemetry.csv` | `internal/data/taskL3b-telemetry.csv` |
| `docs/w4a4-gauntlet-v2.txt` | `internal/data/w4a4-gauntlet-v2.txt` |
| `taskA-LEDGER.md` | `internal/ledgers/taskA-LEDGER.md` |
| `taskA2-LEDGER.md` | `internal/ledgers/taskA2-LEDGER.md` |
| `taskB-LEDGER.md` | `internal/ledgers/taskB-LEDGER.md` |
| `taskB2-LEDGER.md` | `internal/ledgers/taskB2-LEDGER.md` |
| `taskC-LEDGER.md` | `internal/ledgers/taskC-LEDGER.md` |
| `taskC2-LEDGER.md` | `internal/ledgers/taskC2-LEDGER.md` |
| `taskD-LEDGER.md` | `internal/ledgers/taskD-LEDGER.md` |
| `taskD0-LEDGER.md` | `internal/ledgers/taskD0-LEDGER.md` |
| `taskD1-LEDGER.md` | `internal/ledgers/taskD1-LEDGER.md` |
| `taskDG-LEDGER.md` | `internal/ledgers/taskDG-LEDGER.md` |
| `taskE-LEDGER.md` | `internal/ledgers/taskE-LEDGER.md` |
| `taskE1-LEDGER.md` | `internal/ledgers/taskE1-LEDGER.md` |
| `taskE2-LEDGER.md` | `internal/ledgers/taskE2-LEDGER.md` |
| `taskE4-bytegen-LEDGER.md` | `internal/ledgers/taskE4-bytegen-LEDGER.md` |
| `taskE5-gcnkq-LEDGER.md` | `internal/ledgers/taskE5-gcnkq-LEDGER.md` |
| `taskE6-hasids-LEDGER.md` | `internal/ledgers/taskE6-hasids-LEDGER.md` |
| `taskF-LEDGER.md` | `internal/ledgers/taskF-LEDGER.md` |
| `taskG2-LEDGER.md` | `internal/ledgers/taskG2-LEDGER.md` |
| `taskG4-LEDGER.md` | `internal/ledgers/taskG4-LEDGER.md` |
| `taskG4-PHASE2-LEDGER.md` | `internal/ledgers/taskG4-PHASE2-LEDGER.md` |
| `taskG5-LEDGER.md` | `internal/ledgers/taskG5-LEDGER.md` |
| `taskH1-LEDGER.md` | `internal/ledgers/taskH1-LEDGER.md` |
| `taskH2-LEDGER.md` | `internal/ledgers/taskH2-LEDGER.md` |
| `taskH3-LEDGER.md` | `internal/ledgers/taskH3-LEDGER.md` |
| `taskI1-LEDGER.md` | `internal/ledgers/taskI1-LEDGER.md` |
| `taskI2-LEDGER.md` | `internal/ledgers/taskI2-LEDGER.md` |
| `taskJ1-LEDGER.md` | `internal/ledgers/taskJ1-LEDGER.md` |
| `taskJ2-LEDGER.md` | `internal/ledgers/taskJ2-LEDGER.md` |
| `taskK-LEDGER.md` | `internal/ledgers/taskK-LEDGER.md` |
| `taskK1-LEDGER.md` | `internal/ledgers/taskK1-LEDGER.md` |
| `taskK2-LEDGER.md` | `internal/ledgers/taskK2-LEDGER.md` |
| `taskK3-LEDGER.md` | `internal/ledgers/taskK3-LEDGER.md` |
| `taskL-LEDGER.md` | `internal/ledgers/taskL-LEDGER.md` |
| `taskL1-LEDGER.md` | `internal/ledgers/taskL1-LEDGER.md` |
| `taskL2-LEDGER.md` | `internal/ledgers/taskL2-LEDGER.md` |
| `taskL3-LEDGER.md` | `internal/ledgers/taskL3-LEDGER.md` |
| `taskL3b-LEDGER.md` | `internal/ledgers/taskL3b-LEDGER.md` |
| `taskL4-LEDGER.md` | `internal/ledgers/taskL4-LEDGER.md` |
| `taskM-moe35-LEDGER.md` | `internal/ledgers/taskM-moe35-LEDGER.md` |
| `taskM1-LEDGER.md` | `internal/ledgers/taskM1-LEDGER.md` |
| `taskM2-LEDGER.md` | `internal/ledgers/taskM2-LEDGER.md` |
| `taskM3-LEDGER.md` | `internal/ledgers/taskM3-LEDGER.md` |
| `taskM4-LEDGER.md` | `internal/ledgers/taskM4-LEDGER.md` |
| `taskN-FLOOR0-LEDGER.md` | `internal/ledgers/taskN-FLOOR0-LEDGER.md` |
| `taskP-CLEANUP-LEDGER.md` | `internal/ledgers/taskP-CLEANUP-LEDGER.md` |
| `taskP2-LEDGER.md` | `internal/ledgers/taskP2-LEDGER.md` |
| `taskQ-LEDGER.md` | `internal/ledgers/taskQ-LEDGER.md` |
| `taskR-LEDGER.md` | `internal/ledgers/taskR-LEDGER.md` |
| `taskR-SPEED-LEDGER-lane2.md` | `internal/ledgers/taskR-SPEED-LEDGER-lane2.md` |
| `taskS-LEDGER.md` | `internal/ledgers/taskS-LEDGER.md` |
| `taskT-LEDGER.md` | `internal/ledgers/taskT-LEDGER.md` |
| `taskU-LEDGER.md` | `internal/ledgers/taskU-LEDGER.md` |
| `taskV1-LEDGER.md` | `internal/ledgers/taskV1-LEDGER.md` |
| `taskV2-LEDGER.md` | `internal/ledgers/taskV2-LEDGER.md` |
| `taskV2-r7-LEDGER.md` | `internal/ledgers/taskV2-r7-LEDGER.md` |
| `taskV3-LEDGER.md` | `internal/ledgers/taskV3-LEDGER.md` |
| `taskW1-LEDGER.md` | `internal/ledgers/taskW1-LEDGER.md` |
| `taskW2-LEDGER.md` | `internal/ledgers/taskW2-LEDGER.md` |
| `taskW3-LEDGER.md` | `internal/ledgers/taskW3-LEDGER.md` |
| `taskX-LEDGER.md` | `internal/ledgers/taskX-LEDGER.md` |
| `taskX1-LEDGER.md` | `internal/ledgers/taskX1-LEDGER.md` |
| `taskX2-LEDGER.md` | `internal/ledgers/taskX2-LEDGER.md` |
| `taskX3-LEDGER.md` | `internal/ledgers/taskX3-LEDGER.md` |
| `docs/ANALYSIS-np4-dflash-hang.md` | `internal/notes/ANALYSIS-np4-dflash-hang.md` |
| `docs/DESIGN-i8-narrow-kernel.md` | `internal/notes/DESIGN-i8-narrow-kernel.md` |
| `docs/E4-GEMM-restyle-plan.md` | `internal/notes/E4-GEMM-restyle-plan.md` |
| `FEATURES.md` | `internal/notes/FEATURES.md` |
| `FIXLOG.md` | `internal/notes/FIXLOG.md` |
| `docs/KLD-LADDER-w4a4-forced.md` | `internal/notes/KLD-LADDER-w4a4-forced.md` |
| `PROF-PLAN-dflash-step.md` | `internal/notes/PROF-PLAN-dflash-step.md` |
| `RESOLUTION-B7.md` | `internal/notes/RESOLUTION-B7.md` |
| `RESULTS-microbench-addendum.md` | `internal/notes/RESULTS-microbench-addendum.md` |
| `RESULTS-ruquant-spec-redo.md` | `internal/notes/RESULTS-ruquant-spec-redo.md` |
| `RUN-CARD-ruquant-spec-redo.md` | `internal/notes/RUN-CARD-ruquant-spec-redo.md` |
| `docs/mtp-reverify-findings-2026-09-26.md` | `internal/notes/mtp-reverify-findings-2026-09-26.md` |
| `docs/r4-tiled-sweep-rootcause.md` | `internal/notes/r4-tiled-sweep-rootcause.md` |
| `docs/upstream-merge-plan-20260926.md` | `internal/notes/upstream-merge-plan-20260926.md` |
| `docs/w4a4-kernel-notes.md` | `internal/notes/w4a4-kernel-notes.md` |
| `docs/w4a8-census.md` | `internal/notes/w4a8-census.md` |
| `docs/reviews/REVIEW-LEDGER.md` | `internal/reviews/REVIEW-LEDGER.md` |
| `docs/reviews/hardware-events.md` | `internal/reviews/hardware-events.md` |
| `docs/reviews/taskR10-mode-instability.md` | `internal/reviews/taskR10-mode-instability.md` |
| `docs/reviews/taskR11-mode-clock.md` | `internal/reviews/taskR11-mode-clock.md` |
| `docs/reviews/taskR8-determinism.md` | `internal/reviews/taskR8-determinism.md` |
| `docs/reviews/taskR9-floor-on-lds.md` | `internal/reviews/taskR9-floor-on-lds.md` |
| `taskJ2-agg.py` | `internal/scripts/taskJ2-agg.py` |
| `taskL-agg.py` | `internal/scripts/taskL-agg.py` |
| `taskL-chain.sh` | `internal/scripts/taskL-chain.sh` |
| `taskL-drive.sh` | `internal/scripts/taskL-drive.sh` |
| `taskM-drive.sh` | `internal/scripts/taskM-drive.sh` |
| `taskM-drive2.sh` | `internal/scripts/taskM-drive2.sh` |
| `taskQ-drive.sh` | `internal/scripts/taskQ-drive.sh` |
| `taskR-agg.py` | `internal/scripts/taskR-agg.py` |
| `taskR-drive.sh` | `internal/scripts/taskR-drive.sh` |
| `taskR-graft_ownhead.py` | `internal/scripts/taskR-graft_ownhead.py` |
| `taskR-matrix.sh` | `internal/scripts/taskR-matrix.sh` |
| `taskR-supervise.sh` | `internal/scripts/taskR-supervise.sh` |
| `taskS-agg.py` | `internal/scripts/taskS-agg.py` |
| `taskS-drive.sh` | `internal/scripts/taskS-drive.sh` |
| `taskS-lane2.sh` | `internal/scripts/taskS-lane2.sh` |
| `taskS-lc-probe.py` | `internal/scripts/taskS-lc-probe.py` |
| `taskS-q8kld.sh` | `internal/scripts/taskS-q8kld.sh` |
| `docs/PLAN.md` | `internal/status/PLAN.md` |
| `docs/current_state.md` | `internal/status/current_state.md` |
