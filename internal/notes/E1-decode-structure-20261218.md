# E1: decode structure work log (started 2026-12-18) - owner: "do not stop until parity or a blocker"

## Goal (parity with Quartz, measured on this host 2026-12-17, same cards/files/client run/uni.py)
| Qwen4-35B-A3B, 2 cards | Quartz a12f198 | ours (fleet config) |
|---|---|---|
| plain decode @2K (Q8_0) | 148.5 t/s | 93-94 (Q8_0), ~105 (Q4_0) |
| chat with MTP (Q8_0) | 230 | 104 (Q8_0), 116 (Q4_0) |
| 27B Q8_0 plain decode | 49.9 | 38.3 |
Prefill is within ~20% (not the E1 target). Flash-Next: Quartz unsupported.

## Known facts (do not re-derive)
- Plain Qwen4 decode step ~9.5 ms (TP2), ~10 ms one card: ~1433 kernels/token; dependent step ~1.65 us whether
  graph-replayed kernel or persistent-kernel barrier (run/ub/chain.hip); tiny kernels overlap neighbours (removing 159
  saved 0.1 ms); small mat-vecs floor ~3.5 us; Q4_0 mat-vec 240-440 GB/s; allreduce ~9.3 us x 80/token.
- Per decode token segments (TP2 trace): 30 GDN segments x 17 kernels, 40 MoE x 14, 10 attention x 27.
- DFlash2 verify of 5 rows ~20.6 ms vs plain step ~10.6 ms; MTP verify (3 rows) cost similar story.
- Quartz decode = one persistent kernel per card per round (qwen4_cycle.h, qwen4_verify_graph.h) with peer WRITES.
- Host rules: peer READS of another card's VRAM wedge cards 0-1 (never); peer writes fine; launch servers only via
  run/lib.sh up (cc-run.sh) under bin/cc-batch.sh; flock /root/gpu.lock; STOP file protocol; builds via bin/cc-build.sh
  (no server resident, >= 25 GB RAM); commit with -c user.name=Claude -c user.email=noreply@anthropic.com, list files,
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>; no model ids in commits; docs under internal/.
- Benchmarks: run/uni.py (2K/9K/18.5K + chat), run/basedec.py (plain decode 3 x 256 tokens), run/dfprof.sh,
  rocprofv3 traces via CC_WRAP (see run/pprof_base.sh); fleet config in internal/status/BEST-SETTINGS.md.

## Plan
1. Measure per-segment cost of a plain step and a 3/5-row verify (rocprof + untraced timing), find where the ~4 ms
   vs Quartz goes: kernel count x step cost, mat-vec efficiency, allreduce, host gaps.
2. Pick the biggest structural lever and implement it behind an env gate; A/B with uni.py/basedec, greedy identity.
3. Repeat.

## Log
