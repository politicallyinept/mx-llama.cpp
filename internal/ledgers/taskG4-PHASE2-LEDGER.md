# taskG4 PHASE-2 LEDGER -- per-width Q4-LDS gating, d4 cell, fleet adoption

> **Provenance** (added 2026-12-07 by privacy-scrub forward-fix, external review item 11):
> recovered from `/root/wt-rq6-kt/taskG4-PHASE2-LEDGER.md` (three identical copies, md5
> `29a6ce4ee4729bdf4427a9e9a41f5e3b`; also under `/root/taskRQ6/src/` and
> `/root/taskRQ6/srcmin/`). Capture date: 2026-11-17 (in-file date). Hardware/fabric era:
> pre/post Gen4 repair unknown. Source scrub check: no LAN IPs, no `/home/<user>` paths, no
> username strings. Body below is verbatim from source.

Branch int4-g4-phase2 (INT4-noquant tip 64f522e88b + gate commit 170fc2a514).
Build /root/build-g4p2 (BUILD-RC=0, provenance src_sha=170fc2a514). Date 2026-11-17. No push.

## 1. Per-width gate (GGML_CUDA_RP_Q4_NC_LDS) -- SHIPPED in 170fc2a514

taskQ gate routed every repacked Q4_0 nc width 4..8 at the requested wave.
Phase-2 microbench at the EXACT TP2 per-card serving shapes (g4-mb-q4lds-p2,
median of 7x30, ALL BIT-MATCH BARS PASS, 63 rows, /root/taskG4/g4-mb-p2.out).
Worst-case gain across the six per-card shapes (ffn gate/up 5120x8704,
ffn_down 8704x5120, attn_qkv 5120x5120, attn_gate 5120x3072, ssm_out/attn_out
6144x2560, attn_q 5120x6144), LDS twin vs generic shape of the same arm:

    T    W=8 u4act   W=8 affine    W=4 u4act   W=4 affine
    4      -10.8       +15.3         +0.8        +19.5
    5       -3.8       +18.9         -4.6         -1.1
    6       +1.0       -20.8         -3.1         +0.7
    7      +41.5       -11.1        +26.2        +14.1
    8      +65.4        -0.7        +48.2        +24.1   (pct)

rp_q4_nc_lds_wave_for routes ONLY strictly-positive cells at measured-best
wave: at 8, u4act admits T=6..8 (W8), affine admits T=5 (W8) + T=4 (W4); at
4, u4act T=4,7,8, affine T=4,6,7,8. Waves 2/16 keep the legacy window (not
measured per width). Widths 2-3 never route (taskJ2 staging finding). Kernel
unchanged: routing only; the LDS twin stays bit-identical to the generic nc
shape per arm (all mb bit bars + e2e probes + bit-equal acceptance below).

Key width facts: d7-class champion verifies at T=8 (u4act); d4-class champion
verifies at T=5 on the AFFINE arm (floor-ON default 128) where the twin is
+19..+56% at W8 -- the d4 cell the taskU/V grids never combined.

## 2. E2e paired A/B on the final gated build (/root/taskG4p2/e2e)

All arms source production-env (REPACK_Q4_0=1 from the bundle => Q4_0 tensors
repacked, nc window live in every arm). d7 arms: f0ldsq4kv family (floor-0
u4act, depth 7, RP_Q8_NC_LDS pair) +- RP_Q4_NC_LDS=8. d4 arms: fleet Q4_0
entry config (floor-ON affine, depth 4, STOCK ownhead drafter per owner
revert 2026-11-17) +- RP_Q4_NC_LDS=8. GPU pair 1,3, witness per leg.

    leg        tg_t_s_median  accept   mal      probe sha16       canon
    d7-ctrl    15.58          0.2493   2.7449   77841cb6a251235d  YES
    d7-cand    38.90          0.2493   2.7449   77841cb6a251235d  YES   +149.7%
    d4-ctrl    40.14          0.3480   2.3922   77841cb6a251235d  YES
    d4-cand    43.92          0.3480   2.3922   77841cb6a251235d  YES   +9.4%

Acceptance bit-equal within each pair => gate is numerically neutral at both
depths on the final build. VERDICT: gate clears at d7 (+149.7%) AND d4
(+9.4%) => adopted on the serving entry (section 3).

## 3. BASELINE ANOMALY -- uwave->tip walk regression (program finding, NOT the gate)

The ctrl arms land far below their historical references: d4-ctrl 40.14 vs
adopt a-ctrl 57.41/0.4377/2.7508 (build-uwave, byte-identical env/args/files/
pair -- verified by witness diff), d7-ctrl 15.58 vs phase-1 51.17/0.3301
(build-uwave). Per-prompt acceptance shifts are non-uniform (dialogue
0.642->0.265, econ 0.661->0.299, math 0.578->0.709, code 0.888->0.849) =>
draft/target walk divergence introduced somewhere in the uwave(e9b3e3197,
Nov 14)->tip merge range (k1-headsplit, k2-headkernel, k3-q6lds, fix4,
d0-determ, dg-graphreplay, d1-vecdot). The FLEET build ab115415bf (Nov 16,
currently serving) is inside that range; tip minus fleet = docs + this
default-OFF gate commit, so the fleet build should reproduce the shifted
walk (accept ~0.348 on this bench, not 0.4377). The 64-token greedy probe is
canonical on both eras, so the divergence is beyond the probe horizon.
ar-qwire (the one numerics-capable merge) is opt-in on the dead RCCL path --
excluded. RECOMMEND a dedicated bisect lane; the owner's "~57.48 class"
serving reference likely predates the regression. The G4 gate is bit-identical
and therefore neither cause nor cure; it recovers most of the nc-path speed
loss on tip (d4-cand 43.92 vs ctrl 40.14; d7-cand 38.90 vs ctrl 15.58).

## 4. Fleet adoption (applied 2026-11-17)

- Backup: /llama-swap/config.yaml.bak-g4p2-1794944645
  ONE-LINE REVERT: cp that file back (llama-swap runs --watch-config, hot reload).
- Binary promotion: macro llama-server /mnt/old/build-fleet -> /root/build-g4p2.
  Provably inert for every other profile: build-g4p2 = fleet build + docs
  commits + this gate (default OFF => identical code paths).
- Qwen3.8-27B-Q4_0 entry env += GGML_CUDA_RP_Q4_NC_LDS=8 (d4 cell cleared);
  description updated (stock drafter per owner revert + gate adoption noted).
- Load smoke: first attempts hit "upstream command exited prematurely" --
  diagnosed as VRAM contention: taskR legs squat GPU1 (fleet entry uses
  --device ROCm1,ROCm0). Manual run of the exact entry command with the gate
  env confirmed: q4_0 repack active on both devices + gate banner
  "RP_Q4_NC_LDS=8 ACTIVE ... per-width admission" printed; failure only at
  -c 65536 pp-buffer alloc while GPU1 busy. Automated retry watcher
  (/root/g4p2-smoke.sh) SUCCEEDED when GPU1 freed: llama-swap loaded the
  entry on build-g4p2, chat completion OK, canonical probe verified on the
  child (77841cb6a251235d), TERM teardown clean (child gone, VRAM 0).
  Result: /root/taskG4/g4p2-smoke.result.
- d7-class entry: DOES NOT EXIST in config.yaml (no MIN_TOKENS=0 /
  draft-n-max 7 profile; f0ldsq4kv family was never a serving profile).
  The pending GGML_CUDA_RP_Q6K_LDS=8 (taskD0 +1.52%, measured at wave 4;
  e5-supp microbench shows W8 >= W4) therefore has NO landing entry --
  flagged for owner: create a d7-class profile or drop the pending item.
  Q6K was NOT added to the Q4_0 entry (unmeasured at d4; out of brief scope).

## 5. Ops notes

- Cleared two orphaned `timeout 900` husks (taskR, PIDs 108078/112367, 2.5h/
  1.9h elapsed, zero CPU/VRAM, SIGTERM-blocked, PPID=1, no children) blocking
  build quiescence; SIGKILL safe (not live servers, no GPU state).
- Fleet daemon env (start.sh) exports GGML_CUDA_REPACK_Q4_0=1 => every fleet
  profile already repacks Q4_0 and reaches the nc window; the Q4 gate is
  meaningful for any Q4_0 serving profile that opts in via env.
- mb/e2e drivers: /root/g4-build-mb-p2.sh, /root/g4p2-mb-run.sh,
  /root/g4p2-e2e-drive.sh (train), /root/g4p2-agg.py, /root/g4p2-build.sh,
  /root/g4p2-adopt.sh, /root/g4p2-smoke.sh; raw data /root/taskG4p2/e2e/.
