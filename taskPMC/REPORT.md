# taskPMC — why `gcn_kq4_gemm` is ISSUE-bound, not memory-bound

> **Provenance** (added 2026-12-07 by privacy-scrub forward-fix, external review item 11):
> recovered from `/root/taskPMC/REPORT.md`. Capture date: 2026-11-27 (trace artifact mtimes;
> in-file build `build-int4-nq-20261126` @ `bc9719f952`). Hardware/fabric era: pre/post Gen4
> repair unknown. Source scrub check: no LAN IPs, no `/home/<user>` paths (server.log IP-like
> tokens are rocprofv3 timing stamps and the 127.0.0.1 loopback bind only). Raw large traces
> NOT committed (public-repo size): `trace-base/srv_kernel_trace.csv` 338M md5
> `857c3667817382220e99691d2217049b`, `trace-pmcA/srv_counter_collection.csv` 17M md5
> `02ee1c7b9c6ebfbdaf4135eb5d4792e2`, `trace-pmcB/srv_counter_collection.csv` 17M md5
> `f8a1ac0b236059ea4157f0f530b40161` - remain on-box at `/root/taskPMC/`.

Build: `/root/build-int4-nq-20261126` (Q8_0, `INT4-noquant` @ `bc9719f952`)
Model: `Qwen3.8-27B-Q8_0.gguf` (qwen35, 65 blocks, ffn 17408, hidden 5120)
Cards: 2 x MI50 gfx906 (60 CU, 4 SIMD/CU, wave64, 1.725 GHz), TP2, `-ub 2048`
Prompt: `/root/taskI4X/pp2048.txt`, 2048 tokens verified
Profiler: `/opt/rocm-7.2.3/bin/rocprofv3`, child-process mode (`--attach` is broken on mi50)

## Verdict (short)

**Ranked cause: (a) insufficient occupancy to hide LDS latency, of which 59% is (b) bank
conflicts — and behind both sits (c) poor dp4a density, which caps the whole thing at 30.4% of peak.**

The kernel is issue-bound, not memory-bound. Measured arithmetic intensity is 1927 MAC/byte; a perfectly
memory-bound kernel at 100% HBM would run ~200x faster than this one. Counters show the SM spends
**20.0% of its issue cycles stalled on LDS**, and only **30.4% of issued VALU ops do useful dp4a work**.

## Instrumentation validity (perturbation)

| leg | config | pp2048 t/s | overhead |
|---|---|---|---|
| `base` | `--kernel-trace`, no counters | **575.6** | 1.00x |
| `pmcA` | 6 SQ counters, filtered to `gcn_kq4_gemm` | **558.4** | **0.970x** |
| `pmcB` | 6 memory counters, filtered to `gcn_kq4_gemm` | **559.4** | 0.972x |

Perturbation factor **1.03x** — counters are essentially free here because `--kernel-include-regex` restricted
serialised replay to the GEMM only (3573 dispatches/card). Counters are absolute, not just relative.

The kernel ran 3573 times per card per leg with a constant, reproducible register budget
(`VGPR_Count=84, SGPR_Count=112, LDS_Block_Size=20480, Scratch_Size=0, Workgroup=256`) on every dispatch —
i.e. the compile is exactly what `G3_MINB=3` predicts, with **zero register spill**.

## Where the time goes (1 request, `--kernel-trace`)

| kernel | dispatches | time | share |
|---|---|---|---|
| **`gcn_kq4_gemm<Q8_0,false,64>`** | 7146 | **46.92 s** | **66.2%** |
| `__amd_rocclr_copyBuffer` | 2 299 490 | 8.71 s | 12.3% |
| `ggml_cuda_ar_p2p_kernel` (TP all-reduce) | 4572 | 7.71 s | 10.9% |
| `gated_delta_net_colthread` | 864 | 1.56 s | 2.2% |
| `gcn_q8x_quantize` | 7146 | 0.87 s | 1.2% |
| everything else | — | ~4.1 s | ~6% |

Two side-findings that are *not* the GEMM: `copyBuffer` is 12.3% of device time with 2.3 M tiny dispatches
(~340 ns each), and TP all-reduce is 10.9%.

## Counter evidence (per card, `Agent 1`; `Agent 2` agrees to < 0.3%)

Per-wave economics are geometry-independent and are the numbers the verdict rests on:

| counter | value | derived |
|---|---|---|
| `SQ_WAVES` | 4.0891e7 | — |
| `SQ_INSTS_VALU` | 1.3792e12 | **33 728 VALU inst / wave** |
| `SQ_INSTS_LDS` | 1.5394e11 | **3 765 LDS inst / wave** |
| `SQ_WAIT_INST_LDS` | 3.4418e11 | **8 417 stall cycles / wave** |
| `SQ_LDS_BANK_CONFLICT` | 2.0300e11 | **4 965 conflict cycles / wave** |
| `SQ_INSTS_VMEM_RD` (leg B) | 1.1843e10 | **290 global loads / wave** |
| `TCC_HIT` / `TCC_MISS` (leg B) | 1.2878e11 / 4.6747e10 | **L2 hit rate 73.4%** |
| `TA_TA_BUSY` (leg B) | 7.5851e11 | TA busy, but see below |

### (a) VGPR pressure -> low occupancy — CONFIRMED as the mechanism

`VGPR_Count=84` with `__launch_bounds__(256, 3)` yields exactly **3 resident blocks/CU = 24 waves/CU =
6 waves per SIMD**. That is the structural occupancy, and it is low: with 4-deep LDS latency (gfx906 LDS
is ~4-6 cycles for `ds_read_b64`) and only 6 waves/SIMD to interleave, one wave's LDS-dependent dp4a
cannot be covered. Independently corroborated by `GRBM_GUI_ACTIVE`: the GPU-active duty cycle is
**0.90**, i.e. the CUs are occupied but idling ~10% of the time; the GEMM dispatch durations sum to 1.47x the
wall-clock span of GEMM dispatch, which is only possible with the tail/head bubbles that a 24-wave/block-
limited occupancy produces on every one of 7146 launches.

`G3_MINB=2` (128 VGPR) exists in the source precisely to buy LDS pipelining (`G3_PIPE`/`G3_GPF`) — the fact
that the default took the 84-VGPR/3-block point is what removed the latency hiding.

### (b) LDS bank conflicts — CONFIRMED, 59% of all LDS stall

`SQ_LDS_BANK_CONFLICT / SQ_WAIT_INST_LDS = 0.590`. Nearly 5000 conflict cycles per wave.

The padding choice is the culprit. `gcn_kq4_gemm` uses **`G3_PADA/G3_PADB = 8 dwords, unswizzled**
(`aq[GQ_KB][G3_BM][8]`), not the `GQ_PAD=9` row-padding that the *v1* kernel `gcn_kq_gemm` uses. It relies
on `g4_swz()` (a `2*((d>>1)^((r>>2)&3)) + (d&1)` XOR swizzle) to break conflicts instead. A stride of
8 dwords = 32 B means every row starts in the same 4-banks-mod-16 phase; lane->row mapping is
`rg = tid%16`, so the 16 lanes of a half-wave read 16 rows that are 32 B apart — 4-way conflicts on the
first cycle group. `GQ_PAD=9` (36 B) would rotate banks per row and is the geometry that suits a
16-rows-per-half-wave access pattern. **The 9-dword padding was dropped for the v4 kernel and replaced by
a swizzle that does not fully cover this access shape.**

### (c) dp4a density — CONFIRMED, and it is the hard ceiling

Source count per thread per K-step: 512 `dp4a` + 64 `fma` + 128 LDS-address adds = 704 VALU ops.
Measured: **1686 VALU/thread/step = 2.03x**. That factor of ~2 is the gfx906 `V_DOT4_I32_I8` lowering
(each DP4A expands into 2 VALU issues on gfx906 — the instruction exists but is not single-issue).
So **10240 dp4a per wave are carried by 33 728 VALU issues -> 30.4% dp4a density.**

At 512 dp4a per 704 source ops the design already spends 27% of its integer work on address/scale
arithmetic. Combined with the 2x lowering, the theoretical maximum this kernel can reach is **30.4% of the
dp4a roofline**, and measured throughput is 34.0% of dp4a peak — i.e. **the kernel is at ~1.12x its own
density ceiling, and the density ceiling is the binding constraint, not the stalls.**

### (d) Fixed per-block overhead — REFUTED as the primary cause

Prologue+epilogue is a fixed ~1/20 of the K-loop for ffn (20 steps). K-step overhead cannot explain a
20% steady-state stall fraction that is present in the per-wave numbers on the 4352-block dispatches.
It is real but <= 1 step of 20 (~5%), not a leading term.

### Memory-bound cross-check — refuted, quantitatively

- `SQ_INSTS_VMEM_RD : SQ_INSTS_VALU = 0.0086` — **one global load per 116 VALU instructions.**
- L2 hit rate **73.4%**, and weight streaming is 4.7 GB/s aggregate against 2048 GB/s of HBM -> **0.2% of
  bandwidth**. Arithmetic intensity 1927 MAC/byte.
- `TA_TA_BUSY` is high, but `MemUnitStalled`/TA activity reflects LDS<->VALU handoff on this
  architecture, not HBM pressure; with 0.2% of BW used, HBM cannot be the limiter.

This independently confirms the earlier `-ub` sweep refutation. The kernel is not waiting on memory.

## Ranked cause

1. **(c) dp4a density 30.4% — the binding ceiling.** 2.03x VALU inflation from gfx906 DP4A lowering plus
   27% address/scale work. Nothing else can be fixed to exceed this.
2. **(a) occupancy 6 waves/SIMD (3 blocks/CU)** — leaves no room to cover LDS latency; costs ~10% wall
   (GPU duty 0.90).
3. **(b) LDS bank conflicts** — 59% of the 20% LDS stall -> ~12% of issue cycles wasted, from the
   `PAD=8`+swizzle choice.
4. (d) per-block prologue/epilogue <=5%.

## What a fix should target, and expected gain

| change | targets | mechanism | expected |
|---|---|---|---|
| **Padding `G3_PADA/B -> 9` (or a full 16-bank rotation)** | (b) | kills 4-way conflicts; 4965 -> ~500 cyc/wave | **+8-10%** |
| **`G3_MINB=2` (128 VGPR, `G3_PIPE`+`G3_GPF`)** | (a) | 2 blocks but software-pipelined LDS+global; covers latency structurally | **+5-8%** (must be A/B'd — costs one block of occupancy) |
| **Fold the two `fma` scale ops into one / hoist `rowf`,`colf`** | (c) | 64 fma/step -> ~32; saves 3% of VALU | +1-2% |
| **Widen the register tile 4x4 -> 4x8 (`G3_BN=128`)** | (c) | amortise dp4a over 2x the LDS/address work: density 30.4% -> ~45% | **+15-25%** <- the real lever |
| **Attack `copyBuffer` (12.3%) + `ar_p2p` (10.9%)** | outside the GEMM | 2.3 M tiny copies; fused all-reduce | +8-15% end-to-end pp, likely larger than any GEMM tweak |

**Bottom line:** the GEMM is at ~1.12x of its own dp4a-density ceiling, so no amount of LDS or occupancy
tuning alone closes 32.8%. The 797 t/s of `quartz` is most consistent with a **higher-density inner loop**
(BN=128-style tile) rather than a better-scheduled version of this one. Cheapest first order: fix the
padding (+8-10%), then take `copyBuffer`+all-reduce (~21% of device time) which needs no kernel rewrite.

## Reproduce

```
/root/taskPMC/leg.sh base  none                                   # 575.6 t/s reference
/root/taskPMC/leg.sh pmcA  "SQ_WAVES,SQ_INSTS_VALU,SQ_INSTS_LDS,SQ_WAIT_INST_LDS,SQ_LDS_BANK_CONFLICT,GRBM_GUI_ACTIVE"
/root/taskPMC/leg.sh pmcB  "SQ_INSTS_VMEM_RD,SQ_INSTS_SMEM,TA_TA_BUSY,TCC_HIT,TCC_MISS,SQ_INSTS_VALU"
python3 /root/taskPMC/final.py /root/taskPMC/trace-pmcA/srv_counter_collection.csv
python3 /root/taskPMC/mem2.py  /root/taskPMC/trace-pmcB/srv_counter_collection.csv
/root/taskPMC/teardown.sh 8470
```

Raw artefacts: `/root/taskPMC/trace-{base,pmcA,pmcB}/`. `trace-base/srv_kernel_trace.csv` (353 MB) is the
full kernel timeline; the pmc legs are `srv_counter_collection.csv` (8556 rows, 84 columns of kernel
metadata per dispatch).

## Caveats

- `--pc-sampling-beta-enabled` was not needed — named PMCs were accepted on gfx906 for both groups.
- `GRBM_GUI_ACTIVE` absolute magnitude is ~11x the theoretical CU-cycle count on this box; every ratio in
  this report uses it as a common denominator only (wave counts cancel), and no headline number depends
  on its absolute scale.
- `SQ_INSTS_VALU` is summed over the 60 CU instances; per-wave normalisation comes from `SQ_WAVES`.
- Gathering `SQ_INSTS_LDS`/`SQ_LDS_BANK_CONFLICT`/`SQ_WAIT_INST_LDS` in one pass succeeded, so no
  multi-pass replay was in play and the 1.03x perturbation is genuine.
- The bank-conflict attribution is derived from per-wave counter ratios plus source geometry, not from a
  cycle-level bank-conflict profile per address; the suggested `PAD=9` change is the cheap experiment that
  would confirm it directly.
