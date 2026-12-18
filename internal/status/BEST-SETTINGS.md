# Best known settings per model (4x MI50, gfx906)

**Last updated:** 2026-12-17 (US Pacific). **Fleet section below = what to deploy.** The per-model sections further down
are the evidence and history (A/B tables, older numbers).
**Details and history:** `internal/notes/decode-latency-20261211.md`, `internal/notes/prefill-compute-20261214.md`.

Every setting sits **on top of the production env bundle** (the one the approved launcher sources). Model files are
named by file name; they live in the bench model directory unless noted.

## Fleet configuration (2026-12-17)

**Build: INT4-noquant at or after `526bdbae4`.** Required, not optional: `7965ca19f` fixes a GPU memory fault (captured
graphs replayed into a freed compute buffer) that the Qwen4 settings below can trigger at contexts where the compute
buffer grows mid-session (seen at -c 12288; -c 20480 never hit it). `01f8b7429` (router route) and `526bdbae4`
(strided conv) carry two of the env gates below; older builds ignore those gates silently.

Shared by every MTP config ("new stack"):
```
LLAMA_SCHED_PER_SHAPE=2 GGML_META_SRC_REFRESH=1 GGML_META_TG_FAST=1 GGML_META_TG_CACHE=32
```

### Qwen4-35B-A3B Q4_0, 2 cards (bartowski file; drafter mtp-Qwen4-35B-A3B-Q4_0-newweights.gguf)
```
env:  MX_PRESET=qwen4-tp2 <new stack> GGML_CUDA_AR_P2P_Q8=1 GGML_CUDA_REPACK_Q4_0=0 GGML_CUDA_MOE_CANONICAL=1
      GGML_CUDA_FA_QSA=1 LLAMA_MTP_EH_2D=1 LLAMA_CONV_STRIDED=1 GGML_CUDA_MM_TILE_F_F32_NMAX=384
      LLAMA_MTP_KV_ONLY_CHUNKS=1 LLAMA_MTP_PREFILL_TAIL=2048
args: -ngl 999 -sm tensor -fa on --fit off -c 20480 -b 2048 -ub 2048 -ctk f16 -ctv f16 --parallel 1 --jinja -t 6
      --lazy-mode on --model-draft mtp-Qwen4-35B-A3B-Q4_0-newweights.gguf --spec-type draft-mtp --spec-draft-n-max 2
```
Measured on exactly this config (run/fleetcfg.sh, build at 1f7f0901f, two lane pairs):
- prefill 2K / 9K / 18.5K: **2248-2280 / 2318-2356 / 2241-2277 t/s**; code prompts 1.5K / 6K / 13K: 2426-2434 /
  2322-2337 / 2283-2294
- chat (temp 0): **115-118 t/s**; MTP acceptance 0.64-0.65; no errors
- the prompt tail (last line of env) is worth +4-6% prefill at every depth here (vs 2198-2203 / 2218-2229 / 2134-2156)
- `-c`: memory allows more; the f16 KV costs ~4x the q4_0 KV but only on the 10 attention layers. REPACK_Q4_0=0 must
  be passed explicitly (the production bundle sets 1 and a preset cannot override it).

### Qwen4-35B-A3B Q8_0, 2 cards (unsloth 2-file GGUF; same Q4_0 drafter)
Same env and args as Q4_0 **minus** `GGML_CUDA_REPACK_Q4_0=0 GGML_CUDA_MOE_CANONICAL=1`.

**E1 decode additions (2026-12-18, Q8_0 only, build at or after the E1 commits of 2026-12-18):**
```
GGML_CUDA_MMVQ_WIDEK=8 GGML_CUDA_MOE_COAL_Q8=16 GGML_CUDA_MOE_COAL_Q8_PRE=1 GGML_CUDA_MMVQ_Q8W=1
```
Measured at -c 8192 lanes (run/e1ab.sh, two lane pairs, fleet env otherwise): plain decode 94-98 -> 102-105 t/s, MTP
2K decode 127-134 -> 141-150, MTP chat 105-107 -> 114-116. Decode-path KL vs the fleet path 0.003-0.004 mean (the
reduction-order floor of these changes); widths 1-5 bit-exact for batched verify (widthinv probe). Not measured on
the Q4_0 file (its MoE runs other kernels; WIDEK would also move its hc mat-vecs). Details:
internal/notes/E1-decode-structure-20261218.md. f16 KV, QSA and EH_2D were
measured on Q8_0 (2026-12-16/17); the router route, strided conv and prompt tail run the same graph and kernels but
were measured on Q4_0 only.

### Qwen3.8-Flash-Next Q4_0, 4 cards (bartowski file; drafter mtp-Qwen3.8-Flash-Next-Q8_0.gguf)
```
env:  MX_PRESET=flash-next-tp4-q8wire <new stack> GGML_CUDA_REPACK_Q4_0=0 LLAMA_MTP_SPLIT=1
      GGML_CUDA_FA_QSA=1 LLAMA_MTP_EH_2D=1 LLAMA_MTP_KV_ONLY_CHUNKS=1 LLAMA_MTP_PREFILL_TAIL=2048
args: -ngl 999 -fa on --fit off --lazy-mode on -b 8192 -ub 2048 -c 20480 --parallel 1 --jinja -t 12 -sm tensor
      --model-draft mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2
```
prefill 2K / 9K / 18.5K ~1770 / ~1810 / ~1800, chat ~101. Loads stage the PLE table in host RAM (lowest free ~11 GB):
a host-RAM guard above that needs relaxing for this load. LLAMA_CONV_STRIDED and the router route are not measured on
Flash-Next: leave them off there for now.

### Qwen3.8-27B, 2 cards
Unchanged: see the per-model entries below (Q4_0 with the MTP head, depth 2; Q8_0 depth 3).

### What changed vs the 2026-12-15 fleet settings
Qwen4 (both quants): `-ctk/-ctv f16` instead of q4_0, plus `GGML_CUDA_FA_QSA=1 LLAMA_MTP_EH_2D=1 LLAMA_CONV_STRIDED=1
GGML_CUDA_MM_TILE_F_F32_NMAX=384`; Flash-Next: plus `GGML_CUDA_FA_QSA=1 LLAMA_MTP_EH_2D=1`; all: the build floor.
Qwen4 Q4_0 net: prefill 2K / 9K / 18.5K ~1850 / ~2000 / ~1840 -> ~2260 / ~2340 / ~2260, chat ~121 -> ~117 (within
the chat set's lane spread; the old 121 was at -c 8192).

## How the numbers were measured

- **2K t/s:** decode tokens/s of a reply after a 2048-token prompt (harness `fnx.py ... 2k`).
- **Chat t0 / t0.7:** median decode tokens/s over the chat prompt set (`chat.py`), greedy / temperature 0.7.
- **Acceptance:** MTP draft acceptance over all requests of a run (accepted / drafted).
- Two lanes of two cards each ran A/B pairs in parallel, both lane orders; Flash-Next uses all four cards and ran
  alone. Lane-to-lane spread is about +-2%.

## Reference targets: other engines measured on THIS host (2026-12-17)
Same cards, model files and client (run/uni.py: 4 prompts each at ~2K / 9K / 18.5K, 128 output tokens, then the
6-prompt chat set, temperature 0). Qwen4-35B-A3B Q8_0 (unsloth) and Qwen3.8-27B Q8_0 on 2 cards, Flash-Next Q4_0
(bartowski) on 4 cards. Prefill t/s 2K / 9K / 18.5K, decode t/s after the 2K prompt, chat median t/s.
| model, mode | Quartz a12f198 | llmx main 273be7ac (host-memory sums*) | ours (fleet config) |
|---|---|---|---|
| Qwen4, no drafter | 3019 / 2889 / 3090, 148.5, chat 160 | 2155 / 2011 / 1939, 116, chat 119 | 2385 / 2442 / 2356, 93, chat 97 |
| Qwen4, MTP | 2875 / 2715 / 2921, 228, chat 230 | 2118 / 1978 / 1910, 125, chat 129 | 2245 / 2335 / 2305, 132, chat 104 |
| Qwen4, DFlash2 drafter | 2850 / 2695 / 2846, 161, chat 225 | - | (our DFlash2 path: chat 53-79, see PLAN D3) |
| 27B, no drafter | ~694 / 722 / 698, 49.9, chat 50.8 | 549 / 524 / 481, 45.4, chat 45.5 | 653 / 625 / 595, 38.3, chat 38.3 |
| 27B, MTP | 693 / 734 / 705, 121, chat 96 | 546 / 521 / 478, 94, chat 70 | 641 / 602 / 571, 80, chat 63 |
| Flash-Next, no drafter | not supported | 957 / 917 / 899, 73, chat 77 | 1896 / 1932 / 1864, 87, chat 90 |
| Flash-Next, MTP | not supported | 944 / 908 / 889, 76, chat 94 | 1774 / 1815 / 1803, 103, chat 102 |
| Llaminar 2026-12-15.1 | (runs by the owner's agent pending) | | |
*llmx's own cross-card path (peer writes / peer reads) wedges cards 0-1 on this host (3 times); these runs use a
local diagnostic patch (LLMX_HOST_WRITES_ONLY=1) that sums through pinned host memory, slower than its peer path.
llmx's published numbers with its peer path (EPYC host, own ROCm 7 image): Qwen4 Q8_0 prefill 3139 @2K / 2736 @17K,
decode 136; Flash-Next UD-Q4_K_XL (4 cards) prefill 2208 @2K, decode 84. Llaminar published (Flash-Next UD-Q4_K_XL,
4 cards): prefill 2471 (437 tok), decode 148.7, dynamic MTP 201.5 / 220.5.
Reading: decode is where we trail (Quartz 1.6x plain / 2.2x chat on Qwen4; llmx ahead of us on decode even with
host-memory sums); prefill we beat llmx (host sums) and trail Quartz by ~20% on Qwen4 / ~10% on the 27B.
Our gaps and their causes are tracked as open TODOs in internal/status/PLAN.md.

## Settings shared by every MTP config below ("new stack")

```
LLAMA_SCHED_PER_SHAPE=2      # a scheduler per decode shape, target included
GGML_META_SRC_REFRESH=1      # REQUIRED with LLAMA_SCHED_PER_SHAPE=2 under -sm tensor (else get_rows abort)
GGML_META_TG_FAST=1          # replay a captured token graph without re-splitting
GGML_META_TG_CACHE=32        # token-graph cache entries
```

All four are opt-in (default off) and output-neutral: temp-0 acceptance counts were identical with and without them.

**Two-card models also add `GGML_CUDA_AR_P2P_Q8=1`** (8-bit prefill allreduce wire on the P2P path; decode
unaffected): prefill Qwen4 Q4_0 +8-9% (2K/9K/18.5K 2163/2121/1902 -> 2364/2320/2064), 27B Q4_0 +5%
(575/570/542 -> 606/601/570). Perplexity within error (Qwen4 3.7541 -> 3.7694, 27B 3.3467 -> 3.3513).
Not used by Flash-Next (4-card groups take the RCCL path, which its preset already runs on a q8 wire).

## Per model

### Qwen3.8-27B Q4_0 (2 cards) - depth 2

- Model: `Qwen3.8-27B-Q4_0-mtphead-q4_0.gguf` = `Qwen3.8-27B-Q4_0.gguf` plus a Q4_0 draft head, made with
  `python3 internal/scripts/add_mtp_head.py Qwen3.8-27B-Q4_0.gguf Qwen3.8-27B-Q4_0-mtphead-q4_0.gguf`
- Args: `-ngl 999 -sm tensor -fa on --fit off -c 8192 -b 4096 -ub 4096 --parallel 1 --jinja -t 12 --spec-type draft-mtp --spec-draft-n-max 2`
- Env: new stack + `LLAMA_MTP_REPACK=1 LLAMA_MTP_SPLIT=1 GGML_META_FUSION_DEPS=1` (`GGML_CUDA_REPACK_Q4_0=1` stays as
  in the production bundle: repacked decode is worth 27-33% on this dense model)
- Result: **2K 91.7, chat 77.9, chat t0.7 76.0**, acceptance 3132/4772. Plain decode without MTP: ~50.
- Long-context variant: add `LLAMA_MTP_DEPTH_LO=2` and use `--spec-draft-n-max 3`: **2K 100.5**, chat 74.5.
- Known trade-off: the W4A4 prompt path (default "speed" profile) costs ~0.9% perplexity here (3.347 vs 3.316); the
  alternatives cost far more speed (canonical Q4_0: chat 59; W4A4 off: prefill 598 -> 169 t/s).

### Qwen3.8-27B Q8_0 (2 cards) - depth 3

- Model: `Qwen3.8-27B-Q8_0.gguf` (built-in MTP head)
- Args: as the Q4_0 entry, with `--spec-draft-n-max 3`
- Env: new stack + `GGML_CUDA_REPACK_Q8_0=1 GGML_CUDA_REPACK_Q8_0_STOCK_ACC=0 GGML_CUDA_RP_NC_LDS_Q8=1 LLAMA_MTP_REPACK=1 LLAMA_MTP_SPLIT=1 GGML_META_FUSION_DEPS=1`
- Result: **2K 81.0, chat 59.2, chat t0.7 59.1**, acceptance 3513/6240.
- Depth 2 gives 66.3 / 52.9 / 54.3; the 3/2 switch gives 82.2 / 54.7 / 56.0.

### Qwen4-35B-A3B Q4_0 (2 cards) - depth 2

- Model: `Qwen4-35B-A3B-Q4_0.gguf` (bartowski); draft: `mtp-Qwen4-35B-A3B-Q4_0-newweights.gguf`
- Args (2026-12-15; superseded by the fleet section): `-ngl 999 -sm tensor -fa on --fit off -c 8192 -b 2048 -ub 2048 -ctk q4_0 -ctv q4_0 --parallel 1 --jinja -t 6 --lazy-mode on --model-draft mtp-Qwen4-35B-A3B-Q4_0-newweights.gguf --spec-type draft-mtp --spec-draft-n-max 2`
- Env: `MX_PRESET=qwen4-tp2` + new stack + **`GGML_CUDA_REPACK_Q4_0=0 GGML_CUDA_MOE_CANONICAL=1`**
  (pass REPACK_Q4_0=0 explicitly: the production bundle sets 1 and a preset cannot override it)
- Result: **2K 136.5, chat 121.2, chat t0.7 121.5**, acceptance 3151/4878.
- **Prompt-tail addition (owner choice: prefill at depth):** add `LLAMA_MTP_KV_ONLY_CHUNKS=1 LLAMA_MTP_PREFILL_TAIL=2048`
  (at -c 20480: prefill 2K/9K/18.5K 1922/1945/1763 -> 1854/2004/1837; acceptance 0.627 -> 0.598; 2K unaffected).
- **KV cache f16 (adopted 2026-12-16, measured on build-rccl at the commit of this line):** use `-ctk f16 -ctv f16`
  instead of q4_0 (the args above still show q4_0 for the record). It engages the GCN dense prefill attention
  (fattn-dense-gcn needs f16 K/V). With MTP depth 2, both lane orders: prefill 2K / 9K / 18.5K +1-3% / +1-2% / +3-4%,
  chat +5-7% (2106-2105 / 2061-2077 / 1877-1887 vs 2081-2044 / 2046-2030 / 1824-1809; chat 120-122 vs 114-115).
  Without MTP: +4-5% prefill at 18.5K, decode +4-6%. Cost: ~4x KV memory for the 10 attention layers only.
- **MTP input projections as GEMMs (adopted 2026-12-17):** add `LLAMA_MTP_EH_2D=1`. The drafter's prompt catch-up ran its
  eh_proj / fc_hidden as per-token mat-vecs (~33 ms per 2K prompt); with MTP prefill +3-4% at 2K / 9K / 18.5K,
  acceptance and outputs unchanged (measured on Q4_0; same drafter graph for Q8_0 and Flash-Next).
- **GDN conv on the channels-first view (adopted 2026-12-17, with MTP):** add `LLAMA_CONV_STRIDED=1`. Prompt chunks
  skip one transposed copy per GDN layer: prefill +0.3-1.1%, exact (greedy identical). Measured on Q4_0.
- **Router GEMM for 9-384-token batches (adopted 2026-12-17, measured on Q4_0; same F32 router in Q8_0):** add
  `GGML_CUDA_MM_TILE_F_F32_NMAX=384`. The F32 MoE router (256 x 2048) went to rocBLAS at 9+ tokens, 3-15x slow there
  (9 tokens: 179-215 us per layer); now mm_tile_f. Prefill +0.6-1.7% at 2K (prompt remainders <= 384 tokens), else
  neutral; greedy outputs identical. Its KLD (0.029) equals the Qwen4 noise floor: any numeric change scores ~0.027
  (prefill notes, C1 entry 2026-12-17).
- **Sparse QSA attention (adopted 2026-12-16, build at 0ea83a7c7):** add `GGML_CUDA_FA_QSA=1` (needs the f16 KV above).
  Attention over the 4-token unions of the indexer's selection instead of all keys. With MTP, both lane orders: prefill
  18.5K +9-11%, 9K +3%, 2K unchanged; 35K prompt (no MTP) +21%. Numerically equivalent to the dense path (same keys,
  KLD 0.019 from summation order). Under -sm tensor it also turns on the meta backend's alloc-deps hook.
- Why canonical: the repacked path is slower here (2K 84.7) **and** its W4A4 prompt path hurts quality
  (perplexity 4.476 vs 3.754 canonical).

### Qwen4-35B-A3B Q8_0 (2 cards) - depth 2

- Model: `Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` (unsloth); draft: **`mtp-Qwen4-35B-A3B-Q4_0-newweights.gguf`**
  (better trained and smaller than the Q8_0 draft file: acceptance 0.656 vs 0.605)
- Args: as Qwen4 Q4_0
- Env: `MX_PRESET=qwen4-tp2` + new stack
- Result: **2K 132.8, chat 110.8, chat t0.7 103.7**, acceptance 3174/4836.
- Prompt tail: same addition as Qwen4 Q4_0 applies (same MTP graph); not separately measured on Q8_0.
- **KV cache f16 (adopted 2026-12-16):** `-ctk f16 -ctv f16` as for Q4_0. With MTP, both lane orders: prefill
  2K / 9K / 18.5K -2/+1% / +2% / +3.5-5% (2015-2081 / 2051-2055 / 1884-1892 vs 2057-2058 / 2015-2020 / 1804-1820),
  chat +2-3%.
- **MTP input projections as GEMMs (adopted 2026-12-17):** add `LLAMA_MTP_EH_2D=1`. The drafter's prompt catch-up ran its
  eh_proj / fc_hidden as per-token mat-vecs (~33 ms per 2K prompt); with MTP prefill +3-4% at 2K / 9K / 18.5K,
  acceptance and outputs unchanged (measured on Q4_0; same drafter graph for Q8_0 and Flash-Next).
- **GDN conv on the channels-first view (adopted 2026-12-17, with MTP):** add `LLAMA_CONV_STRIDED=1`. Prompt chunks
  skip one transposed copy per GDN layer: prefill +0.3-1.1%, exact (greedy identical). Measured on Q4_0.
- **Router GEMM for 9-384-token batches (adopted 2026-12-17, measured on Q4_0; same F32 router in Q8_0):** add
  `GGML_CUDA_MM_TILE_F_F32_NMAX=384`. The F32 MoE router (256 x 2048) went to rocBLAS at 9+ tokens, 3-15x slow there
  (9 tokens: 179-215 us per layer); now mm_tile_f. Prefill +0.6-1.7% at 2K (prompt remainders <= 384 tokens), else
  neutral; greedy outputs identical. Its KLD (0.029) equals the Qwen4 noise floor: any numeric change scores ~0.027
  (prefill notes, C1 entry 2026-12-17).
- **Sparse QSA attention (adopted 2026-12-16, build at 0ea83a7c7):** add `GGML_CUDA_FA_QSA=1` (needs the f16 KV above).
  Attention over the 4-token unions of the indexer's selection instead of all keys. With MTP, both lane orders: prefill
  18.5K +9-11%, 9K +3%, 2K unchanged; 35K prompt (no MTP) +21%. Numerically equivalent to the dense path (same keys,
  KLD 0.019 from summation order). Under -sm tensor it also turns on the meta backend's alloc-deps hook.

### Qwen3.8-Flash-Next Q4_0 (4 cards) - depth 2

- Model: `Qwen3.8-Flash-Next-Q4_0-00001-of-00003.gguf` (bartowski); draft: `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`
- Args: `-ngl 999 -fa on --fit off --lazy-mode on -b 8192 -ub 2048 -c 8192 --parallel 1 --jinja -t 12 -sm tensor --model-draft mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2`
- Env: `MX_PRESET=flash-next-tp4-q8wire` + new stack + **`GGML_CUDA_REPACK_Q4_0=0`** (+ `LLAMA_MTP_SPLIT=1`, no effect
  measured). The preset carries `LLAMA_PLE_SHARD=1`: the PLE table is staged through host RAM once at load (lowest
  free RAM ~11 GB during load), so a host-RAM guard above that needs relaxing for this load.
- Result: **2K 126.4, chat 102.4, chat t0.7 96.6**, acceptance 3098/4661. Plain decode: 84.3 / 92.4.
- **MTP input projections as GEMMs (adopted 2026-12-17):** add `LLAMA_MTP_EH_2D=1`: prefill 2K 1659-1661 -> 1767-1774
  (+6.6%), 9K 1694-1698 -> 1812-1815 (+6.9%), 18.5K +0.7%; chat, acceptance and greedy outputs unchanged.
- **Sparse QSA attention (adopted 2026-12-16):** add `GGML_CUDA_FA_QSA=1` (KV cache stays the default f16): prefill
  18.5K +3.5% (1725 -> 1784-1787 with MTP + prompt tail), 2K / 9K / chat unchanged; numerically equivalent (KLD 0.016).
- **Prompt-tail addition (owner choice: prefill at depth):** add `LLAMA_MTP_KV_ONLY_CHUNKS=1 LLAMA_MTP_PREFILL_TAIL=2048`
  (at -c 20480: prefill 2K/9K/18.5K 1590/1600/1478 MTP default -> 1653/1691/1721, i.e. 18.5K equal to MTP off
  (1708); acceptance 0.742 -> 0.702; chat 95.5 -> 101.1).

## Measured and rejected (do not re-test without a new reason)

- `LLAMA_MTP_DEFERRED_PREFILL=1`: GPU memory aperture fault with the new stack. Do not use.
- f32 allreduce wire (`GGML_CUDA_AR_BF16_THRESHOLD=0`, upstream's): -15% prefill vs the fork's bf16 wire.
- `GGML_TP_AR_OVERLAP=1` / `=2` (allreduce overlap Steps 1 and 2): exact (27B) but no prefill gain; Step 2 is -1-2% on
  Qwen4 (the MI50 slows compute next to an in-flight allreduce by about what it hides).
- `GGML_CUDA_GCN_GEMM_SPLIT=1` (no split-K) neutral; `GGML_CUDA_AR_P2P_LARGE_BLOCKS=16` -3% prefill.
- Flash-Next-style 8-bit RCCL wires and `LLAMA_TP_HC_TSPLIT=0` on Qwen4: no change.

- Per-token adaptive depth (`--spec-draft-p-min`): much slower on every model (shape churn).
- 3/2 depth switch on MoE models (Qwen4, Flash-Next): slower than depth 2.
- W4A4 int4 activations for the drafter (`GGML_CUDA_W4A4_DRAFT=1`) and u4 mat-vec geometry sweeps: no gain.
- DFlash2 drafter on 27B Q4_0: 2K 87.1 but chat 43.7 (drafter cost on short prompts; not target rebuilds).
- `LLAMA_SCHED_PER_SHAPE=2` **without** `GGML_META_SRC_REFRESH=1`: aborts within a few requests.
