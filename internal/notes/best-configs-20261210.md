# Best measured configs, 2026-12-10

Build: branch tip plus the 2026-12-10 fixes. "Harness" numbers are GREEN store runs, "screening" numbers are not verdicts.
Serving decisions are not made here.

| Model | Best decode config | Decode t/s | Basis |
|---|---|---|---|
| Flash-Next UD-Q4_K_XL | 4 cards, see "Flash-Next, four cards, afternoon" below | chat 84 plain, MTP n-max 2 89 (greedy) or 84 (temp 0.7) | screening |
| Qwen4 35B Q4_0 | 2 cards `-sm tensor`, q4_0 KV, MTP n-max 2, floor 2052 + fusion deps | 91.2 tg256 | harness |
| Inkling 2 Mini Q4_K | 1 card, DSpark n-max 2 | 56.3 chat | screening |
| Gemma 4 26B Q4_0 QAT | 2 cards `-sm tensor`, `GGML_CUDA_MOE_VEC=0` | 131.2 tg256 | harness |
| Gemma 4 26B Q8_0 | 2 cards `-sm tensor`, `GGML_CUDA_MOE_VEC=0`; fails the KLD gate by one token | 114.5 tg256 | harness |
| Gemma 4 31B Q4_0 QAT | 2 cards `-sm tensor` | 45.6 | screening |
| Gemma 4 31B Q8_0 | 2 cards `-sm tensor` | 31.8 tg256 | harness |
| Qwen 3.8 27B Q4_0 | 2 cards `-sm tensor` | 48.2 tg256 | harness |

## Flash-Next, four cards, afternoon
Build with `-DGGML_HIP_RCCL=ON`. `-sm tensor -fa on --lazy-mode on -b 8192 -ub 2048`, and:

    LLAMA_TP_RECR_SPLIT=1 LLAMA_TP_QSA_QSPLIT=1 LLAMA_TP_QWEN4_SHEXP=1 LLAMA_TP_EXPS_GRAN=64 LLAMA_QWEN4_HC_EARLY=1
    GGML_QSA_IDX_FLOOR=2052 GGML_META_FUSION_DEPS=1 GGML_CUDA_MM_TILE_F=1 GGML_CUDA_HC_INJECT=1 GGML_CUDA_HC_FUSE=1
    GGML_CUDA_SHE_FUSE_KS=2 GGML_CUDA_GDN_AB_DEC=1 GGML_CUDA_GDN_CONV_DEC=1 GGML_CUDA_MOE_SHE=1 GGML_CUDA_GCN_KQ_MOE_Q51=1
    GGML_CUDA_FA_SEL=1                             (decode past about 2K of context; not covered by the KL check below)
    LLAMA_TP_HC_TSPLIT=4                           (hyper-connections of a prefill split by tokens over the cards)
    LLAMA_PLE_READ_AHEAD=1                         (unseen prompts longer than -ub; needs -b larger than -ub)
    GGML_TP_AR_QWIRE=1 GGML_NCCL_AR_WIRE=q8_0 GGML_TP_TS_WIRE=q8_0      (q8_0 transfers, more lossy than the default bf16 / f16)

| Prompt | Prefill t/s | Decode t/s |
|---|---|---|
| 2K | 2114 to 2130 | 77.0 |
| 17K | 1731 to 1825 | 67 |

Those prompts had been run before, so their n-gram rows were in the page cache. Random, unseen tokens (the worst case) with read-ahead:
2K 1448 (cached 2055), 8K 1739 (1949), 16K 1699 (1845); without read-ahead 1389, 1461, 1422. Random 4K reads top out near 88K/s here (loop device).

Chat (ten prompts, 256 tokens, no logprobs): plain 83.7 greedy, 84.1 at temp 0.7; MTP n-max 1 82.3 / 81.8; n-max 2 89.0 / 84.3.
MTP also costs prefill: 1767 against 2114 at 2K. The earlier chat numbers (73 to 75) asked for 20 logprobs per token, which is slow.

- KL against the reference: mean .0115, the same as the layer-split control (.0115). The fixed gate fails on its max for the control too.
- That check is nearly all decode. Prompts (40 rows only), against a run with GGML_CUDA_HC_FUSE=0: mean KL .0080 and 3 top-1 flips with
  everything above, .0052 and 4 flips with GGML_TP_TS_WIRE left at f16.
- GGML_CUDA_FA_SEL=1 was compared with it off on four 6K to 16K prompts: mean KL .00002 over 310 greedy tokens.
- `-ub 4096` is slower at 17K (1210). NCCL ring and buffer settings change nothing.
- Screening numbers, not harness verdicts. MTP: the fused kernels take up to 4 tokens (HC 8), except the delta-net convolution (one).
- Runs right after a load can be up to half as fast: every slow start that was logged had a burst of host page migration
  (pgmigrate_success in /proc/vmstat). Wait until it is quiet before timing.

## Flash-Next notes (morning, before the changes above)
- The n-gram table is one 26.8 GiB tensor. With `--lazy-mode on` (works with `-lm dio`) its rows are read from disk on demand:
  about 3 GB host RAM and 25.7 GB VRAM per card at 16K context, no RAM pressure.
- Plain decode 45 to 47, floor 46 to 49. MTP n-max 3: 74 / 72, chat 54. n-max 5: 74 / 52, chat 44.
- Prefill 640 / 778 t/s plain, 588 / 720 with MTP. `-tps 2`: prefill 670 / 1006, decode 35 / 42.
- `-ub 4096` and `GGML_CUDA_REPACK_KQUANT=1` made no difference; `GGML_CUDA_MOE_VEC=0` was slower.
- The shared MTP sidecar does not load (no token_embd.weight); use the non-shared one.
- With 4 lanes the 2 KV heads cannot be split and the custom all-reduce falls back to the butterfly.

## Host RAM
llama-server's default prompt cache and context checkpoints grew past 10 GB per server under many short requests.
Tests run with `--cache-ram 0 --ctx-checkpoints 0`.
