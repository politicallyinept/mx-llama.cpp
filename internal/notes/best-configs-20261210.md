# Best measured configs, 2026-12-10

Build: branch tip plus the 2026-12-10 fixes. "Harness" numbers are GREEN store runs, "screening" numbers are not verdicts.
Serving decisions are not made here.

| Model | Best decode config | Decode t/s | Basis |
|---|---|---|---|
| Flash-Next UD-Q4_K_XL | 4 cards, see "Flash-Next, four cards, afternoon" below | 77.3 / 67.8 plain (2K / 17K prompt), MTP n-max 2 chat median 74.6 vs 73.2 plain | screening |
| Qwen4 35B Q4_0 | 2 cards `-sm tensor`, q4_0 KV, MTP n-max 2, floor 2052 + fusion deps | 91.2 tg256 | harness |
| Inkling 2 Mini Q4_K | 1 card, DSpark n-max 2 | 56.3 chat | screening |
| Gemma 4 26B Q4_0 QAT | 2 cards `-sm tensor`, `GGML_CUDA_MOE_VEC=0` | 131.2 tg256 | harness |
| Gemma 4 26B Q8_0 | 2 cards `-sm tensor`, `GGML_CUDA_MOE_VEC=0`; fails the KLD gate by one token | 114.5 tg256 | harness |
| Gemma 4 31B Q4_0 QAT | 2 cards `-sm tensor` | 45.6 | screening |
| Gemma 4 31B Q8_0 | 2 cards `-sm tensor` | 31.8 tg256 | harness |
| Qwen 3.8 27B Q4_0 | 2 cards `-sm tensor` | 48.2 tg256 | harness |

## Flash-Next, four cards, afternoon
Build with `-DGGML_HIP_RCCL=ON`. `-sm tensor -fa on --lazy-mode on -b 2048 -ub 2048`, and:

    LLAMA_TP_RECR_SPLIT=1 LLAMA_TP_QSA_QSPLIT=1 LLAMA_TP_QWEN4_SHEXP=1 LLAMA_TP_EXPS_GRAN=64 LLAMA_QWEN4_HC_EARLY=1
    GGML_QSA_IDX_FLOOR=2052 GGML_META_FUSION_DEPS=1 GGML_CUDA_MM_TILE_F=1 GGML_CUDA_HC_INJECT=1 GGML_CUDA_HC_FUSE=1
    GGML_CUDA_SHE_FUSE_KS=2 GGML_CUDA_GDN_AB_DEC=1 GGML_CUDA_GDN_CONV_DEC=1 GGML_CUDA_MOE_SHE=1 GGML_CUDA_GCN_KQ_MOE_Q51=1
    GGML_CUDA_FA_SEL=1                             (decode past about 2K of context; not covered by the KL check below)
    GGML_TP_AR_QWIRE=1 GGML_NCCL_AR_WIRE=q8_0      (lossy all-reduce, +4% prefill; leave out for the exact wire)

| Prompt | Prefill t/s | Decode t/s |
|---|---|---|
| 2K | 1732 | 76.1, 77.3 |
| 17K | 1530 | 63.6, 67.8 with GGML_CUDA_FA_SEL=1 |

- KL against the reference: mean .0115, the same as the layer-split control (.0115). The fixed gate fails on its max for the control too.
- That check is nearly all decode. Prompts (40 rows only): mean KL .0075 against a run with GGML_CUDA_HC_FUSE=0, 8 top-1 flips; .0080 and 5 flips without the q8_0 wire.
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
