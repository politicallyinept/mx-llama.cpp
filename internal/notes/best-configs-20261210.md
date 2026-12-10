# Best measured configs, 2026-12-10

Build: branch tip plus the 2026-12-10 fixes. "Harness" numbers are GREEN store runs, "screening" numbers are not verdicts.
Serving decisions are not made here.

| Model | Best decode config | Decode t/s | Basis |
|---|---|---|---|
| Flash-Next UD-Q4_K_XL | 4 cards `-sm tensor`, `--lazy-mode on`, non-shared MTP n-max 2, `GGML_QSA_IDX_FLOOR=2052 GGML_META_FUSION_DEPS=1` | 80.0 / 76.5 (512 / 2048 prompt), chat 53 | screening |
| Qwen4 35B Q4_0 | 2 cards `-sm tensor`, q4_0 KV, MTP n-max 2, floor 2052 + fusion deps | 91.2 tg256 | harness |
| Inkling 2 Mini Q4_K | 1 card, DSpark n-max 2 | 56.3 chat | screening |
| Gemma 4 26B Q4_0 QAT | 2 cards `-sm tensor`, `GGML_CUDA_MOE_VEC=0` | 131.2 tg256 | harness |
| Gemma 4 26B Q8_0 | 2 cards `-sm tensor`, `GGML_CUDA_MOE_VEC=0`; fails the KLD gate by one token | 114.5 tg256 | harness |
| Gemma 4 31B Q4_0 QAT | 2 cards `-sm tensor` | 45.6 | screening |
| Gemma 4 31B Q8_0 | 2 cards `-sm tensor` | 31.8 tg256 | harness |
| Qwen 3.8 27B Q4_0 | 2 cards `-sm tensor` | 48.2 tg256 | harness |

## Flash-Next notes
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
