# Hardware and versions

Everything in this repo was measured on this setup, in December 2026.

| Item | Value |
|---|---|
| GPUs | 4× NVIDIA B300, tensor parallel 4 (one node), the only setup we have measured |
| CUDA | 13.2 |
| vLLM | nightly `0.1.dev26450+g3f71d086c`, a GLM-5.4 "day-0" build from the GLM-5.4 vLLM pull request ([vllm-project/vllm#77220](https://github.com/vllm-project/vllm/pull/77220)) |
| vLLM commit | `3f71d086c0cc738fdf319daf211d961b1b7f9c48`. That exact commit is not on public GitHub (the PR branch moved); the public head of the same PR at the time was `f7cfc345b`. Any later build of that PR with `glm_loop` support should behave the same, but we have only measured this one. |
| vLLM patches | the two in [patches/](patches/), applied on top |
| Model | [`trishool-ai/GLM-5.4-Abliterated-NVFP4`](https://huggingface.co/trishool-ai/GLM-5.4-Abliterated-NVFP4): 298 files, 470 GB. Routed experts NVFP4 (ModelOpt `modelopt_mixed`), everything else BF16 |
| Draft model | `draft/` inside the same repo: Inferact's GLM-5.4-DFlash2, a 3.6 GiB GQA draft, shipped unchanged |

## Memory it needs

- Weights: ~435 GiB, so ~109 GiB per GPU at tensor parallel 4.
- KV cache at `--max-model-len 327680` with `--kv-cache-dtype nvfp4_ds_mla`:
  136 GiB per GPU, which holds 3.39 million tokens, about 10 full-length
  requests at once.
- Disk: 470 GB for the model, plus container/build space.

## Start-up time

Plan for 25–37 minutes on the first cold start. One measured 2,043 s start
broke down as: ~1 min config, ~11 min loading 282 weight shards (435 GB),
~6 min compile and KV setup, ~12 min CuTeDSL kernel compile plus FlashInfer
MoE autotune, ~3 min CUDA graph capture. The FlashInfer
`trtllm_fp4_block_scale_moe` autotune alone runs ~7 minutes on every start
unless you cache it.

Set the engine ready timeout to 3600 s (see [serve/](serve/)); default
timeouts give up long before a cold start finishes.
