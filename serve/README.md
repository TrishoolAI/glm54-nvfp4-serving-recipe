# Launch command

This is the launch command we use in production, with every flag explained. It assumes
the model is at `/w/glm` and the patches in [../patches/](../patches/) have
been applied.

```bash
python3 patches/patch_glm_loop_nvfp4.py
python3 patches/patch_glm47_later_think_end.py

export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_RPC_TIMEOUT=3600000

vllm serve /w/glm \
  --host 0.0.0.0 --port 8000 \
  --served-model-name glm-5.4-abliterated \
  --tensor-parallel-size 4 \
  --max-model-len 327680 \
  --kv-cache-dtype nvfp4_ds_mla \
  --attention-backend FLASHINFER_MLA_SPARSE \
  --kernel-config '{"sparse_indexer_topk_backend":"flashinfer_gvr2"}' \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --enable-prompt-tokens-details \
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' \
  --speculative-config '{"method":"dflash","model":"/w/glm/draft","num_speculative_tokens":5,"attention_backend":"FLASH_ATTN","kv_cache_dtype":"auto","draft_sample_method":"probabilistic","rejection_sample_method":"block"}'
```

## Every flag, in plain words

| Flag | Why |
|---|---|
| `--served-model-name` | The name clients put in `"model"`. Pick your own. |
| `--tensor-parallel-size 4` | Splits the model across the 4 GPUs. The weights alone are ~435 GiB, ~109 GiB per GPU. |
| `--max-model-len 327680` | The longest prompt+answer, in tokens. We measured no speed or memory cost vs 131,072, so we serve the bigger window. The model's config allows up to 1,048,576, but we have not served that. |
| `--kv-cache-dtype nvfp4_ds_mla` | Stores the attention cache in NVFP4 (352 bytes per token per layer vs 656 for FP8). At 327,680 context this fits 3.39 million tokens of cache per GPU. Plain `nvfp4` will not start for this model family; this is the only NVFP4 KV mode that works here. |
| `--attention-backend FLASHINFER_MLA_SPARSE` | The sparse-MLA attention kernel this model needs on this GPU generation. |
| `--kernel-config …flashinfer_gvr2` | Picks the FlashInfer backend for the sparse indexer's top-k step. |
| `--tool-call-parser glm47` / `--reasoning-parser glm47` | GLM-5.4 uses the GLM-4.7 output format for tool calls and `<think>` reasoning. Without these, tool calls and reasoning come out as plain text. |
| `--enable-auto-tool-choice` | Lets the model decide when to call a tool, as OpenAI-style clients expect. |
| `--enable-prompt-tokens-details` | Adds `cached_tokens` to usage, so clients can see prefix-cache hits. Optional but cheap. |
| `--limit-mm-per-prompt image:0,video:0,audio:0` | Text only. The Python front end refuses GLM-5.4 multimodal input; if you serve text only, say so explicitly. (Image input works on vLLM's Rust front end; see below.) |
| `--speculative-config` | Turns on DFlash2 speculative decoding. See the next table. |

DFlash2 is optional. The NVFP4 checkpoint loads and serves with the model's
own MTP layer too (`{"method":"mtp","num_speculative_tokens":3}`, see
below). The NVFP4 loader patch in [../patches/](../patches/) is the part that
is required either way.

## The speculative config, key by key

| Key | Value | Why |
|---|---|---|
| `method` | `dflash` | DFlash2 decoding. |
| `model` | `/w/glm/draft` | The draft model ships inside the main repo under `draft/`. |
| `num_speculative_tokens` | `5` | The draft guesses 5 tokens per step. We did not measure other values for DFlash2. |
| `attention_backend` | `FLASH_ATTN` | **Required.** The draft is a plain GQA model. Without this key it inherits the main model's sparse-MLA backend and start-up fails after ~5 minutes with `not enough values to unpack (expected 2, got 1)` in every worker. |
| `kv_cache_dtype` | `auto` | **Required**, same reason: `nvfp4_ds_mla` is MLA-only and the draft is not MLA. |
| `draft_sample_method` | `probabilistic` | Sampling for draft tokens. With `rejection_sample_method: block`, raised the draft acceptance rate from 0.59 to 0.70 in our test (on a small stand-in model; we did not isolate it on GLM-5.4). Leave both out for the defaults; everything still works. |
| `rejection_sample_method` | `block` | See above. |

To run without DFlash2, the model's own MTP layer also works:
`{"method":"mtp","num_speculative_tokens":3}`. In our measurements DFlash2 was
9–17% faster with 8–32 concurrent users; MTP was ~4% faster for a single user.

## Environment variables

| Variable | Value | Why |
|---|---|---|
| `VLLM_ENGINE_READY_TIMEOUT_S` | `3600` | The first start takes 25–37 minutes. Default timeouts give up at ~10 minutes and kill a healthy start. |
| `VLLM_RPC_TIMEOUT` | `3600000` | Same reason, for the internal RPC (milliseconds). |
| `VLLM_USE_RUST_FRONTEND` | `1` (optional) | The PR's Rust front end (`vllm-rs`). We use it in production; it serves GLM-5.4 image input, which the Python front end refuses, and it uses its own built-in GLM-5 chat renderer. If you enable it, do not pass `--chat-template`: that replaces the renderer. Text-only serving works fine on the default Python front end. |

## Notes

- **Chat template:** we pass none. On the Python front end the model's own
  template from the repo is used; on the Rust front end a built-in GLM-5
  renderer is used. Both have the `</think>`-in-history quirk described in
  [../best-practices.md](../best-practices.md).
- **Reasoning effort:** this model always reasons, and anything other than an
  explicit effort means **maximum**. Read
  [../best-practices.md](../best-practices.md#always-set-reasoning_effort-the-default-is-max) before
  serving real traffic; it changes your latency and cost several-fold.
- `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, chunked
  prefill and prefix caching are left at vLLM defaults.
