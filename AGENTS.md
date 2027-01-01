# AGENTS.md: set up GLM 5.4 NVFP4 serving end to end

This file is for a coding agent that has to serve
`trishool-ai/GLM-5.4-Abliterated-NVFP4` on vLLM from this repo alone. Follow
the steps in order. Every fact here comes from the files in this repo. The steps work for
GLM 5.4 NVFP4, normal (`RadixArk/GLM-5.4-NVFP4`) and abliterated alike;
for a checkpoint without a bundled `draft/`, point the speculative config
at `Inferact/GLM-5.4-DFlash2`. All measurements are from the abliterated
checkpoint.

This work is from 24 and 25 December 2026, written up on 2 January 2027;
check the [vLLM GLM 5.4 recipe](https://recipes.vllm.ai/zai-org/GLM-5.4)
for anything newer.

The main requirement is the NVFP4 loader patch — but check which
checkpoint you have first. It is needed by the ModelOpt checkpoints
(`RadixArk/GLM-5.4-NVFP4`, `trishool-ai/GLM-5.4-Abliterated-NVFP4`), which
do not load without it. `Inferact/GLM-5.4-NVFP4` on a current official
`vllm/vllm-openai:glm54` image (24 December 2026 or later) loads without
the patch: skip it there. On any newer image, try loading without the
patch first; it fails with a clear error if vLLM's source has moved.
DFlash2 is an optional speed choice.

## 1. Prerequisites

| Item | Required value |
|---|---|
| GPUs | 4× NVIDIA B300, tensor parallel 4, one node — the only setup measured |
| GPU memory | Weights ~435 GiB, ~109 GiB per GPU at tensor parallel 4 |
| Disk | 470 GB for the model, plus container or build space |
| CUDA | 13.2 |
| vLLM | nightly `0.1.dev26450+g3f71d086c`, from the GLM 5.4 vLLM pull request (vllm-project/vllm#77220), which adds `glm_loop` support |
| vLLM commit | `3f71d086c0cc738fdf319daf211d961b1b7f9c48`. Not on public GitHub; the public head of that PR at the time was `f7cfc345b` |
| Model | `trishool-ai/GLM-5.4-Abliterated-NVFP4` on Hugging Face: 298 files, 470 GB. Routed experts NVFP4 (ModelOpt `modelopt_mixed`), everything else BF16 |
| Draft model (only for DFlash2) | `draft/` inside the same model repo, Inferact's GLM-5.4-DFlash2 |
| Python packages for the benchmark | `httpx` |

Details: [hardware-and-versions.md](hardware-and-versions.md).

## 2. Get the model

Download `trishool-ai/GLM-5.4-Abliterated-NVFP4` from Hugging Face. The
examples below assume it is at `/path/to/GLM-5.4-Abliterated-NVFP4`.

## 3. Apply the patches and verify them

Run both from the repo root, in the Python environment where vLLM is
installed:

```bash
python3 patches/patch_glm_loop_nvfp4.py
python3 patches/patch_glm47_later_think_end.py
```

Expected output, one line per script:

```
patched: <path to the vLLM file>
```

If a script was already run, it prints `already patched: <path>` and exits
with 0. That is fine.

Stop if a script exits with an error:

- `vllm.models.glm_loop.nvidia.model not found`: this vLLM has no `glm_loop`
  support. Install the build in step 1.
- `anchor found N times ...; not patching`: the vLLM source is not what the
  patch was written for. Do not edit vLLM by hand to force it. Check whether
  this vLLM already contains the fix before forcing anything.

The first patch is required to load the NVFP4 checkpoint. The second fixes a
parser bug that drops a later `</think>` from an answer; it only matters on
the Python front end.

## 4. Set the timeouts

The first start takes 25 to 37 minutes. Default timeouts give up after about
10 minutes and kill a healthy start. Set both before launching:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_RPC_TIMEOUT=3600000
```

## 5. Launch vLLM

```bash
vllm serve /path/to/GLM-5.4-Abliterated-NVFP4 \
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
  --speculative-config '{"method":"dflash","model":"/path/to/GLM-5.4-Abliterated-NVFP4/draft","num_speculative_tokens":5,"attention_backend":"FLASH_ATTN","kv_cache_dtype":"auto","draft_sample_method":"probabilistic","rejection_sample_method":"block"}'
```

Every flag is explained in [serve/README.md](serve/README.md).

### Optional: DFlash2 or MTP

The `--speculative-config` above turns on DFlash2. The two keys
`"attention_backend":"FLASH_ATTN"` and `"kv_cache_dtype":"auto"` are
required for DFlash2. DFlash2 needed no code patch.

To use the model's own MTP layer instead:

```
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

## 6. Health check

Wait for start-up to finish (25 to 37 minutes on the first start). Then send
one request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.4-abliterated","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":200,"reasoning_effort":"medium"}'
```

Expect HTTP 200 and a JSON reply with a non-empty answer. Always set
`reasoning_effort`: if it is missing, the model runs at Max effort, which is
much slower.

## 7. Benchmark and expected numbers

```bash
cd benchmark
python3 speed_bench.py --url http://localhost:8000 --model glm-5.4-abliterated \
  --profile chat --requests 100 --gap 3 --max-tokens 400 --out chat.jsonl

python3 speed_bench.py --url http://localhost:8000 --model glm-5.4-abliterated \
  --profile agent --sessions 6 --turns 8 --gap 3 --max-tokens 600 --out agent.jsonl
```

Reference results from 25 December 2026, measured through the public API
over the internet, one request at a time:

| What | Reference |
|---|---|
| Chat output speed, median | 196 tok/s (201 tok/s on the earlier run) |
| Chat time to first token, median | 0.75 s (0.80 s on the earlier run) |
| Coding agent output speed, median | 224 to 230 tok/s across the two runs |
| Requests succeeded | 148 of 148 |

A local client skips the network trip, so its time to first token should be
lower. Treat the reference as a guide, not an exact target: the two runs
agreed within about 5%. Full percentiles are in
[benchmark/README.md](benchmark/README.md).

## 8. Known failure signatures

| Signature | Cause | Fix |
|---|---|---|
| `KeyError: '...layers.82.mlp.experts.routed_experts.w2_input_scale'` while loading | NVFP4 loader patch not applied: vLLM looks up quantised layers by looped slot, the checkpoint lists real layers | Run `python3 patches/patch_glm_loop_nvfp4.py` and check it prints `patched:` |
| Start-up fails after ~5 minutes with `not enough values to unpack (expected 2, got 1)` in every worker | DFlash2 draft inherited the main model's sparse MLA attention and `nvfp4_ds_mla` KV | Add `"attention_backend":"FLASH_ATTN"` and `"kv_cache_dtype":"auto"` inside `--speculative-config` |
| Engine killed during start-up after about 10 minutes | Default ready timeouts are shorter than the 25 to 37 minute first start | Set `VLLM_ENGINE_READY_TIMEOUT_S=3600` and `VLLM_RPC_TIMEOUT=3600000` |
| Start fails with plain `--kv-cache-dtype nvfp4` | Plain `nvfp4` KV does not start for this model family | Use `nvfp4_ds_mla` |
| Answers that quote `</think>` lose characters | Python front end `glm47` parser drops a later `</think>` | Run `python3 patches/patch_glm47_later_think_end.py` |
| Long agent chats return empty answers with `finish_reason: "stop"` | An earlier assistant message quoting `</think>` is cut by the chat format | Normalise history before it reaches the engine; see [best-practices.md](best-practices.md) |
| Requests are slow and think for a long time | `reasoning_effort` missing, so the model runs at Max | Set `reasoning_effort` explicitly |
| Cache tests with short prompts show 0 cached tokens | Prefix cache counts whole blocks only | Test with a repeated prefix of 2,000+ tokens |

## 9. Do not

- Do not skip `patches/patch_glm_loop_nvfp4.py` for a ModelOpt checkpoint
  (RadixArk or trishool-ai): it will not load without it. The Inferact
  checkpoint on a current `glm54` image does not need the patch.
- Do not force a patch when it reports that the anchor moved.
- Do not commit API keys, tokens or key files. The benchmark reads its key
  from `BENCH_API_KEY`.
- Do not use plain `nvfp4` as the KV cache dtype.
- Do not pass `--chat-template` when using the Rust front end; it replaces
  the built-in renderer.
- Do not treat DFlash2 as required.
- Do not lower the ready timeouts below the first start time.
