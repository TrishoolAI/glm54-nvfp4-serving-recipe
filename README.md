# GLM 5.4 NVFP4 on vLLM: an optimised serving recipe

This is how Trishool (https://trishool.ai) serves GLM 5.4 NVFP4 in
production, on four NVIDIA B300s with vLLM. Run it yourself with the
steps below, or use the same setup through our API.

This repo is a reproducible recipe for serving GLM 5.4 NVFP4 on vLLM,
the normal and the abliterated checkpoint alike. The main thing it
documents is getting this NVFP4 format to load at all: what broke, the
small vLLM patch that fixed it, and how we measured the result. DFlash2
speculative decoding is a separate speed choice, covered further down.

We did this work on 24 and 25 December 2026 and wrote it up on
2 January 2027, so check the
[vLLM GLM 5.4 recipe](https://recipes.vllm.ai/zai-org/GLM-5.4) for
anything newer.

## Why it doesn't run out of the box

vLLM glm54 build, 4× B300:

1. **Quant config not remapped.** GLM 5.4 runs its 28 middle layers twice,
   so vLLM builds 106 layer slots over 78 real layers. The ModelOpt NVFP4
   checkpoint lists quantised modules by real layer number, vLLM looks
   them up by slot, so slots 82 to 105 find nothing and loading fails with
   `KeyError: ...layers.82...w2_input_scale`. Fix:
   [patch_glm_loop_nvfp4.py](patches/patch_glm_loop_nvfp4.py) rewrites
   each entry to cover every slot that runs that layer.
2. **DFlash2 draft inherits the wrong settings.** Without its own
   attention backend and KV format, the draft copies the main model's and
   start-up fails. Fix: config only, `"attention_backend":"FLASH_ATTN"`
   and `"kv_cache_dtype":"auto"` in `--speculative-config`. No code
   change.
3. **A later `</think>` gets dropped.** The `glm47` reasoning parser
   dropped a later `</think>` from answers on the Python front end. Fix:
   [patch_glm47_later_think_end.py](patches/patch_glm47_later_think_end.py).
   Not needed to load the model.
4. **First start looks like a hang.** It takes 25 to 37 minutes (weights,
   kernel autotune, CUDA graphs), longer than the default ready timeouts.
   Fix: raise the timeouts, as [serve/README.md](serve/README.md) shows.

The copy we serve and measured is
[`trishool-ai/GLM-5.4-Abliterated-NVFP4`](https://huggingface.co/trishool-ai/GLM-5.4-Abliterated-NVFP4).
The same steps serve
[RadixArk/GLM-5.4-NVFP4](https://huggingface.co/RadixArk/GLM-5.4-NVFP4),
the base quantisation it is built from; with a checkpoint that has no
bundled `draft/`, point the speculative config at
[Inferact/GLM-5.4-DFlash2](https://huggingface.co/Inferact/GLM-5.4-DFlash2).

## The NVFP4 problem

Point 1 above is the short version. Which checkpoints it applies to:

- The patch is for ModelOpt NVFP4 checkpoints that list their quantised
  modules by real layer number:
  [RadixArk/GLM-5.4-NVFP4](https://huggingface.co/RadixArk/GLM-5.4-NVFP4)
  and
  [trishool-ai/GLM-5.4-Abliterated-NVFP4](https://huggingface.co/trishool-ai/GLM-5.4-Abliterated-NVFP4)
  (built on it) both do.
- vLLM's own NVFP4 checkpoint,
  [Inferact/GLM-5.4-NVFP4](https://huggingface.co/Inferact/GLM-5.4-NVFP4),
  loads on the official `vllm/vllm-openai:glm54` image (24 December 2026
  or later) without this patch, according to the
  [vLLM recipe](https://recipes.vllm.ai/zai-org/GLM-5.4).

## The fix

[patches/patch_glm_loop_nvfp4.py](patches/patch_glm_loop_nvfp4.py) runs
right after vLLM works out the loop layout and rewrites each quantisation
entry so it covers every slot that runs that layer. It changes nothing
else, and it stops with an error if the spot it edits in vLLM has moved,
so a vLLM upgrade can't silently mis-patch.

As of 2 January 2027 there is no stable vLLM release with GLM 5.4 support,
and we have not confirmed whether the newest `glm54` image fixes the
quantisation remap for ModelOpt checkpoints. On a newer image, try loading
without the patch first.

We were not the first to hit this. Others ran into the same remap bug around
the same time, for example on DGX Spark: the
[glm54-gb10 recipe](https://github.com/TheNetEagle/glm54-gb10) describes
the same coda layer renumbering (54 to 77 become 82 to 105).

A second small patch,
[patches/patch_glm47_later_think_end.py](patches/patch_glm47_later_think_end.py),
fixes a parser bug that dropped a later `</think>` from an answer. It is not
needed to load the model. Both patches are explained in
[patches/](patches/).

This repo is for anyone with a multi-GPU node who wants to run this model
themselves: the exact versions, the launch command with every flag
explained, the two vLLM patches, the benchmark we used, and the problems we
hit with their fixes. We keep adding experiments as we try new settings.

If you would rather not run a 470 GB model yourself, the same model is served
at [trishool.ai](https://trishool.ai).

## Results

Our own measurements, 25 December 2026, on the serving setup in this repo
(4× NVIDIA B300, tensor parallel 4, vLLM with the NVFP4 patch applied,
DFlash2 speculative decoding). These requests went to the live endpoint
through the public API, so network time is included.

| What | Result |
|---|---|
| Output speed, chat, median | **196 tok/s** per request |
| Time to first token, chat, median | **0.75 s** |
| Requests succeeded | **148 of 148** |

Exact test conditions: 148 streaming requests sent one at a time, 3 seconds
apart, through a public API over the internet (network time included, so a
local client would see a lower time to first token). 100 chat requests with
synthetic prompts of about 130, 3,000 and 24,000 input tokens, capped at 400
output tokens; 48 coding agent requests (6 sessions × 8 turns, 13k–45k token
context, 72% of input from the prefix cache), capped at 600 output tokens.
Medians are nearest rank p50. Output speed = output tokens ÷ (total time −
time to first token). A first run about 25 minutes earlier agreed within
about 5%. The coding agent requests were faster than chat, because more of
their input was cached: 224 to 230 tok/s median across the two runs.

Full percentiles, the script and the commands are in [benchmark/](benchmark/).

## Runs on plain GPUs

Every step in this repo (the patches, the launch command and the benchmark)
runs on plain GPUs. Separately, the live endpoint at
[trishool.ai](https://trishool.ai) runs this same setup inside confidential
compute, as an extra privacy layer around the engine. You can check that
setup yourself with
[trishool-verify](https://github.com/TrishoolAI/trishool-verify). The
recipe is independent of it: nothing in this repo changes with it on or
off.

## Quick start

1. Get a vLLM build with GLM 5.4 (`glm_loop`) support. We used a nightly from
   the GLM 5.4 vLLM pull request; see
   [hardware-and-versions.md](hardware-and-versions.md).
2. Apply the patches in [patches/](patches/). The NVFP4 loader patch is
   required for the ModelOpt checkpoints (RadixArk and trishool-ai), or
   they will not load; the Inferact checkpoint on a current `glm54` image
   does not need it. The parser patch is optional and only matters on the
   Python front end.
3. Download the model. If you want DFlash2, its draft model is already
   inside the repo, under `draft/`, so there is no separate download.
4. Launch with the command in [serve/](serve/). The short version:

```bash
python3 patches/patch_glm_loop_nvfp4.py
python3 patches/patch_glm47_later_think_end.py

vllm serve /path/to/GLM-5.4-Abliterated-NVFP4 \
  --tensor-parallel-size 4 \
  --max-model-len 327680 \
  --kv-cache-dtype nvfp4_ds_mla \
  --attention-backend FLASHINFER_MLA_SPARSE \
  --kernel-config '{"sparse_indexer_topk_backend":"flashinfer_gvr2"}' \
  --tool-call-parser glm47 --reasoning-parser glm47 --enable-auto-tool-choice \
  --speculative-config '{"method":"dflash","model":"/path/to/GLM-5.4-Abliterated-NVFP4/draft","num_speculative_tokens":5,"attention_backend":"FLASH_ATTN","kv_cache_dtype":"auto"}'
```

The first start takes 25–37 minutes (weight loading, kernel autotune, CUDA
graphs), so raise the ready timeouts first, as [serve/](serve/) shows. That
start time is normal; later starts are faster only if you cache the
compiled kernels. Every flag is explained in
[serve/README.md](serve/README.md).

## Speed: DFlash2 (optional)

DFlash2 is Inferact's draft model for speculative decoding. It is not needed
to load or serve the NVFP4 checkpoint; the model's own MTP layer also works:
`{"method":"mtp","num_speculative_tokens":3}`.

DFlash2 needed no code patch on this vLLM build. It needed two keys in
`--speculative-config`, `"attention_backend":"FLASH_ATTN"` and
`"kv_cache_dtype":"auto"`. Without them the DFlash2 draft inherits the main
model's attention backend and KV format and start-up fails.

In our 24 December tests, DFlash2 and MTP were about even for a single user.
With 8 to 32 users at once, DFlash2 gave 9–17% more total throughput. At 32 users, vLLM with DFlash2 reached 2,344 tok/s in total at the
production 327,680 context (2,403 to 2,404 tok/s in the runs at 131,072
context). Details are
in [the DFlash2 vs MTP vs SGLang experiment](experiments/2026-12-24-dflash2-vs-mtp-vs-sglang/).

## What's in here

- [hardware-and-versions.md](hardware-and-versions.md): the exact GPU, CUDA
  and vLLM build.
- [patches/](patches/): the NVFP4 loader patch, the parser patch, and why
  each one is needed.
- [serve/](serve/): the launch command, every flag in plain words, and the
  environment variables.
- [benchmark/](benchmark/): the benchmark script, the exact commands, the
  prompt set and the results.
- [best-practices.md](best-practices.md): what we learned serving this
  model, written as "do this, or this happens".
- [experiments/](experiments/): one dated folder per experiment, each with a
  goal, a setup, one clear result number and the commands.
  [experiments/NEXT.md](experiments/NEXT.md) lists what we plan to test next.
- [AGENTS.md](AGENTS.md): step by step instructions for a coding agent that
  sets this up end to end. [llms.txt](llms.txt) points to it.
- [CHANGELOG.md](CHANGELOG.md): what changed in this repo and when.

## Credits

We put this serving setup together; we did not build the pieces:

- **Z.ai** made the base model, [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4).
- **RadixArk** made the NVFP4 quantisation,
  [RadixArk/GLM-5.4-NVFP4](https://huggingface.co/RadixArk/GLM-5.4-NVFP4),
  which this model is built on.
- **OpenUncensored** made the refusal edit,
  [OpenUncensored/GLM-5.4-Uncensored](https://huggingface.co/OpenUncensored/GLM-5.4-Uncensored).
- **Inferact** made the DFlash2 draft model,
  [Inferact/GLM-5.4-DFlash2](https://huggingface.co/Inferact/GLM-5.4-DFlash2).
  We did not build DFlash2. Getting it running was configuration work, not
  a code change: vLLM's DFlash2 support worked once we set the right
  `--speculative-config` options (see [serve/](serve/)). The patches in
  [patches/](patches/) fix separate issues (NVFP4 model loading and the
  reasoning parser), not DFlash2.
- The vLLM team and the authors of the GLM 5.4 vLLM pull request, which
  added `glm_loop` support.

## Licence

The code in this repo is MIT licensed ([LICENSE](LICENSE)). The model itself
is under the GLM-5.4 licence; see the
[model card](https://huggingface.co/trishool-ai/GLM-5.4-Abliterated-NVFP4).
