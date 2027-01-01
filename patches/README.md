# vLLM patches

The first patch is the one that makes the NVFP4 checkpoint load. The
second fixes lost answer text. Both are small, self-contained patches. Each one edits the installed vLLM source
in place, is idempotent, and **fails loudly if vLLM's source has moved** —
so a newer vLLM that has fixed the bug will refuse the patch instead of
being silently mis-patched. Run them once, before `vllm serve`:

```bash
python3 patches/patch_glm_loop_nvfp4.py
python3 patches/patch_glm47_later_think_end.py
```

Both were written against the vLLM build in
[../hardware-and-versions.md](../hardware-and-versions.md). Check whether a
current vLLM still needs them before applying.

## 1. `patch_glm_loop_nvfp4.py` — required, or the model will not load

GLM-5.4 is a looped model: vLLM builds 106 *virtual* layer slots (26 prelude
+ 28×2 loop + 24 coda) over 78 physical layers, and asks the quantisation
config for each layer by its virtual slot number. But the ModelOpt NVFP4
checkpoint lists its quantised layers by *physical* id (3–77). The coda
slots (82–105) find no entry, so those experts are built unquantised, and
loading fails with:

```
KeyError: '...layers.82.mlp.experts.routed_experts.w2_input_scale'
```

The patch rewrites the quantised-layer keys once at load time, from each
physical id to every virtual slot that runs that physical layer. It changes
nothing else.

Which checkpoints need it: ModelOpt NVFP4 checkpoints that list their
quantised modules by real layer number —
[RadixArk/GLM-5.4-NVFP4](https://huggingface.co/RadixArk/GLM-5.4-NVFP4) and
[trishool-ai/GLM-5.4-Abliterated-NVFP4](https://huggingface.co/trishool-ai/GLM-5.4-Abliterated-NVFP4)
(built on it). vLLM's own NVFP4 checkpoint,
[Inferact/GLM-5.4-NVFP4](https://huggingface.co/Inferact/GLM-5.4-NVFP4),
loads on the official `vllm/vllm-openai:glm54` image (24 December 2026 or
later) without this patch, according to the
[vLLM recipe](https://recipes.vllm.ai/zai-org/GLM-5.4). As of
2 January 2027 there is no stable vLLM release with GLM 5.4 support, and I
have not confirmed whether the newest `glm54` image fixes the remap for
ModelOpt checkpoints — the patch stops with an error if the spot it edits
has moved, so on a newer image try loading without it first.

## 2. `patch_glm47_later_think_end.py` — fixes silently lost answer text

vLLM 0.35's `glm47` output parser (Python front end) swallows a `</think>`
the model writes *after* its reasoning has already ended — for example in an
answer that quotes the tag, such as code that handles it. Those characters
simply vanish from the answer, streaming or not. In my repro, an answer
quoting the tag twice kept 50 of 66 characters before the patch and 66 of 66
after.

The patch drops the one parser transition that consumed the tag, so a later
`</think>` comes out as ordinary answer text. The first `</think>` (the real
end of reasoning) is untouched. The Rust front end's parser never had this
bug, so if you run with `VLLM_USE_RUST_FRONTEND=1` you do not need this
patch.

## What I did *not* have to patch

DFlash2 itself needed no code patch on this vLLM build. What it needed was
two keys in `--speculative-config` (`"attention_backend":"FLASH_ATTN"` and
`"kv_cache_dtype":"auto"`), because the GQA draft model must not inherit the
main model's MLA-only attention backend and KV format. See
[../serve/README.md](../serve/README.md).
