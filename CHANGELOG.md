# Changelog

## 2 January 2027

Documentation only; no code, numbers or commands changed.

- Dated the work: done 24 and 25 December 2026, written up 2 January 2027,
  with a pointer to the vLLM GLM 5.4 recipe for anything newer.
- New "Why it doesn't run out of the box" section in the README: the four
  problems and their fixes in short form.
- Said which checkpoints need the loader patch: the ModelOpt ones
  (RadixArk, trishool-ai). Inferact/GLM-5.4-NVFP4 on a current
  vllm/vllm-openai:glm54 image loads without it, per the vLLM recipe;
  not yet confirmed whether the newest image fixes the remap for ModelOpt
  checkpoints.
- Credit: others hit the same remap bug around the same time, for example
  the glm54-gb10 DGX Spark recipe.
- README opens with who we are (Trishool) and how to use the same setup
  through the API; first person plural throughout the repo.
- Benchmark run time given in UTC.
- Linked trishool-verify from "Runs on plain GPUs", so the confidential
  compute setup around the live endpoint can be checked independently.
- Replaced long dashes with plain punctuation.

## Unreleased

- First version: recipe for getting GLM-5.4-Abliterated-NVFP4 to load and
  serve on vLLM, led by the NVFP4 loader patch. DFlash2 speculative decoding
  is covered as an optional speed choice. Launch command, two vLLM patches, the
  25 Dec 2026 benchmark (196 tok/s median chat, 0.75 s median TTFT, 148/148
  requests), serving best practices, and the DFlash2 vs MTP vs SGLang
  experiment.
- Benchmark script made publishable (key from BENCH_API_KEY,
  --url required, conversation header optional). Added AGENTS.md and
  llms.txt for coding agents.
