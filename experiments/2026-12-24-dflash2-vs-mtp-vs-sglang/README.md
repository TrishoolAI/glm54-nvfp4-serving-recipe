# Experiment: DFlash2 vs MTP vs SGLang (24 Dec 2026)

This is a speed experiment on top of the NVFP4 setup. The NVFP4 checkpoint
already loaded with the patch in [../../patches/](../../patches/); this
experiment only compares decoding options.

## Goal

Pick the decoding setup for serving: vLLM with DFlash2, vLLM with the
model's own MTP layer, or SGLang with its MTP/EAGLE path.

## Setup

One node with 4× NVIDIA B300 (tensor parallel 4), the exact checkpoint and versions in
[../../hardware-and-versions.md](../../hardware-and-versions.md). Same test
scripts for every row. Speed tests: 1,500-token answers at low effort with
1 / 8 / 32 concurrent users, one request per user, at 131,072 context
(single-user figures carry ±10% noise). Soak: 20 minutes at 32 concurrent
users with mixed short and long requests, 10% of them ~30k-token inputs.
Agent test: 16 sessions × 4 turns over a ~6k-token shared prompt.

SGLang ran its GLM-5.4 nightly with its built-in MTP layer (EAGLE, 5
steps); the DFlash2 draft did not load on SGLang (`Unrecognized model`:
the draft's config has no `model_type` SGLang knows).

## Result

**vLLM + DFlash2 was fastest under load, and we shipped it.**

| Setup | 1 user tok/s | 8 users total | 32 users total | Soak: requests in 20 min | Agent first token, turn 1 |
|---|---|---|---|---|---|
| vLLM · DFlash2 (5 tokens) | 162–173 | 876–936 | 2,344–2,404 | **7,056 (0 errors)** | **2.1 s** |
| vLLM · MTP (3 tokens) | 167–174 | 795–809 | 2,116–2,212 | 6,312 (0 errors) | 3.0 s |
| SGLang · MTP/EAGLE (5 steps) | 172 | 803 | 2,105 | 4,461 (0 errors) | 5.8 s |

One clear number: **DFlash2 served 12% more requests than MTP, and 58% more
than SGLang, in the same 20-minute soak, with zero errors everywhere.**

- The 32 user range for DFlash2 runs from 2,344 tok/s, measured at the
  production 327,680 context, to 2,403–2,404 tok/s in the runs at 131,072
  context.
- DFlash2 vs MTP: +9–17% throughput at 8 users, +9–14% at 32. MTP was ~4%
  faster for a single user.
- SGLang tied vLLM on short bursts, then fell behind on sustained mixed
  load, started agents 2.8× slower, took over 45 minutes to cold-start
  (stopped by our own time limit), and returned HTTP 400 when prompt +
  `max_tokens` exceeded the context window (vLLM caps the output instead).
- There is **no no-speculation GLM-5.4 baseline** in this experiment: the
  planned plain-decoding run was dropped from the test window. So "DFlash2
  gain" here always means "vs MTP", never "vs plain decoding".

## Commands

The serve commands are the launch command in [../../serve/](../../serve/)
with the `--speculative-config` swapped per row
(MTP: `{"method":"mtp","num_speculative_tokens":3}`). The load scripts for
this window are not published; the public benchmark script in
[../../benchmark/](../../benchmark/) reproduces the single-stream view.
