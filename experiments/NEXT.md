# Next experiments (planned, not run yet)

Ideas queued for a test window. Nothing here has been measured on this
model yet; the numbers are expectations, clearly marked. When one runs, it
gets its own dated folder like the others.

## 1. One engine worker per GPU, instead of tensor parallel 4

**The idea.** Today the engine runs one model split over the four cards
(tensor parallel 4), and with this model's MLA-style KV cache every card
holds the same conversation memory — one set of 3.39M tokens, copied four
times. The alternative layout runs four workers, one per card, with the
experts shared across cards (`--data-parallel-size 4
--enable-expert-parallel --api-server-count 1`): each card then holds its
*own* conversations, so the node holds roughly 9M tokens of KV instead of
3.39M (arithmetic, not measured) — about 139 long coding-agent sessions
instead of ~52.

**The catch.** vLLM sends each new request to the least busy worker and
does not know which card already holds a conversation's cache. Without
help, most follow-up turns would land on the wrong card and re-read the
whole context. vLLM accepts an `X-data-parallel-rank` request header, so
whatever sits in front of the engine has to pin each conversation to its
card. That routing piece is the real work of this experiment.

**Why we expect a gain.** A published run of the same vLLM image on
8× B300 with coding-agent load peaked at about 2× the throughput of the
split layout. Our four-card, NVFP4 case is not that case, which is why
this is an experiment and not a recommendation.

**What to measure.** Tokens per hour at 28/48/64/96 concurrent agent
sessions against the tensor-parallel baseline; per-answer speed (target:
it should not fall below ~35 tok/s median); first token on follow-up
turns with pinned routing (target ~1.5 s median); and the same
quality checks as the baseline. Worth shipping at ≥1.5× tokens per hour;
below 1.2× the layout loses and the baseline stays.

## 2. A no-speculation baseline, and DFlash2's acceptance rate

The [24 Dec experiment](2026-12-24-dflash2-vs-mtp-vs-sglang/) compared
DFlash2 against MTP and SGLang, but never against plain decoding, and we
have no measured acceptance rate for DFlash2 on this model. One run with
`--speculative-config` left out entirely, plus the engine's acceptance
counters from a DFlash2 run, would close both gaps and turn "faster than
MTP" into a real speed-up figure.
