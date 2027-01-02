# Benchmark

The numbers in the top level README come from this script and these
commands, run on 25 December 2026 against the setup in
[../hardware-and-versions.md](../hardware-and-versions.md).

## The script

[`speed_bench.py`](speed_bench.py) sends one streaming request at a time to
an OpenAI-compatible `/v1/chat/completions` endpoint, with a pause between
requests. Everything it sends is synthetic filler generated in the script.
It sends no real prompts, and no prompt or answer text is ever stored; it records
counts and timings only.

It measures, per request:

- **Time to first token (TTFT):** seconds from sending to the first streamed
  token (reasoning, answer or tool call, whichever comes first).
- **Output speed:** output tokens ÷ (total time − TTFT), i.e. decode speed
  once tokens start flowing.

and reports nearest-rank p50/p90/p95/p99.

Two profiles:

- `chat`: single prompts in three sizes (about 130, 3,000 and 24,000 input
  tokens, in a fixed 2:2:1 shuffle), 400 output tokens max. A random nonce
  per prompt defeats the prefix cache, so chat numbers are uncached.
- `agent`: coding-agent sessions, with a ~6k-token system prompt, 5 tool
  definitions, and a history that grows by a synthetic file read each turn
  (13k–45k tokens by the last turn), 600 output tokens max, one conversation
  id per session so the prefix cache behaves as it would for a real agent.

## Exact commands (25 Dec 2026 run)

```bash
export BENCH_API_KEY=...   # only if your endpoint needs a key

python3 speed_bench.py --url https://api.trishool.ai --model glm-5.4-abliterated-tee \
  --profile chat --requests 100 --gap 3 --max-tokens 400 --out chat.jsonl

python3 speed_bench.py --url https://api.trishool.ai --model glm-5.4-abliterated-tee \
  --profile agent --sessions 6 --turns 8 --gap 3 --max-tokens 600 --out agent.jsonl
```

`--url` is required. The public API needs a key; it is read from
`BENCH_API_KEY` (or `TRISHOOL_API_KEY`), and a local server that needs no
key works with neither set. The script sends no conversation header unless
you pass `--conversation-header NAME`; the 25 Dec agent run sent the
session id as `--conversation-header X-Trishool-Conversation-Id`, which the
Trishool API uses to keep a session on one cache. A plain vLLM server
ignores the header, so leave the flag off locally.

148 requests in all (100 chat + 48 agent), concurrency 1, 3 s apart.
**All 148 succeeded.** The run went through a public API from a client over
the internet, so TTFT includes real network time; pointing `--url` at a
local vLLM removes that. Total model cost of the run was under $2.

To run it against your own server, leave the API key unset and pass
`--url http://localhost:8000`; the script only needs the OpenAI-compatible
chat route with streaming usage.

## Results (25 Dec 2026, second run, 08:12 to 08:29 UTC)

| Profile | n | TTFT p50 / p90 / p95 / p99 (ms) | Output tok/s p50 / p90 / p95 / p99 |
|---|---|---|---|
| Chat, all sizes (avg 6,162 tokens in) | 100 | 749 / 2,227 / 2,353 / 2,693 | 196 / 156 / 123 / 59 |
| Chat, short (avg 126 in) | 40 | 654 / 908 / 1,261 / 1,412 | 199 / 178 / 97 / 27 |
| Chat, medium (avg 3,020 in) | 40 | 749 / 905 / 1,089 / 1,324 | 192 / 161 / 155 / 123 |
| Chat, long (avg 24,519 in) | 20 | 2,227 / 2,457 / 2,693 / 2,705 | 188 / 130 / 93 / 84 |
| Coding agent (avg 29,601 in, 72% cached) | 48 | 1,527 / 2,010 / 2,190 / 3,027 | 224 / 163 / 150 / 144 |

Throughput percentiles are taken from the slow end: p99 is the speed the
slowest 1% of requests got. A first run ~25 minutes earlier agreed within
~5% on every headline figure (chat TTFT p50 0.80 s, 201 tok/s), so the
numbers are stable run to run.

The agent profile is *faster* than chat despite 5× the input, because 72% of
its input tokens came from the prefix cache.

## Raw results

The per-request JSONL of the 25 Dec run was not kept. The summary
percentiles above are the run's complete output. The next benchmark run will
commit its `--out` files here.
