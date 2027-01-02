# Best practices for serving this model

What we learned serving this model, written as "do this, or this happens".
Only engine and model-serving practices are listed here. Each one is
something we hit ourselves.

## Apply the NVFP4 loader patch, or the checkpoint will not load

Without [patches/patch_glm_loop_nvfp4.py](patches/patch_glm_loop_nvfp4.py),
loading fails with
`KeyError: '...layers.82.mlp.experts.routed_experts.w2_input_scale'`:
vLLM looks quantised layers up by virtual (looped) slot, while the ModelOpt
checkpoint names physical layers. Details in
[patches/README.md](patches/README.md).

## Give DFlash2 its own attention settings

Always set `"attention_backend":"FLASH_ATTN"` and `"kv_cache_dtype":"auto"`
inside `--speculative-config` (as the command in [serve/](serve/) does).
Without them the GQA draft model inherits the main model's sparse-MLA
attention backend and the MLA-only `nvfp4_ds_mla` KV dtype, and start-up
dies after ~5 minutes with
`not enough values to unpack (expected 2, got 1)` in every tensor-parallel
worker. MTP does not need this, which is why identical flags work there.

## Raise the ready timeouts before the first start

The first GLM-5.4 start takes 25–37 minutes (weights, kernel autotune, CUDA
graphs). Default front-end timeouts give up at ~600 s and kill a healthy
engine mid-start. Set `VLLM_ENGINE_READY_TIMEOUT_S=3600` and a matching
`VLLM_RPC_TIMEOUT` before you conclude anything is broken.

## Normalise assistant history that quotes `</think>`

If you skip this, long tool-using conversations (roughly 40k+ prompt
tokens, dozens of messages) can return completely empty answers with
`finish_reason: "stop"`, all the model's output filed as reasoning, no
answer content. One conversation produced 27 blanks in a row.

**Why (proven with 42 replays):** the GLM-5 chat template treats a literal
`</think>` inside an *earlier assistant message* as a thinking boundary. If
a past answer quotes the tag (agents that work on code which handles it
will do this), the template silently cuts everything before the last
`</think>` out of that message. The mangled history then makes the model
write its new answer without ever closing its own think block, so the
parser files the whole answer as reasoning and the content is empty. The
same quirk is in the model's Jinja template and in the Rust front end's
built-in GLM-5 renderer.

**The practice:** normalise the history in your serving layer before it
reaches the engine: set `reasoning_content` explicitly (even `""`) on
earlier assistant messages that contain `</think>`, which makes the
template keep their content verbatim. With this our replay of the worst
conversation went from 7 blanks in 10 tries to 0 in 11. Escaping the tags
in assistant history also works. Replacing the chat template looks simpler
but is wrong on the Rust front end, where `--chat-template` swaps out the
whole built-in renderer.

Note: vLLM's Python front end drops the `reasoning_content` field from
incoming assistant messages, and the Rust front end ignores an empty string
`""`, so send a non-empty marker, or apply the fix at whatever layer
renders the prompt. Test with your own front end before trusting it.

## Apply the parser patch so answers quoting `</think>` keep their text

Separate from the blank-answer case: the Python front end's `glm47` output
parser swallows a later `</think>` that the model writes inside its answer,
so answers quoting the tag lose text. Apply
[patches/patch_glm47_later_think_end.py](patches/patch_glm47_later_think_end.py).

## Guard tool calls against two parser edge cases

Two cases on streamed agent traffic will lose tool calls if you do nothing:

- A literal `</tool_call>` inside a tool argument (for example a file's
  content) ends the call early. The parser gives up and the rest arrives as
  plain text with `finish_reason: "stop"`.
- A tool call the model opens before closing its reasoning stays inside the
  reasoning, so the client sees an empty answer and no call.

We handle this outside vLLM: our serving layer reads the raw GLM tool-call
markup back out of the text and rebuilds the structured call, and never
sends a guessed or truncated call. If you serve agents, test these two
cases against whatever sits between vLLM and your clients. A related trap
for clients that list no tools: if the model writes a native tool call
anyway, the parser strips it and the answer can come out empty.

## Always set `reasoning_effort`, the default is Max

The GLM-5.4 template ignores `enable_thinking`. The model always reasons,
and it reads its effort from `reasoning_effort`, where anything other than
an explicit known value, including sending nothing, means **Max**. So
every request with no effort set runs at maximum reasoning.

Why it matters, measured on the same model and prompts: median answer
latency was 3–4 s at low, 6–7 s at medium and 24–36 s at Max. On the effort
sweep over WMDP-Cyber and GPQA-Diamond, Max cost about 1.9 times as much as
medium ($7.71 against $4.01 for the two sets), and on one run at Max, 82 answers spent their entire
32,768-token budget reasoning and never produced an answer. Medium also
scored slightly better than Max on our accuracy sets. "High" behaved the
same as Max.

The practice: decide effort in your serving layer. Map your API's effort
values onto the model's (`low` → low, `medium`/default → a mid value, and
pass Max only when a client really asks for it), and never forward an
absent effort as-is. A true "reasoning off" is not possible with this
template.

## Test the prefix cache with long prompts

The prefix cache counts whole blocks only. Testing cache behaviour with
short repeated prompts shows 0 cached tokens and looks like a bug when it
is not. Test with a repeated prefix of 2,000+ tokens.

## Do the KV arithmetic before sending load

One node at 327,680 context holds 3.39M tokens of KV. When we pushed 28
concurrent sessions of ~116k tokens each (~3.2M tokens) onto one node, the
cache hit rate collapsed from 90% to 8% and per-stream speed fell from ~60
to 17 tok/s. Nothing in vLLM refuses work that cannot fit; it just gets
slow. Do the token arithmetic against 3.39M before sending load, and queue
above it.
