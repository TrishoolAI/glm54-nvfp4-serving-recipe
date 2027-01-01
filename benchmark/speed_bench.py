"""Customer-side speed benchmark of one model, shaped like a public pricing page's speed columns.

    BENCH_API_KEY=... python3 speed_bench.py --url https://your-server --model your-model \
        --profile chat --requests 60 | --profile agent --sessions 6 --turns 8 \
        [--gap 3] [--max-tokens 400] [--out results.jsonl] [--conversation-header NAME]

--url is required. The API key is read from BENCH_API_KEY (or TRISHOOL_API_KEY); leave both
unset for a local server that needs no key. --conversation-header NAME sends the agent
session id in that header; without it no conversation header is sent.

Sends one streaming request at a time to the public chat route (never in parallel, with a pause
between requests so real customers are not crowded). Everything sent is synthetic filler built
here:
- `chat`: single prompts in three sizes (short, medium, long), in a fixed shuffled order;
- `agent`: coding-agent sessions. A long system prompt plus tool definitions, then turns whose
  history grows by a synthetic file read each turn (13k to 45k tokens by the last turn), all
  with one conversation id per session, so the prefix cache behaves as for a real agent loop.
  Earlier assistant turns are synthetic too: no answer text is kept, even in memory.

Per request it records only counts and timings: prompt size bucket, input/cached/output tokens
(from the stream's usage), TTFT (seconds to the first streamed token, reasoning or answer), time
to first answer token, total time and throughput. It never stores or prints the key, the prompts
or the answers.

Throughput = output tokens / (total time - TTFT): decode speed once tokens start flowing, the way
public speed tables measure it. TTFT and throughput are reported at p50, p90, p95 and p99.
Prints one JSON summary; --out also writes one JSON line per request.
"""

import argparse
import json
import math
import os
import random
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

IST = timezone(timedelta(hours=5, minutes=30))
PERCENTILES = (50, 90, 95, 99)
WORDS = [
    "amber",
    "basil",
    "cedar",
    "delta",
    "ember",
    "fjord",
    "granite",
    "harbor",
    "island",
    "juniper",
    "kestrel",
    "lantern",
    "meadow",
    "nickel",
    "orchard",
    "pebble",
    "quartz",
    "river",
    "saffron",
    "timber",
    "umber",
    "valley",
    "willow",
    "yarrow",
    "zephyr",
]
# Approximate filler words per size; real token counts come back in the usage block.
SIZES = {"short": 30, "medium": 1500, "long": 12000}
MIX = ("short", "short", "medium", "medium", "long")
TASK = (
    "Write a numbered list of 60 short, plain sentences about everyday objects. "
    "Do not stop early and do not add any introduction."
)


def filler(words: int, rng: random.Random) -> str:
    """Synthetic text with no meaning, so nothing real is ever sent."""
    lines = []
    for n in range(0, words, 12):
        lines.append(f"Item {n // 12}: " + " ".join(rng.choice(WORDS) for _ in range(12)) + ".")
    return "\n".join(lines)


def body(model: str, size: str, max_tokens: int, rng: random.Random) -> dict[str, Any]:
    nonce = f"{rng.getrandbits(48):012x}"  # defeats any prefix cache between requests
    context = filler(SIZES[size], rng)
    content = f"Reference {nonce}. Background notes (ignore them):\n{context}\n\n{TASK}"
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


AGENT_SYSTEM_RULES = 400  # ~6k tokens of synthetic agent instructions
AGENT_FILE_WORDS = 1800  # ~2.5k tokens of synthetic file content per turn
AGENT_TASK = (
    "Using the files above, write the complete updated Python module with the fix applied, "
    "then a short list of the tests you would add. Call a tool if you need another file."
)
AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name.replace('_', ' ')} in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    for name in ("read_file", "write_file", "search_code", "run_tests", "list_directory")
]


def synthetic_code(words: int, rng: random.Random) -> str:
    """Code-shaped filler: functions with meaningless names and bodies."""
    lines = []
    for n in range(0, words, 10):
        a, b, c = (rng.choice(WORDS) for _ in range(3))
        lines.append(f"def {a}_{b}_{n}({c}):\n    return {c}.{a}({n}) + {rng.randint(1, 999)}\n")
    return "\n".join(lines)


def agent_session(model: str, turns: int, max_tokens: int, rng: random.Random) -> list[dict]:
    """The request bodies of one coding-agent session, turn by turn."""
    nonce = f"{rng.getrandbits(48):012x}"
    rules = " ".join(
        f"Rule {n}: {' '.join(rng.choice(WORDS) for _ in range(10))}."
        for n in range(AGENT_SYSTEM_RULES)
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"Session {nonce}. You are a coding agent.\n{rules}"}
    ]
    bodies = []
    for turn in range(turns):
        call_id = f"call_{nonce}_{turn}"
        path = f"src/{rng.choice(WORDS)}_{turn}.py"
        messages += [
            {"role": "user", "content": f"Task step {turn}: fix the bug in {path}."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": path})},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": synthetic_code(AGENT_FILE_WORDS, rng),
            },
        ]
        ask = [*messages, {"role": "user", "content": AGENT_TASK}]
        bodies.append(
            {
                "model": model,
                "messages": ask,
                "tools": AGENT_TOOLS,
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        )
        # The next turn's history holds a synthetic reply, never the model's real one.
        messages.append({"role": "assistant", "content": f"Applied step {turn}."})
    return bodies


def one(
    client: httpx.Client,
    url: str,
    key: str,
    payload: dict[str, Any],
    conversation: str | None,
    conversation_header: str | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    first_token = first_answer = None
    usage: dict[str, Any] = {}
    finish = None
    try:
        with client.stream(
            "POST",
            url + "/v1/chat/completions",
            headers=({"Authorization": "Bearer " + key} if key else {})
            | ({conversation_header: conversation} if conversation and conversation_header else {}),
            json=payload,
        ) as response:
            if response.status_code != 200:
                response.read()
                return {"status": response.status_code, "code": _code(response)}
            for line in response.iter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                event = json.loads(line[5:])
                now = time.perf_counter() - started
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    thinking = delta.get("reasoning") or delta.get("reasoning_content")
                    produced = thinking or delta.get("content") or delta.get("tool_calls")
                    if first_token is None and produced:
                        first_token = now
                    if first_answer is None and (delta.get("content") or delta.get("tool_calls")):
                        first_answer = now
                    finish = choice.get("finish_reason") or finish
                if event.get("usage"):
                    usage = event["usage"]
    except httpx.HTTPError as error:
        return {"status": 0, "code": type(error).__name__}
    total = time.perf_counter() - started
    output = usage.get("completion_tokens") or 0
    decode = total - first_token if first_token is not None else None
    return {
        "status": 200,
        "input_tokens": usage.get("prompt_tokens") or 0,
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        "output_tokens": output,
        "finish_reason": finish,
        "ttft_s": _round(first_token),
        "first_answer_s": _round(first_answer),
        "total_s": _round(total),
        "throughput_tps": _round(output / decode) if decode and output > 1 else None,
    }


def percentile(values: list[float], p: int) -> float | None:
    """Nearest-rank percentile (no interpolation): with 60 samples p99 is the slowest one."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def summary(rows: list[dict[str, Any]], args: argparse.Namespace, started: datetime) -> dict:
    ok = [r for r in rows if r["status"] == 200 and r.get("ttft_s") is not None]
    ended = datetime.now(UTC)

    def table(subset: list[dict[str, Any]]) -> dict[str, Any]:
        ttft = [r["ttft_s"] for r in subset]
        # Slow = high TTFT, low throughput: p90 throughput is the 10th-percentile speed.
        tps = [r["throughput_tps"] for r in subset if r["throughput_tps"]]
        return {
            "n": len(subset),
            "ttft_s": {f"p{p}": percentile(ttft, p) for p in PERCENTILES},
            "throughput_tps": {f"p{p}": percentile([-t for t in tps], p) for p in PERCENTILES},
            "input_tokens_avg": _round(_mean([r["input_tokens"] for r in subset])),
            "cached_share": _round(
                sum(r["cached_tokens"] for r in subset)
                / max(1, sum(r["input_tokens"] for r in subset))
            ),
            "output_tokens_avg": _round(_mean([r["output_tokens"] for r in subset])),
        }

    overall = table(ok)
    groups = sorted({r["size"] for r in ok})
    by_size = {g: table([r for r in ok if r["size"] == g]) for g in groups}
    for part in [overall, *by_size.values()]:
        part["throughput_tps"] = {k: -v if v else None for k, v in part["throughput_tps"].items()}
    statuses: dict[str, int] = {}
    for r in rows:
        name = str(r["status"]) if r["status"] == 200 else f"{r['status']}:{r.get('code')}"
        statuses[name] = statuses.get(name, 0) + 1
    tokens_in = sum(r.get("input_tokens", 0) for r in ok)
    tokens_out = sum(r.get("output_tokens", 0) for r in ok)
    return {
        "model": args.model,
        "profile": args.profile,
        "url": args.url,
        "window": {
            "start_utc": started.isoformat(timespec="seconds"),
            "end_utc": ended.isoformat(timespec="seconds"),
            "start_ist": started.astimezone(IST).isoformat(timespec="seconds"),
            "end_ist": ended.astimezone(IST).isoformat(timespec="seconds"),
        },
        "requests": len(rows),
        "statuses": statuses,
        "method": {
            "concurrency": 1,
            "gap_s": args.gap,
            "max_tokens": args.max_tokens,
            "mix": list(MIX) if args.profile == "chat" else f"{args.sessions}x{args.turns} turns",
            "ttft": "first streamed token: reasoning, answer or tool call",
            "throughput": "output_tokens / (total - ttft)",
            "percentile": "nearest rank; throughput pNN = speed that NN% of requests beat",
        },
        "overall": overall,
        "by_size": by_size,
        "tokens": {"input": tokens_in, "output": tokens_out},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", required=True, help="server base URL, e.g. http://localhost:8000")
    parser.add_argument(
        "--conversation-header",
        help="optional header that carries the agent session id (none is sent by default)",
    )
    parser.add_argument("--profile", choices=("chat", "agent"), default="chat")
    parser.add_argument("--requests", type=int, default=60, help="chat profile")
    parser.add_argument("--sessions", type=int, default=6, help="agent profile")
    parser.add_argument("--turns", type=int, default=8, help="agent profile: turns per session")
    parser.add_argument("--gap", type=float, default=3.0, help="seconds between requests")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--out", type=Path, help="write one JSON line per request (counts only)")
    args = parser.parse_args()
    key = _key()
    rng = random.Random(args.seed)  # noqa: S311 - picks filler words, not a secret
    plan = build_plan(args, rng)
    started = datetime.now(UTC)
    rows: list[dict[str, Any]] = []
    out = args.out.open("a") if args.out else None
    timeout = httpx.Timeout(300.0, connect=10.0)
    with httpx.Client(timeout=timeout) as client:
        for n, (group, payload, conversation) in enumerate(plan):
            row = {"n": n, "size": group, "at_utc": datetime.now(UTC).isoformat(timespec="seconds")}
            row |= one(client, args.url, key, payload, conversation, args.conversation_header)
            rows.append(row)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
            print(json.dumps(row), flush=True)
            if n + 1 < len(plan):
                time.sleep(args.gap)
    if out:
        out.close()
    print(json.dumps(summary(rows, args, started), indent=2))


def build_plan(args: argparse.Namespace, rng: random.Random) -> list[tuple]:
    """(group, body, conversation id) per request, in send order."""
    if args.profile == "chat":
        order = [MIX[n % len(MIX)] for n in range(args.requests)]
        rng.shuffle(order)
        return [(size, body(args.model, size, args.max_tokens, rng), None) for size in order]
    plan = []
    for _session in range(args.sessions):
        conversation = f"bench-{rng.getrandbits(48):012x}"
        for turn, payload in enumerate(agent_session(args.model, args.turns, args.max_tokens, rng)):
            group = "agent-early" if turn < args.turns // 2 else "agent-late"
            plan.append((group, payload, conversation))
    return plan


def _key() -> str:
    """API key from BENCH_API_KEY, or TRISHOOL_API_KEY. Empty if neither is set (local server)."""
    return os.environ.get("BENCH_API_KEY") or os.environ.get("TRISHOOL_API_KEY", "")


def _code(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["code"])
    except (ValueError, KeyError, TypeError):
        return "unknown"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _round(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


if __name__ == "__main__":
    main()
