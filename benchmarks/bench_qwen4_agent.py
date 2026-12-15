"""Exercise typed tool calls and result replay on a local Qwen4 server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
import urllib.request

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
TOOL = {
    "type": "function",
    "function": {
        "name": "multiply",
        "description": "Multiply two integers.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        },
    },
}


def request(base, endpoint, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        base + endpoint, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def agent_turn(base, a, b, *, direct=False, repeat=False, retry_final=False):
    if direct or repeat:
        task = (
            f"Call the multiply tool exactly once for {a} times {b}. After the tool "
            "returns, reply with its result in digits only, without explanation or separators."
        )
    else:
        task = (
            f"Use the multiply tool exactly once to multiply {a} by {b}. "
            "Do not calculate it yourself and do not answer with prose."
        )
    messages = [{"role": "user", "content": task}]
    body = {
        "model": MODEL, "temperature": 0, "max_tokens": 256,
        "tools": [TOOL], "tool_choice": "auto", "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    first = request(base, "/v1/chat/completions", body)["choices"][0]
    calls = first["message"].get("tool_calls") or []
    if len(calls) != 1 or first["finish_reason"] != "tool_calls":
        raise ValueError("expected exactly one tool call")
    call = calls[0]
    fn = call["function"]
    args = json.loads(fn["arguments"])
    if (fn["name"] != "multiply" or args != {"a": a, "b": b}
            or any(type(v) is not int for v in args.values())):
        raise ValueError("incorrect tool name or typed arguments")
    answer = str(a * b)
    messages.extend([
        first["message"],
        {"role": "tool", "tool_call_id": call["id"], "content": answer},
    ])
    if not direct:
        messages.append({
            "role": "user",
            "content": "Copy the tool result exactly. Reply with digits only, no separators or other text.",
        })
    final = request(base, "/v1/chat/completions", body)["choices"][0]
    retried = False
    if retry_final and (
        final["finish_reason"] != "stop"
        or (final["message"].get("content") or "").strip() != answer
        or final["message"].get("tool_calls")
    ):
        # Retry only the response. Never dispatch a second call or insert the
        # incorrect text into history. Keep the original request and result.
        retried = True
        instruction = {
            "role": "system",
            "content": "The tool has already run. Copy its result as plain text exactly, with no formatting.",
        }
        retry = {**body, "messages": [instruction, *messages], "tool_choice": "none"}
        final = request(base, "/v1/chat/completions", retry)["choices"][0]
    if final["finish_reason"] != "stop" or final["message"].get("tool_calls"):
        raise ValueError(f"unexpected replay finish reason {final['finish_reason']!r}")
    if (final["message"].get("content") or "").strip() != answer:
        raise ValueError(f"expected {answer}, received {final['message']['content']!r}")

    return retried


def sample(base):
    stats = request(base, "/v1/stats")
    if stats["model"]["id"] != MODEL:
        raise ValueError("unexpected model")
    mem = {s.split()[0]: int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()}
    swap_out = next(int(s.split()[1]) for s in Path("/proc/vmstat").read_text().splitlines()
                    if s.startswith("pswpout "))
    return {
        "instance": stats["instance_id"], "vram_bytes": stats["vram_bytes"],
        "available_kib": mem["MemAvailable:"], "swap_free_kib": mem["SwapFree:"],
        "swap_out_pages": swap_out, "requests": stats["requests"]["completed"],
    }


def compare_histories(base, count):
    """Run matched operand pairs with four clients and all three message orders."""
    modes = ("direct", "repeat", "original")
    failures = dict.fromkeys(modes, 0)
    initial = sample(base)

    def run(case):
        index, mode = case
        try:
            agent_turn(base, 11 + index % 79, 21 + (index * 7) % 73,
                       direct=mode == "direct", repeat=mode == "repeat")
        except (ValueError, KeyError, TypeError) as exc:
            return index, mode, str(exc)
        return index, mode, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, count, 12):
            current = sample(base)
            if current["instance"] != initial["instance"]:
                raise RuntimeError("server restarted")
            print(json.dumps(current), flush=True)
            cases = ((i, mode) for i in range(start, min(count, start + 12)) for mode in modes)
            for index, mode, error in pool.map(run, cases):
                failures[mode] += error is not None
                print(json.dumps({"index": index, "mode": mode, "error": error}), flush=True)
    if sample(base)["instance"] != initial["instance"]:
        raise RuntimeError("server restarted")
    print(json.dumps({"turns_per_mode": count, "failures": failures}), flush=True)
    if any(failures.values()):
        raise SystemExit("one or more agent turns failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18764")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--seconds", type=float)
    duration.add_argument("--turns", type=int, help="Run a fixed number of turns")
    history = parser.add_mutually_exclusive_group()
    history.add_argument("--compare", type=int, metavar="PAIRS",
                         help="Compare all histories for PAIRS operand pairs using four clients")
    history.add_argument("--repeat", action="store_true",
                         help="Give output instructions both before the call and after the result")
    history.add_argument("--direct", action="store_true",
                        help="Provide output instructions before the tool call and end with the tool result")
    parser.add_argument("--retry-final", action="store_true",
                        help="Retry a failed exact-copy response once with tools disabled")
    args = parser.parse_args()
    if args.compare is not None:
        if args.seconds is not None or args.turns is not None or args.retry_final or not 1 <= args.compare <= 5767:
            parser.error("--compare requires 1 to 5767 unique pairs and excludes --seconds, --turns and --retry-final")
        return compare_histories(args.base, args.compare)
    if args.turns is not None and not 1 <= args.turns <= 5767:
        parser.error("--turns requires 1 to 5767 unique pairs")
    if args.seconds is None:
        args.seconds = 60
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 14400:
        parser.error("--seconds must be positive and at most 14400")
    initial = sample(args.base)
    print(json.dumps({"elapsed": 0, "turns": 0, "direct": args.direct,
                      "repeat": args.repeat, "retry_final": args.retry_final, **initial}), flush=True)
    start = time.monotonic()
    turns = 0
    failures = 0
    while (turns < args.turns if args.turns is not None else time.monotonic() - start < args.seconds):
        before = time.monotonic()
        error = None
        recovered = False
        try:
            recovered = agent_turn(
                args.base, 11 + turns % 79, 21 + (turns * 7) % 73,
                direct=args.direct, repeat=args.repeat, retry_final=args.retry_final,
            )
        except (ValueError, KeyError, TypeError) as exc:
            failures += 1
            error = str(exc)
        seconds = time.monotonic() - before
        turns += 1
        current = sample(args.base)
        if current["instance"] != initial["instance"]:
            raise RuntimeError("server restarted")
        print(json.dumps({"elapsed": time.monotonic() - start, "turns": turns,
                          "turn_seconds": seconds, "recovered": recovered, "error": error, **current}), flush=True)

    if failures:
        raise SystemExit(f"{failures}/{turns} turns failed")


if __name__ == "__main__":
    main()
