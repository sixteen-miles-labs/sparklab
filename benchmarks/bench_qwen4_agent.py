"""Exercise typed tool calls and result replay on a local Qwen4 server."""

import argparse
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


def agent_turn(base, a, b, *, direct=False):
    if direct:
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
    if final["finish_reason"] != "stop":
        raise ValueError(f"unexpected replay finish reason {final['finish_reason']!r}")
    if (final["message"].get("content") or "").strip() != answer:
        raise ValueError(f"expected {answer}, received {final['message']['content']!r}")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18764")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--direct", action="store_true",
                        help="Provide output instructions before the tool call and end with the tool result")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 14400:
        parser.error("--seconds must be positive and at most 14400")
    initial = sample(args.base)
    print(json.dumps({"elapsed": 0, "turns": 0, "direct": args.direct, **initial}), flush=True)
    start = time.monotonic()
    turns = 0
    failures = 0
    while time.monotonic() - start < args.seconds:
        before = time.monotonic()
        error = None
        try:
            agent_turn(args.base, 11 + turns % 79, 21 + (turns * 7) % 73, direct=args.direct)
        except (ValueError, KeyError, TypeError) as exc:
            failures += 1
            error = str(exc)
        seconds = time.monotonic() - before
        turns += 1
        current = sample(args.base)
        if current["instance"] != initial["instance"]:
            raise RuntimeError("server restarted")
        print(json.dumps({"elapsed": time.monotonic() - start, "turns": turns,
                          "turn_seconds": seconds, "error": error, **current}), flush=True)

    if failures:
        raise SystemExit(f"{failures}/{turns} turns failed")


if __name__ == "__main__":
    main()
