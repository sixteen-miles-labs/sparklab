import json

import pytest

from benchmarks import bench_qwen4_agent as bench


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("args,reply,valid", [
    ({"a": 17, "b": 23}, "391", True),
    ({"a": 17.0, "b": 23}, "391", False),
    ({"a": "17", "b": 23}, "391", False),
    ({"a": 17, "b": 23}, "392", False),
])
def test_agent_checks_typed_arguments_and_exact_replay(monkeypatch, args, reply, valid, direct):
    def request(base, path, body):
        if len(body["messages"]) == 1:
            call = {"id": "test", "type": "function", "function": {
                "name": "multiply", "arguments": json.dumps(args),
            }}
            choice = {"message": {"role": "assistant", "tool_calls": [call]},
                      "finish_reason": "tool_calls"}
        else:
            assert len(body["messages"]) == (3 if direct else 4)
            assert body["messages"][2] == {
                "role": "tool", "tool_call_id": "test", "content": "391",
            }
            choice = {"message": {"content": reply}, "finish_reason": "stop"}
        return {"choices": [choice]}

    monkeypatch.setattr(bench, "request", request)
    if valid:
        bench.agent_turn("unused", 17, 23, direct=direct)
    else:
        with pytest.raises(ValueError):
            bench.agent_turn("unused", 17, 23, direct=direct)
