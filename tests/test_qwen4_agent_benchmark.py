import json

import pytest

from benchmarks import bench_qwen4_agent as bench


@pytest.mark.parametrize("direct,repeat", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("args,reply,valid", [
    ({"a": 17, "b": 23}, "391", True),
    ({"a": 17.0, "b": 23}, "391", False),
    ({"a": "17", "b": 23}, "391", False),
    ({"a": 17, "b": 23}, "392", False),
])
def test_agent_checks_typed_arguments_and_exact_replay(monkeypatch, args, reply, valid, direct, repeat):
    def request(base, path, body):
        if len(body["messages"]) == 1:
            assert ("digits only" in body["messages"][0]["content"]) == (direct or repeat)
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
        bench.agent_turn("unused", 17, 23, direct=direct, repeat=repeat)
    else:
        with pytest.raises(ValueError):
            bench.agent_turn("unused", 17, 23, direct=direct, repeat=repeat)


def test_compare_histories_keeps_matched_inputs_and_reports_errors(monkeypatch, capsys):
    def turn(base, a, b, *, direct, repeat):
        assert (a, b) in [(11, 21), (12, 28)]
        if a == 12 and not (direct or repeat):
            raise ValueError("wrong result")

    monkeypatch.setattr(bench, "agent_turn", turn)
    monkeypatch.setattr(bench, "sample", lambda base: {"instance": "stable"})
    with pytest.raises(SystemExit, match="turns failed"):
        bench.compare_histories("unused", 2)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["index"] for row in rows[1:-1]] == [0, 0, 0, 1, 1, 1]
    assert rows[-1]["failures"] == {"direct": 0, "repeat": 0, "original": 1}


@pytest.mark.parametrize("reply", ["391", "wrong"])
def test_retry_preserves_tool_result_and_disables_further_calls(monkeypatch, reply):
    call = {"id": "one", "type": "function", "function": {
        "name": "multiply", "arguments": '{"a":17,"b":23}',
    }}
    requests = []

    def request(base, path, body):
        requests.append(body)
        if len(requests) <= 2:
            choice = {"message": {"role": "assistant", "tool_calls": [call]},
                      "finish_reason": "tool_calls"}
        else:
            assert body["tool_choice"] == "none"
            assert body["messages"][0]["role"] == "system"
            assert body["messages"][1:] == requests[1]["messages"]
            assert body["messages"][-2]["content"] == "391"
            choice = {"message": {"content": reply}, "finish_reason": "stop"}
        return {"choices": [choice]}

    monkeypatch.setattr(bench, "request", request)
    if reply == "391":
        assert bench.agent_turn("unused", 17, 23, retry_final=True)
    else:
        with pytest.raises(ValueError, match="expected 391"):
            bench.agent_turn("unused", 17, 23, retry_final=True)
    assert len(requests) == 3


def test_fixed_turns_report_recoveries(monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, "argv", ["bench", "--turns", "2", "--retry-final"])
    monkeypatch.setattr(bench, "sample", lambda base: {"instance": "stable"})
    monkeypatch.setattr(bench, "agent_turn", lambda base, a, b, **kw: a == 12 and kw["retry_final"])
    bench.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["recovered"] for row in rows[1:]] == [False, True]
