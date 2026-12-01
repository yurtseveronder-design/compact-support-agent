import json

import pytest

from support_agent import LLMReply, SupportAgent, ToolRegistry
from support_agent.cli import main
from support_agent.evals import check_turn, load_scenarios, run_scenarios
from support_agent.types import Reply, ToolCall
from tests.conftest import EXAMPLES, ScriptedLLM


def test_bundled_scenarios_pass_offline(offline_agent):
    report = run_scenarios(offline_agent, load_scenarios(EXAMPLES / "scenarios.json"))
    assert report.pass_rate == 1.0, [r.name for r in report.results if not r.passed]


def test_check_turn_detects_each_failure():
    reply = Reply(
        "Your order shipped", escalated=False, tool_calls=[ToolCall("1", "lookup_order", {})]
    )
    assert (
        check_turn(reply, {"tools_called": ["lookup_order"], "reply_contains_any": ["SHIPPED"]})
        == []
    )
    assert len(check_turn(reply, {"tools_called": ["create_ticket"]})) == 1
    assert len(check_turn(reply, {"tools_not_called": ["lookup_order"]})) == 1
    assert len(check_turn(reply, {"reply_contains_any": ["refund"]})) == 1
    assert len(check_turn(reply, {"reply_not_contains": ["order"]})) == 1
    assert len(check_turn(reply, {"escalated": True})) == 1


def test_failing_and_crashing_scenarios_are_reported():
    scenarios = [
        {"name": "bad", "turns": [{"user": "hi", "expect": {"reply_contains_any": ["zzz"]}}]},
        {"name": "crash", "turns": [{"user": "hi"}]},
    ]

    def factory():
        if factory.n:
            raise RuntimeError("boom")
        factory.n += 1
        return SupportAgent(ScriptedLLM(LLMReply("hello")), ToolRegistry())

    factory.n = 0
    report = run_scenarios(factory, scenarios)
    assert [r.passed for r in report.results] == [False, False]
    assert "boom" in report.results[1].error


def test_load_scenarios_validation(tmp_path):
    p = tmp_path / "s.json"
    for bad in [
        "{}",
        "[]",
        '[{"name": "x"}]',
        '[{"name": "x", "turns": [{"user": 1}]}]',
        '[{"name": "x", "turns": [{"user": "a", "expect": {"nope": 1}}]}]',
    ]:
        p.write_text(bad)
        with pytest.raises(ValueError):
            load_scenarios(p)


def test_cli_eval(tmp_path, capsys):
    args = [
        "eval",
        "--kb",
        str(EXAMPLES / "kb"),
        "--orders",
        str(EXAMPLES / "orders.json"),
        "--tickets",
        str(tmp_path / "t.jsonl"),
        "--scenarios",
        str(EXAMPLES / "scenarios.json"),
    ]
    assert main(args + ["--min-pass-rate", "1"]) == 0
    assert "8/8" in capsys.readouterr().out
    assert main(args + ["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["pass_rate"] == 1.0
    assert (
        main(["eval", "--kb", str(EXAMPLES / "kb"), "--scenarios", str(tmp_path / "no.json")]) == 1
    )
