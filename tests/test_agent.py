import json

from support_agent import LLMError, LLMReply, Session, SessionStore, SupportAgent, ToolRegistry
from support_agent.agent import FALLBACK_TEXT, HANDOFF_TEXT, STUCK_TEXT
from tests.conftest import ScriptedLLM, tool_reply


def _registry():
    reg = ToolRegistry()

    @reg.tool("Add two numbers", a="first", b="second")
    def add(a: int, b: int) -> int:
        return a + b

    @reg.tool("Always fails")
    def boom() -> str:
        raise RuntimeError("database down")

    return reg


def test_plain_text_reply():
    llm = ScriptedLLM(LLMReply("Hello!"))
    s = Session()
    r = SupportAgent(llm, _registry()).respond(s, "hi")
    assert r.text == "Hello!" and not r.escalated and r.tool_calls == []
    assert [m.role for m in s.messages] == ["user", "assistant"]


def test_tool_loop_feeds_result_back():
    llm = ScriptedLLM(tool_reply("add", a=2, b=3), LLMReply("It's 5."))
    s = Session()
    r = SupportAgent(llm, _registry()).respond(s, "2+3?")
    assert r.text == "It's 5." and [c.name for c in r.tool_calls] == ["add"]
    tool_msg = llm.calls[1][-1]
    assert tool_msg.role == "tool" and json.loads(tool_msg.content) == {"result": 5}
    assert tool_msg.tool_call_id == "c1" and tool_msg.name == "add"


def test_bad_args_and_unknown_tool_reported_not_raised():
    reg = _registry()
    assert "error" in reg.execute("add", {"a": 1})
    assert "error" in reg.execute("add", {"a": 1, "b": 2, "c": 3})
    assert "error" in reg.execute("nope", {})
    assert "error" in reg.execute("add", ["not", "a", "dict"])
    assert reg.execute("boom", {}) == {"error": "RuntimeError: database down"}


def test_repeated_tool_errors_escalate():
    llm = ScriptedLLM(tool_reply("boom", "c1"), tool_reply("boom", "c2"), LLMReply("unused"))
    s = Session()
    r = SupportAgent(llm, _registry(), max_tool_errors=2).respond(s, "do it")
    assert r.escalated and r.text == STUCK_TEXT and s.escalated
    assert len(llm.replies) == 1  # stopped early


def test_step_limit_prevents_infinite_tool_loop():
    llm = ScriptedLLM(*[tool_reply("add", f"c{i}", a=1, b=1) for i in range(10)])
    r = SupportAgent(llm, _registry(), max_steps=3).respond(Session(), "loop")
    assert r.escalated and len(llm.calls) == 3


def test_llm_failure_rolls_back_turn():
    llm = ScriptedLLM(tool_reply("add", a=1, b=2), LLMError("503"))
    s = Session()
    r = SupportAgent(llm, _registry()).respond(s, "hi")
    assert r.text == FALLBACK_TEXT and s.messages == []


def test_escalated_session_short_circuits():
    llm = ScriptedLLM()
    s = Session(escalated=True)
    assert SupportAgent(llm, _registry()).respond(s, "hello?").text == HANDOFF_TEXT
    assert llm.calls == []


def test_empty_and_oversized_input():
    llm = ScriptedLLM(LLMReply("ok"))
    agent = SupportAgent(llm, _registry(), max_input_chars=10)
    s = Session()
    assert "more" in agent.respond(s, "   ").text
    agent.respond(s, "x" * 100)
    assert s.messages[0].content == "x" * 10


def test_history_trim_starts_on_user_message():
    replies = []
    for i in range(6):
        replies += [tool_reply("add", f"c{i}", a=i, b=i), LLMReply(f"r{i}")]
    llm = ScriptedLLM(*replies)
    agent = SupportAgent(llm, _registry(), max_history=5)
    s = Session()
    for i in range(6):
        agent.respond(s, f"q{i}")
    assert s.messages[0].role == "user" and len(s.messages) <= 5


def test_session_store_expiry_and_cap(monkeypatch):
    import support_agent.agent as agent_mod

    now = [1000.0]
    monkeypatch.setattr(agent_mod.time, "monotonic", lambda: now[0])
    store = SessionStore(ttl_seconds=10, max_sessions=2)
    a = store.get("a")
    assert store.get("a") is a
    store.get("b")
    store.get("c")
    assert len(store) == 2 and store.get("a") is not a  # "a" evicted by cap
    now[0] += 100
    store.get("z")
    assert len(store) == 1  # everything else expired


def test_transcript_is_redacted(tmp_path):
    path = tmp_path / "t.jsonl"
    llm = ScriptedLLM(LLMReply("Thanks, sam@example.com"))
    SupportAgent(llm, _registry(), transcript_path=path).respond(
        Session(), "I'm sam@example.com, card 4111 1111 1111 1111, call +44 7700 900123"
    )
    rec = json.loads(path.read_text())
    assert "sam@" not in rec["user"] + rec["reply"]
    assert "[EMAIL]" in rec["user"] and "[CARD]" in rec["user"] and "[PHONE]" in rec["user"]


def test_registry_schema_and_validation():
    reg = _registry()
    spec = next(s for s in reg.specs() if s["name"] == "add")
    assert spec["parameters"] == {
        "type": "object",
        "properties": {
            "a": {"type": "integer", "description": "first"},
            "b": {"type": "integer", "description": "second"},
        },
        "required": ["a", "b"],
    }
    import pytest

    with pytest.raises(ValueError, match="duplicate"):
        reg.register(lambda: 1, name="add", description="x")

    def no_doc(x: str):
        pass

    with pytest.raises(ValueError, match="description"):
        reg.register(no_doc)

    def bad_type(x: list) -> None:
        """Doc."""

    with pytest.raises(TypeError, match="unsupported"):
        reg.register(bad_type)
