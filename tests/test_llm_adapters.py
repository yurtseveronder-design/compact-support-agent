import io
import json
import urllib.error

import pytest

from support_agent import AnthropicLLM, LLMError, Message, OpenAICompatibleLLM, ToolCall
from support_agent import llm as llm_mod

TOOLS = [
    {
        "name": "lookup_order",
        "description": "d",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }
]
HISTORY = [
    Message("user", "where is ORD-1?"),
    Message(
        "assistant",
        "Checking.",
        tool_calls=(
            ToolCall("t1", "lookup_order", {"id": 1}),
            ToolCall("t2", "lookup_order", {"id": 2}),
        ),
    ),
    Message("tool", '{"found": true}', tool_call_id="t1", name="lookup_order"),
    Message("tool", '{"found": false}', tool_call_id="t2", name="lookup_order"),
]


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)


def fake_urlopen(monkeypatch, response, captured):
    def _open(req, timeout):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data)
        return FakeResponse(json.dumps(response).encode())

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", _open)


def test_anthropic_wire_format_and_parse(monkeypatch):
    cap = {}
    fake_urlopen(
        monkeypatch,
        {
            "content": [
                {"type": "text", "text": "Let me check."},
                {
                    "type": "tool_use",
                    "id": "t9",
                    "name": "lookup_order",
                    "input": {"order_id": "X"},
                },
            ]
        },
        cap,
    )
    out = AnthropicLLM(model="m", api_key="k").complete("SYS", HISTORY, TOOLS)
    assert out.text == "Let me check."
    assert out.tool_calls == (ToolCall("t9", "lookup_order", {"order_id": "X"}),)
    body = cap["body"]
    assert body["system"] == "SYS" and body["tools"][0]["input_schema"]["type"] == "object"
    msgs = body["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]  # results merged
    assert [b["type"] for b in msgs[1]["content"]] == ["text", "tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["t1", "t2"]
    assert cap["headers"]["x-api-key"] == "k"


def test_anthropic_requires_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="API key"):
        AnthropicLLM(model="m")


def test_openai_wire_format_and_parse(monkeypatch):
    cap = {}
    fake_urlopen(
        monkeypatch,
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "lookup_order",
                                    "arguments": '{"order_id": "X"}',
                                },
                            },
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {"name": "lookup_order", "arguments": "{not json"},
                            },
                        ],
                    }
                }
            ]
        },
        cap,
    )
    out = OpenAICompatibleLLM(model="m", base_url="http://local/v1", api_key="").complete(
        "SYS", HISTORY, TOOLS
    )
    assert out.text == "" and out.tool_calls[0].arguments == {"order_id": "X"}
    assert "__invalid_json__" in out.tool_calls[1].arguments
    msgs = cap["body"]["messages"]
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"id": 1}'
    assert msgs[3] == {"role": "tool", "tool_call_id": "t1", "content": '{"found": true}'}
    assert cap["body"]["tools"][0]["type"] == "function"
    assert "authorization" not in cap["headers"]


def test_retry_then_success_and_no_retry_on_4xx(monkeypatch):
    calls = []

    def flaky(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError("u", 529, "busy", {}, io.BytesIO(b""))
        return FakeResponse(b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", flaky)
    assert OpenAICompatibleLLM(model="m", api_key="k").complete("s", [], []).text == "ok"
    assert len(calls) == 2

    def unauthorized(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO(b"bad key"))

    calls.clear()
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", unauthorized)
    with pytest.raises(LLMError, match="401"):
        OpenAICompatibleLLM(model="m", api_key="k").complete("s", [], [])
    assert len(calls) == 1


def test_bad_shapes_raise_llm_error(monkeypatch):
    fake_urlopen(monkeypatch, {"weird": True}, {})
    with pytest.raises(LLMError):
        OpenAICompatibleLLM(model="m", api_key="k").complete("s", [], [])
    with pytest.raises(LLMError):
        AnthropicLLM(model="m", api_key="k").complete("s", [], [])
