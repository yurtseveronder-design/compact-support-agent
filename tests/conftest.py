from pathlib import Path

import pytest

from support_agent import LLMReply, OfflineBrain, StoreBackend, SupportAgent, ToolCall

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class ScriptedLLM:
    """Returns pre-programmed replies and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, messages, tools):
        self.calls.append(list(messages))
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def tool_reply(name, call_id="c1", **args):
    return LLMReply(tool_calls=(ToolCall(call_id, name, args),))


@pytest.fixture
def backend(tmp_path):
    return StoreBackend(
        [EXAMPLES / "kb"],
        orders_path=EXAMPLES / "orders.json",
        tickets_path=tmp_path / "tickets.jsonl",
    )


@pytest.fixture
def offline_agent(backend, tmp_path):
    return SupportAgent(
        OfflineBrain(),
        backend.tools(),
        company="Acme",
        transcript_path=tmp_path / "transcript.jsonl",
    )
