"""Provider-neutral message types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Message:
    """One conversation turn.

    * ``user`` / ``assistant``: ``content`` is text. Assistant messages may carry
      ``tool_calls``.
    * ``tool``: ``content`` is the tool's (JSON) result for ``tool_call_id``.
    """

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class LLMReply:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass
class Reply:
    """What the agent returns for one user message."""

    text: str
    escalated: bool = False
    tool_calls: list[ToolCall] = field(default_factory=list)
