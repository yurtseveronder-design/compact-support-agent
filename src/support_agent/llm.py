"""LLM backends with native tool calling (stdlib HTTP only).

Every backend implements ``complete(system, messages, tools) -> LLMReply`` using
the provider-neutral types, so the agent loop never sees provider formats.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any, Protocol

from .types import LLMReply, Message, ToolCall


class LLMError(RuntimeError):
    """Raised when a backend fails after retries or returns something unusable."""


class LLM(Protocol):
    def complete(
        self, system: str, messages: Sequence[Message], tools: list[dict[str, Any]]
    ) -> LLMReply: ...


def post_json(
    url: str, payload: dict, headers: dict[str, str], *, timeout: float = 60.0, max_retries: int = 3
) -> dict:
    """POST JSON; retry 429/5xx/network errors with exponential backoff."""
    body = json.dumps(payload).encode()
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url, data=body, method="POST", headers={"Content-Type": "application/json", **headers}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            last = LLMError(f"HTTP {e.code} from {url}: {detail}")
            if e.code != 429 and e.code < 500:
                raise last from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = LLMError(f"request to {url} failed: {e}")
        if attempt < max_retries:
            time.sleep(min(2**attempt, 20) + random.uniform(0, 0.5))
    raise last or LLMError("request failed")


class AnthropicLLM:
    """Anthropic Messages API with tool use. Key defaults to ``$ANTHROPIC_API_KEY``."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise LLMError("no Anthropic API key: set ANTHROPIC_API_KEY or pass api_key")
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    @staticmethod
    def to_wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "user":
                out.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                blocks += [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                    for c in m.tool_calls
                ]
                out.append({"role": "assistant", "content": blocks or m.content})
            else:  # tool results go in a user turn; consecutive results are merged
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    def complete(self, system, messages, tools):
        data = post_json(
            f"{self.base_url}/messages",
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": system,
                "messages": self.to_wire(messages),
                "tools": [
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "input_schema": t["parameters"],
                    }
                    for t in tools
                ],
            },
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        try:
            blocks = data["content"]
            text = "".join(b["text"] for b in blocks if b.get("type") == "text")
            calls = tuple(
                ToolCall(b["id"], b["name"], b.get("input") or {})
                for b in blocks
                if b.get("type") == "tool_use"
            )
        except (KeyError, TypeError, AttributeError) as e:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}") from e
        return LLMReply(text=text.strip(), tool_calls=calls)


class OpenAICompatibleLLM:
    """Chat-completions tool calling (OpenAI, Ollama, LM Studio, vLLM, ...)."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    @staticmethod
    def to_wire(system: str, messages: Sequence[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            elif m.role == "assistant" and m.tool_calls:
                out.append(
                    {
                        "role": "assistant",
                        "content": m.content or None,
                        "tool_calls": [
                            {
                                "id": c.id,
                                "type": "function",
                                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                            }
                            for c in m.tool_calls
                        ],
                    }
                )
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def complete(self, system, messages, tools):
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": self.to_wire(system, messages),
                "tools": [{"type": "function", "function": t} for t in tools],
            },
            headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        try:
            msg = data["choices"][0]["message"]
            calls = []
            for c in msg.get("tool_calls") or []:
                raw = c["function"].get("arguments") or "{}"
                try:
                    args = json.loads(raw) if isinstance(raw, str) else raw
                except json.JSONDecodeError:
                    args = {"__invalid_json__": raw}  # surfaced to the model as a tool error
                calls.append(ToolCall(c["id"], c["function"]["name"], args))
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}") from e
        return LLMReply(text=(msg.get("content") or "").strip(), tool_calls=tuple(calls))
