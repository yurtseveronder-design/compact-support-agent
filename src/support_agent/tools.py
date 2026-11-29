"""A tiny tool registry that builds JSON schemas from Python signatures."""

from __future__ import annotations

import inspect
import json
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _schema_for(func: Callable[..., Any], param_docs: dict[str, str]) -> dict[str, Any]:
    hints = typing.get_type_hints(func)
    props: dict[str, Any] = {}
    required: list[str] = []
    for name, p in inspect.signature(func).parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            raise TypeError(f"tool {func.__name__!r}: *args/**kwargs are not supported")
        typ = hints.get(name, str)
        if typ not in _JSON_TYPES:
            raise TypeError(f"tool {func.__name__!r}: unsupported type for {name!r}: {typ}")
        props[name] = {"type": _JSON_TYPES[typ]}
        if name in param_docs:
            props[name]["description"] = param_docs[name]
        if p.default is p.empty:
            required.append(name)
    return {"type": "object", "properties": props, "required": required}


class ToolRegistry:
    """Register functions as tools and execute calls safely.

    ``execute`` never raises: bad arguments, unknown tools and exceptions inside a
    tool come back as ``{"error": ...}`` so the model can recover or escalate.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def register(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        params: dict[str, str] | None = None,
    ) -> Tool:
        tool_name = name or func.__name__
        if tool_name in self._tools:
            raise ValueError(f"duplicate tool name: {tool_name}")
        desc = description or inspect.getdoc(func) or ""
        if not desc:
            raise ValueError(f"tool {tool_name!r} needs a description or docstring")
        t = Tool(tool_name, desc, _schema_for(func, params or {}), func)
        self._tools[tool_name] = t
        return t

    def tool(self, description: str | None = None, **params: str):
        """Decorator form: ``@registry.tool("Look up an order", order_id="The order id")``."""

        def deco(func):
            self.register(func, description=description, params=params)
            return func

        return deco

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        t = self._tools.get(name)
        if t is None:
            return {"error": f"unknown tool: {name}"}
        if not isinstance(arguments, dict):
            return {"error": "arguments must be a JSON object"}
        props = t.parameters["properties"]
        unknown = set(arguments) - set(props)
        missing = [r for r in t.parameters["required"] if r not in arguments]
        if unknown or missing:
            return {"error": f"bad arguments: missing={missing} unknown={sorted(unknown)}"}
        try:
            result = t.func(**arguments)
        except Exception as e:  # noqa: BLE001 - tool failures must not crash the agent
            return {"error": f"{type(e).__name__}: {e}"}
        if isinstance(result, dict):
            return result
        return {"result": result}


def to_json(result: dict[str, Any], limit: int = 8000) -> str:
    """Serialise a tool result for the model, truncating very large outputs."""
    text = json.dumps(result, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 20] + '..."[truncated]"'
