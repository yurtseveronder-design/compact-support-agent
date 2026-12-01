"""Scenario evals: scripted conversations with checks, runnable on any backend.

A scenario file is a JSON list::

    [{"name": "order needs email",
      "turns": [
        {"user": "Where is my order ORD-1001?",
         "expect": {"tools_not_called": ["lookup_order"], "reply_contains_any": ["email"]}},
        {"user": "sam@example.com",
         "expect": {"tools_called": ["lookup_order"], "reply_contains_any": ["Royal Mail"]}}
      ]}]

Checks (all optional, case-insensitive for text):

* ``tools_called`` - every listed tool was called during this turn
* ``tools_not_called`` - none of these tools were called during this turn
* ``reply_contains_any`` - the reply contains at least one of these strings
* ``reply_not_contains`` - the reply contains none of these strings
* ``escalated`` - the reply's escalated flag equals this value

Real models word things differently each run, so check facts and tool use, not
exact phrasing, and judge a model by its pass rate rather than a single run.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .agent import Session, SupportAgent
from .types import Reply

CHECKS = {
    "tools_called",
    "tools_not_called",
    "reply_contains_any",
    "reply_not_contains",
    "escalated",
}


@dataclass
class TurnResult:
    user: str
    reply: str
    tools: list[str]
    failures: list[str]


@dataclass
class ScenarioResult:
    name: str
    turns: list[TurnResult] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(not t.failures for t in self.turns)


@dataclass
class EvalReport:
    results: list[ScenarioResult]

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.results) / len(self.results) if self.results else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "scenarios": len(self.results),
            "passed": sum(r.passed for r in self.results),
            "pass_rate": round(self.pass_rate, 4),
        }


def load_scenarios(path: str | os.PathLike) -> list[dict[str, Any]]:
    """Load and validate a scenario file; raises ValueError with a clear message."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty JSON list of scenarios")
    for i, sc in enumerate(data):
        where = f"{path}: scenario {i} ({sc.get('name', '?') if isinstance(sc, dict) else '?'})"
        if not isinstance(sc, dict) or not sc.get("name") or not sc.get("turns"):
            raise ValueError(f"{where}: needs 'name' and non-empty 'turns'")
        for turn in sc["turns"]:
            if not isinstance(turn, dict) or not isinstance(turn.get("user"), str):
                raise ValueError(f"{where}: every turn needs a 'user' string")
            unknown = set(turn.get("expect", {})) - CHECKS
            if unknown:
                raise ValueError(f"{where}: unknown checks {sorted(unknown)}")
    return data


def check_turn(reply: Reply, expect: dict[str, Any]) -> list[str]:
    """Return a list of human-readable failures (empty means the turn passed)."""
    failures = []
    called = {c.name for c in reply.tool_calls}
    text = reply.text.lower()
    for tool in expect.get("tools_called", []):
        if tool not in called:
            failures.append(f"expected tool {tool!r} to be called (called: {sorted(called)})")
    for tool in expect.get("tools_not_called", []):
        if tool in called:
            failures.append(f"tool {tool!r} should not have been called")
    any_of = expect.get("reply_contains_any")
    if any_of and not any(s.lower() in text for s in any_of):
        failures.append(f"reply contains none of {any_of}")
    for s in expect.get("reply_not_contains", []):
        if s.lower() in text:
            failures.append(f"reply should not contain {s!r}")
    if "escalated" in expect and reply.escalated != expect["escalated"]:
        failures.append(f"expected escalated={expect['escalated']}, got {reply.escalated}")
    return failures


def run_scenarios(
    agent: SupportAgent | Callable[[], SupportAgent], scenarios: list[dict[str, Any]]
) -> EvalReport:
    """Run each scenario in a fresh session.

    ``agent`` may be an agent or a zero-argument factory (for full isolation).
    A crash in one scenario is recorded as a failure and does not stop the run.
    """
    results = []
    for sc in scenarios:
        res = ScenarioResult(sc["name"])
        try:
            a = agent if isinstance(agent, SupportAgent) else agent()
            session = Session()
            for turn in sc["turns"]:
                reply = a.respond(session, turn["user"])
                res.turns.append(
                    TurnResult(
                        turn["user"],
                        reply.text,
                        [c.name for c in reply.tool_calls],
                        check_turn(reply, turn.get("expect", {})),
                    )
                )
        except Exception as e:  # noqa: BLE001 - report, keep going
            res.error = f"{type(e).__name__}: {e}"
        results.append(res)
    return EvalReport(results)


def format_report(report: EvalReport) -> str:
    lines = []
    for r in report.results:
        lines.append(f"{'PASS' if r.passed else 'FAIL'}  {r.name}")
        if r.error:
            lines.append(f"      error: {r.error}")
        for t in r.turns:
            for f in t.failures:
                lines.append(f"      user: {t.user}\n      bot:  {t.reply}\n      -> {f}")
    s = report.summary()
    lines.append(
        f"\n{s['passed']}/{s['scenarios']} scenarios passed (pass rate {s['pass_rate']:.0%})"
    )
    return "\n".join(lines)
