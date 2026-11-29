"""A rule-based "LLM" so the agent works with no API key.

It speaks the same ``complete()`` protocol as the real backends and drives the
same tools through the same agent loop, so demos and tests exercise the real code
path. It is intentionally simple: keyword intents, regex slot-filling, and
extractive answers from the knowledge base.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from compact_rag import ExtractiveGenerator

from .types import LLMReply, Message, ToolCall

ORDER_RE = re.compile(r"\bORD-?\d{3,}\b", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
HUMAN_RE = re.compile(
    r"\b(human|real person|agent|manager|speak to someone|representative)\b", re.I
)
ORDER_INTENT_RE = re.compile(
    r"\b(order|track|tracking|parcel|package|delivery status|"
    r"where is my)\b",
    re.I,
)
TICKET_RE = re.compile(
    r"\b(damaged|broken|faulty|wrong item|missing item|complain\w*|"
    r"ticket|not working|defective)\b",
    re.I,
)
GREETING_RE = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b[\s!.]*$", re.I)
THANKS_RE = re.compile(r"^\s*(thanks|thank you|cheers|ta)\b", re.I)

ASK_ORDER = "Please share your order id (e.g. ORD-1001) and the email address used to order."
ASK_ORDER_EMAIL = "Thanks. What email address was used to place that order?"
ASK_EMAIL_TICKET = "I'm sorry about that. What email address should our team contact you on?"


def _latest(pattern: re.Pattern[str], text: str) -> str | None:
    """The most recent match (customers correct themselves; newest wins)."""
    found = pattern.findall(text)
    return found[-1] if found else None


class OfflineBrain:
    def __init__(self) -> None:
        self._extract = ExtractiveGenerator(max_sentences=2)
        self._n = 0

    def _call(self, name: str, **args: Any) -> LLMReply:
        self._n += 1
        return LLMReply(tool_calls=(ToolCall(f"call_{self._n}", name, args),))

    # -- after a tool ran: turn its result into a reply --------------------
    def _answer_from_tool(self, msg: Message, question: str) -> LLMReply:
        try:
            result = json.loads(msg.content)
        except json.JSONDecodeError:
            result = {"error": "unreadable tool result"}
        if "error" in result:
            return LLMReply(
                "Sorry, something went wrong on our side while checking that. "
                "Could you try again, or ask me to connect you with a person?"
            )
        name = msg.name
        if name == "search_knowledge_base":
            if not result.get("found"):
                return LLMReply(
                    "I couldn't find that in our help centre. If you share your "
                    "email, I can open a ticket for the team."
                )
            # Prefer the top-ranked passage; fall back to all of them.
            texts = [p["text"] for p in result["passages"]]
            text = self._extract(question, texts[:1])
            if text.startswith("I don't know"):
                text = self._extract(question, texts)
            if text.startswith("I don't know"):
                return LLMReply(
                    "I couldn't find a clear answer to that in our help centre. "
                    "Would you like me to open a ticket?"
                )
            return LLMReply(re.sub(r"\s*\[\d+\]", "", text))
        if name == "lookup_order":
            if not result.get("found"):
                return LLMReply(
                    result.get("message", "I couldn't find that order.")
                    + " Please double-check the order id and email."
                )
            o = result["order"]
            parts = [f"Order {o['order_id']} is {o.get('status', 'being processed')}."]
            if o.get("carrier") and o.get("tracking"):
                parts.append(f"It's with {o['carrier']}, tracking number {o['tracking']}.")
            if o.get("eta"):
                parts.append(f"Estimated delivery: {o['eta']}.")
            return LLMReply(" ".join(parts))
        if name == "create_ticket":
            return LLMReply(
                f"I've opened ticket {result['ticket_id']}. Our team will email you, "
                "usually within one working day."
            )
        if name == "escalate_to_human":
            return LLMReply(
                "I'm passing you to a human colleague now. They'll pick this "
                "conversation up shortly."
            )
        return LLMReply("Done.")

    # -- a new user message: pick an intent ---------------------------------
    def complete(
        self, system: str, messages: Sequence[Message], tools: list[dict[str, Any]]
    ) -> LLMReply:
        users = [m.content for m in messages if m.role == "user"]
        last = messages[-1]
        if last.role == "tool":
            return self._answer_from_tool(last, users[-1] if users else "")

        text = users[-1]
        prev_assistant = next(
            (m.content for m in reversed(messages[:-1]) if m.role == "assistant" and m.content), ""
        )
        recent = " ".join(users[-4:])

        if HUMAN_RE.search(text):
            return self._call("escalate_to_human", reason="Customer asked for a person.")

        ticket = TICKET_RE.search(text) or (
            prev_assistant == ASK_EMAIL_TICKET and EMAIL_RE.search(text)
        )
        if ticket:
            # Only use an email given since the problem was reported, never an older one.
            start = max(
                (i for i, u in enumerate(users) if TICKET_RE.search(u)), default=len(users) - 1
            )
            email = _latest(EMAIL_RE, " ".join(users[start:]))
            if not email:
                return LLMReply(ASK_EMAIL_TICKET)
            return self._call("create_ticket", summary=users[start], email=email)

        wants_order = (
            ORDER_INTENT_RE.search(text)
            or ORDER_RE.search(text)
            or (prev_assistant in (ASK_ORDER, ASK_ORDER_EMAIL) and EMAIL_RE.search(text))
        )
        if wants_order:
            order, email = _latest(ORDER_RE, recent), _latest(EMAIL_RE, recent)
            if order and email:
                return self._call("lookup_order", order_id=order, email=email)
            # "What's your order cancellation policy?" is a FAQ, not an order lookup.
            if not re.search(r"\b(polic\w*|how (do|can|long)|can i)\b", text, re.I):
                return LLMReply(ASK_ORDER_EMAIL if order else ASK_ORDER)

        if GREETING_RE.match(text):
            return LLMReply(
                "Hello! I can help with orders, shipping, returns and payments. "
                "What can I do for you?"
            )
        if THANKS_RE.match(text):
            return LLMReply("You're welcome! Anything else I can help with?")
        return self._call("search_knowledge_base", query=text)
