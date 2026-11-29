"""Demo store backend and the support tools built on it.

Swap :class:`StoreBackend` for your real order system / helpdesk API; the tool
signatures are what the model sees.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from compact_rag import RAG, Index, load_paths

from .tools import ToolRegistry


class StoreBackend:
    """Orders from a JSON file, FAQ via compact-rag, tickets appended to JSONL."""

    def __init__(
        self,
        kb_paths: list[str | Path],
        orders_path: str | Path | None = None,
        tickets_path: str | Path = "tickets.jsonl",
    ) -> None:
        self.index = Index(chunk_size=600, overlap=100)
        self.index.add_documents(load_paths(kb_paths))
        self.rag = RAG(self.index, k=3)
        self.orders: dict[str, dict[str, Any]] = {}
        if orders_path:
            for o in json.loads(Path(orders_path).read_text(encoding="utf-8")):
                self.orders[o["order_id"].upper()] = o
        self.tickets_path = Path(tickets_path)
        self._lock = threading.Lock()

    # -- tool implementations ---------------------------------------------
    def search_knowledge_base(self, query: str) -> dict[str, Any]:
        answer = self.rag.ask(query)
        if not answer.grounded:
            return {"found": False, "passages": []}
        return {
            "found": True,
            "passages": [
                {"source": Path(s.chunk.source).name, "text": s.chunk.text} for s in answer.sources
            ],
        }

    def lookup_order(self, order_id: str, email: str) -> dict[str, Any]:
        order = self.orders.get(order_id.strip().lstrip("#").upper())
        # Same message for "no such order" and "wrong email": don't leak which orders exist.
        if order is None or order.get("email", "").lower() != email.strip().lower():
            return {"found": False, "message": "No order matches that order id and email."}
        public = {k: v for k, v in order.items() if k != "email"}
        return {"found": True, "order": public}

    def create_ticket(self, summary: str, email: str, priority: str = "normal") -> dict[str, Any]:
        if priority not in {"low", "normal", "high"}:
            priority = "normal"
        ticket = {
            "ticket_id": f"T-{uuid.uuid4().hex[:8].upper()}",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "email": email,
            "priority": priority,
            "summary": summary[:2000],
        }
        with self._lock:
            self.tickets_path.parent.mkdir(parents=True, exist_ok=True)
            with self.tickets_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ticket, ensure_ascii=False) + "\n")
        return {"created": True, "ticket_id": ticket["ticket_id"]}

    def escalate_to_human(self, reason: str) -> dict[str, Any]:
        return {"escalated": True, "reason": reason[:500]}

    # -- registry -----------------------------------------------------------
    def tools(self) -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(
            self.search_knowledge_base,
            description="Search the help centre (shipping, returns, payments, account). "
            "Use before answering any policy question.",
            params={"query": "What the customer wants to know, in plain words"},
        )
        reg.register(
            self.lookup_order,
            description="Look up an order's status. Requires BOTH the order id and the email "
            "used to place it; ask the customer for any that are missing.",
            params={"order_id": "Order id, e.g. ORD-1001", "email": "Customer email"},
        )
        reg.register(
            self.create_ticket,
            description="Open a support ticket for issues you cannot resolve (damaged item, "
            "refund dispute, bug). Ask for the customer's email first.",
            params={
                "summary": "Short description of the problem",
                "email": "Customer email for follow-up",
                "priority": "low, normal or high",
            },
        )
        reg.register(
            self.escalate_to_human,
            description="Hand the conversation to a human agent. Use when the customer asks "
            "for a person, is very upset, or the request is outside policy.",
            params={"reason": "Why a human is needed"},
        )
        return reg
