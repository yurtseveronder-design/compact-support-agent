"""``support-agent chat`` (terminal) and ``support-agent serve`` (HTTP)."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from . import __version__
from .agent import Session, SupportAgent
from .llm import AnthropicLLM, LLMError, OpenAICompatibleLLM
from .offline import OfflineBrain
from .store import StoreBackend


def _build_agent(args: argparse.Namespace) -> SupportAgent:
    if args.llm == "offline":
        llm = OfflineBrain()
    else:
        model = args.model or os.environ.get("SUPPORT_AGENT_MODEL")
        if not model:
            raise SystemExit("error: --model (or $SUPPORT_AGENT_MODEL) is required for this --llm")
        if args.llm == "anthropic":
            llm = AnthropicLLM(model=model)
        else:
            base = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            llm = OpenAICompatibleLLM(model=model, base_url=base)
    backend = StoreBackend(args.kb, orders_path=args.orders, tickets_path=args.tickets)
    return SupportAgent(llm, backend.tools(), company=args.company, transcript_path=args.transcript)


def _chat(agent: SupportAgent) -> int:
    session = Session()
    print("Support chat - type 'quit' to exit.\n")
    while True:
        try:
            text = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text.strip().lower() in {"quit", "exit"}:
            return 0
        reply = agent.respond(session, text)
        tools = (
            f"  (tools: {', '.join(c.name for c in reply.tool_calls)})" if reply.tool_calls else ""
        )
        print(f"bot> {reply.text}{tools}\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="support-agent", description="Compact customer-support agent")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--kb", nargs="+", default=["examples/kb"], help="help-centre files/dirs")
    common.add_argument("--orders", default="examples/orders.json")
    common.add_argument("--tickets", default="tickets.jsonl")
    common.add_argument("--transcript", default=None, help="redacted JSONL transcript path")
    common.add_argument("--company", default="Acme Outdoor")
    common.add_argument("--llm", choices=["offline", "anthropic", "openai"], default="offline")
    common.add_argument("--model")
    common.add_argument("--base-url", help="OpenAI-compatible base URL (e.g. Ollama)")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("chat", parents=[common], help="chat in the terminal")
    s = sub.add_parser("serve", parents=[common], help="run the HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        agent = _build_agent(args)
    except (FileNotFoundError, ValueError, LLMError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.command == "chat":
        return _chat(agent)
    from .server import make_server

    server = make_server(agent, args.host, args.port)
    print(f"Listening on http://{args.host}:{args.port}  (POST /chat, GET /health)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
