# compact-support-agent

[![CI](https://github.com/yurtseveronder-design/compact-support-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/yurtseveronder-design/compact-support-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A small, robust customer-support agent in pure Python. It answers FAQs from your help
centre, looks up orders, opens tickets and hands off to a human. It runs **offline with no
API key**, or with **Anthropic** or any **OpenAI-compatible** model (OpenAI, Ollama,
LM Studio, vLLM) using native tool calling.

Its only dependency is [compact-rag](https://github.com/yurtseveronder-design/compact-rag),
which itself has zero dependencies.

```text
you> Where is my order ORD-1001?
bot> Thanks. What email address was used to place that order?
you> sam@example.com
bot> Order ORD-1001 is shipped. It's with Royal Mail, tracking number RM123456789GB.
     Estimated delivery: 2 December.            (tools: lookup_order)
you> How long do refunds take?
bot> ... Refunds are issued to the original payment method within 5 working days ...
you> My jacket arrived damaged
bot> I'm sorry about that. What email address should our team contact you on?
you> I want to speak to a human
bot> I'm passing you to a human colleague now. (tools: escalate_to_human)
```

## Features

| | |
|---|---|
| **Agent loop** | Model → tool calls → results → model, with a hard step limit per message |
| **Tools** | `search_knowledge_base` (RAG over your docs), `lookup_order`, `create_ticket`, `escalate_to_human`. Add your own with one decorator; the JSON schema comes from type hints |
| **Backends** | `OfflineBrain` (rule-based, no key), `AnthropicLLM`, `OpenAICompatibleLLM`, all through the same agent loop |
| **Safety** | Order lookup needs order id **and** email, with the same response for "no order" and "wrong email". Answers come only from the help centre, and the prompt resists role-change attempts |
| **Robustness** | Tool errors go back to the model (never crash it), escalation after repeated failures, rollback of a failed turn, history trimmed without orphaning tool results, HTTP retries on 429/5xx only |
| **Privacy** | Optional JSONL transcripts with emails, card numbers and phone numbers redacted. The server does not log request bodies |
| **Interfaces** | Terminal chat; JSON HTTP API (`POST /chat`, `GET /health`) with body-size limits, input validation, per-session locking and idle-session expiry |
| **Tooling** | 38 pytest tests, ruff, GitHub Actions on Python 3.10–3.13 |

## Quick start

```bash
git clone https://github.com/yurtseveronder-design/compact-support-agent.git
cd compact-support-agent
pip install -e ".[dev]"

support-agent chat                                   # offline, sample "Acme Outdoor" shop
support-agent chat --llm anthropic --model <model>   # needs ANTHROPIC_API_KEY
support-agent chat --llm openai --model llama3.1 --base-url http://localhost:11434/v1   # Ollama
support-agent serve --port 8000                      # HTTP API
```

```bash
curl -s localhost:8000/chat -d '{"message": "Do you ship to Canada?"}'
# {"reply": "We ship to the EU, the US and Canada.", "session_id": "…", "escalated": false}
curl -s localhost:8000/chat -d '{"message": "ORD-1002 alex@example.com", "session_id": "…"}'
```

## Testing the bot (scenario evals)

```bash
support-agent eval                                   # offline brain, 8 bundled scenarios
support-agent eval --llm anthropic --model <model> --min-pass-rate 0.85
```

Scenarios in `examples/scenarios.json` are scripted conversations with checks (tool called or
not, reply contains text, escalated). Real models word answers differently each run, so
check facts and tool use rather than exact phrasing and judge by pass rate. The offline brain
scores 100% because the scenarios were written alongside it; the useful number is a real
model's. The **Live model eval** GitHub Action (manual trigger) runs this with an
`ANTHROPIC_API_KEY` repository secret. I haven't run it against a live model yet.

## Use your own shop

1. Replace `examples/kb/*.md` with your help-centre articles. Point `--kb` at them.
2. Replace `StoreBackend.lookup_order` / `create_ticket` with calls to your order system and helpdesk.
   Keep the signatures, because they are what the model sees.
3. Pick a backend and set `--company`.

### In Python

```python
from support_agent import AnthropicLLM, Session, StoreBackend, SupportAgent

backend = StoreBackend(["./help-centre"], orders_path="orders.json")
tools = backend.tools()


@tools.tool("Check if a product is in stock", sku="Product SKU")
def check_stock(sku: str) -> dict:
    return {"sku": sku, "in_stock": True}


agent = SupportAgent(
    AnthropicLLM(model="<model>"), tools, company="My Shop", transcript_path="transcripts.jsonl"
)
session = Session()
print(agent.respond(session, "Is SKU-42 in stock?").text)
```

## How it works

```
user msg ─► SupportAgent.respond
              │  (escalated already? → handoff reply)
              ▼
          LLM.complete(system, history, tool specs) ──► text ─► reply
              │ tool calls
              ▼
          ToolRegistry.execute (validates args; errors become {"error": ...})
              │ results appended to history
              └──► back to the LLM (at most max_steps; too many errors → escalate)
```

## Limitations

- `OfflineBrain` is keyword and regex based. It is good for demos, tests and simple
  FAQ bots, but it does not understand paraphrases the way an LLM does.
- Sessions live in memory. Use Redis or a database (a small `SessionStore` replacement) for multiple processes.
- The HTTP server is the standard library's `ThreadingHTTPServer`. Put it behind a reverse proxy with TLS,
  authentication and rate limiting before exposing it publicly.
- Email + order id is a basic identity check. Use your platform's proper authentication in production.
- Prompt instructions reduce prompt-injection risk but cannot eliminate it, so keep tools least-privilege.

## Development

```bash
pip install -e ".[dev]"
pytest --cov=support_agent
ruff check . && ruff format --check .
```

## License

MIT, see [LICENSE](LICENSE).
