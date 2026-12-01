# Changelog

## 0.2.0 - 2026-12-01

- `support-agent eval`: scripted test conversations with checks on tool use, reply text and escalation; `--min-pass-rate` for CI
- 8 bundled scenarios (FAQ, order privacy, tickets, handoff, prompt injection)
- Manual GitHub workflow to run the scenarios against a real Claude model

## 0.1.0 - 2026-11-29

First release.

- Tool-calling agent loop with step limit, tool-error escalation and turn rollback
- Tool registry with JSON schemas from type hints
- Backends: offline rule-based brain, Anthropic, OpenAI-compatible (stdlib HTTP with retries)
- Demo store tools: knowledge-base search (compact-rag), order lookup, tickets, human handoff
- Thread-safe session store with idle expiry; redacted JSONL transcripts
- Terminal chat and JSON HTTP API
