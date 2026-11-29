# Changelog

## 0.1.0 - 2026-11-29

First release.

- Tool-calling agent loop with step limit, tool-error escalation and turn rollback
- Tool registry with JSON schemas from type hints
- Backends: offline rule-based brain, Anthropic, OpenAI-compatible (stdlib HTTP with retries)
- Demo store tools: knowledge-base search (compact-rag), order lookup, tickets, human handoff
- Thread-safe session store with idle expiry; redacted JSONL transcripts
- Terminal chat and JSON HTTP API
