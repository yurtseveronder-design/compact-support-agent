"""Minimal JSON HTTP API (stdlib only).

    POST /chat    {"message": "...", "session_id": "optional"}
               -> {"reply": "...", "session_id": "...", "escalated": false}
    GET  /health  -> {"status": "ok"}

Put it behind a reverse proxy (TLS, auth, rate limiting) for anything public.
"""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent import SessionStore, SupportAgent

MAX_BODY = 16 * 1024
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def make_server(
    agent: SupportAgent,
    host: str = "127.0.0.1",
    port: int = 8000,
    sessions: SessionStore | None = None,
) -> ThreadingHTTPServer:
    store = sessions or SessionStore()

    class Handler(BaseHTTPRequestHandler):
        server_version = "compact-support-agent"

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):  # keep request bodies/PII out of stderr
            pass

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "sessions": len(store)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/chat":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._send(400, {"error": "bad Content-Length"})
            if length <= 0 or length > MAX_BODY:
                return self._send(
                    413 if length > MAX_BODY else 400,
                    {"error": f"body must be 1..{MAX_BODY} bytes"},
                )
            try:
                data = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self._send(400, {"error": "invalid JSON"})
            if not isinstance(data, dict) or not isinstance(data.get("message"), str):
                return self._send(400, {"error": "'message' (string) is required"})
            sid = data.get("session_id")
            if sid is not None and (not isinstance(sid, str) or not _SESSION_RE.match(sid)):
                return self._send(400, {"error": "session_id must match [A-Za-z0-9_-]{1,64}"})

            session = store.get(sid)
            with session.lock:  # one turn at a time per conversation
                try:
                    reply = agent.respond(session, data["message"])
                except Exception:  # noqa: BLE001 - last-resort guard; never leak a traceback
                    return self._send(500, {"error": "internal error"})
            self._send(
                200, {"reply": reply.text, "session_id": session.id, "escalated": reply.escalated}
            )

    return ThreadingHTTPServer((host, port), Handler)
