import http.client
import json
import threading

import pytest

from support_agent.cli import main
from support_agent.server import make_server
from tests.conftest import EXAMPLES


@pytest.fixture
def server(offline_agent):
    srv = make_server(offline_agent, "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def request(port, method, path, body=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    conn.request(method, path, body=data, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    out = resp.status, json.loads(resp.read())
    conn.close()
    return out


def test_health_and_404(server):
    assert request(server, "GET", "/health")[0] == 200
    assert request(server, "GET", "/nope")[0] == 404
    assert request(server, "POST", "/nope", {"message": "x"})[0] == 404


def test_chat_keeps_session(server):
    status, r1 = request(server, "POST", "/chat", {"message": "Where is my order ORD-1001?"})
    assert status == 200 and r1["session_id"]
    _, r2 = request(
        server, "POST", "/chat", {"message": "sam@example.com", "session_id": r1["session_id"]}
    )
    assert "Royal Mail" in r2["reply"] and r2["session_id"] == r1["session_id"]


@pytest.mark.parametrize(
    "raw,status",
    [
        (b"{not json", 400),
        (b'{"msg": "x"}', 400),
        (b'["list"]', 400),
        (b'{"message": "hi", "session_id": "../../etc"}', 400),
        (b"x" * 20000, 413),
    ],
)
def test_chat_rejects_bad_input(server, raw, status):
    assert request(server, "POST", "/chat", raw=raw)[0] == status


def test_cli_chat(monkeypatch, capsys, tmp_path):
    lines = iter(["What are the delivery costs?", "quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    rc = main(
        [
            "chat",
            "--kb",
            str(EXAMPLES / "kb"),
            "--orders",
            str(EXAMPLES / "orders.json"),
            "--tickets",
            str(tmp_path / "t.jsonl"),
        ]
    )
    assert rc == 0 and "£3.95" in capsys.readouterr().out


def test_cli_errors(monkeypatch, capsys, tmp_path):
    assert main(["chat", "--kb", str(tmp_path / "missing")]) == 1
    assert "error" in capsys.readouterr().err
    monkeypatch.delenv("SUPPORT_AGENT_MODEL", raising=False)
    with pytest.raises(SystemExit, match="--model"):
        main(["chat", "--kb", str(EXAMPLES / "kb"), "--llm", "openai"])
