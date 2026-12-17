"""src/rl/judges.py against a local mock OpenAI-compatible HTTP server: retries, timeouts, cache, malformed
JSON, per-model concurrency, de-duplication, and that the API key never reaches the cache."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("httpx")

from src.rl import judges as J
from src.rl.judge_prompt import build_messages

KEY = "sk-test-SECRET-123"
ITEM = J.JudgeItem("mk-sq", "legal", "Член 5.", "Neni 6.")


class Server:
    """Replies come from ``script`` (a list consumed in order; the last one repeats). Each entry:
    ``(status, body)`` or ``("sleep", seconds, status, body)``."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.inflight = 0
        self.max_inflight = 0
        self.lock = threading.Lock()
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with srv.lock:
                    srv.requests.append({"auth": self.headers.get("Authorization"), "body": body})
                    step = srv.script.pop(0) if len(srv.script) > 1 else srv.script[0]
                    srv.inflight += 1
                    srv.max_inflight = max(srv.max_inflight, srv.inflight)
                try:
                    if step[0] == "sleep":
                        time.sleep(step[1])
                        step = step[2:]
                    status, payload = step
                    data = json.dumps(payload).encode() if not isinstance(payload, bytes) else payload
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                finally:
                    with srv.lock:
                        srv.inflight -= 1

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def reply(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


OK = (200, reply('{"errors":[{"span":"6","category":"number","severity":"major"}]}'))


def client(server, tmp_path=None, **kw):
    tr = J.OpenAITransport(server.url, KEY, timeout_s=kw.pop("timeout_s", 5.0))
    cache = J.JudgeCache(tmp_path / "c.sqlite" if tmp_path else None)
    return J.JudgeClient(name="gemma", model="gemma-4", transport=tr, cache=cache, backoff_s=0.01, **kw)


def run(coro):
    return J.run_sync(coro)


@pytest.fixture
def server_factory():
    made = []

    def make(script):
        s = Server(script)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def test_success_request_shape_and_auth(server_factory):
    s = server_factory([OK])
    c = client(s, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    r = run(c.judge(ITEM))
    assert r.ok and r.errors == [{"span": "6", "category": "number", "severity": "major"}]
    req = s.requests[0]
    assert req["auth"] == f"Bearer {KEY}"
    b = req["body"]
    assert b["model"] == "gemma-4" and b["temperature"] == 0.0 and b["max_tokens"] == 200
    assert b["response_format"]["type"] == "json_schema"
    assert b["chat_template_kwargs"] == {"enable_thinking": False}
    assert b["messages"] == build_messages("mk-sq", "legal", "Член 5.", "Neni 6.")


def test_retries_on_429_and_500_then_succeeds(server_factory):
    s = server_factory([(429, {"error": "busy"}), (500, {"error": "x"}), OK])
    r = run(client(s, retries=3).judge(ITEM))
    assert r.ok and r.attempts == 3 and len(s.requests) == 3


def test_gives_up_after_retries(server_factory):
    s = server_factory([(503, {"error": "down"})])
    r = run(client(s, retries=2).judge(ITEM))
    assert not r.ok and r.failure == "http" and len(s.requests) == 3


def test_permanent_4xx_is_not_retried(server_factory):
    s = server_factory([(401, {"error": "bad key"})])
    r = run(client(s, retries=3).judge(ITEM))
    assert not r.ok and r.failure == "permanent" and len(s.requests) == 1


def test_timeout_is_retried_and_reported(server_factory):
    s = server_factory([("sleep", 1.0, *OK)])
    r = run(client(s, retries=1, timeout_s=0.2).judge(ITEM))
    assert not r.ok and r.failure == "timeout" and r.attempts == 2


def test_malformed_json_is_retried_then_parse_failure(server_factory):
    s = server_factory([(200, reply("not json at all"))])
    r = run(client(s, retries=2).judge(ITEM))
    assert not r.ok and r.failure == "parse" and len(s.requests) == 3
    s2 = server_factory([(200, reply("{broken")), OK])
    assert run(client(s2, retries=2).judge(ITEM)).ok
    s3 = server_factory([(200, b"<html>gateway</html>")])
    assert run(client(s3, retries=0).judge(ITEM)).failure == "parse"


def test_parse_reply_strict_schema():
    assert J.parse_reply('```json\n{"errors":[]}\n```') == []  # fences / surrounding text are tolerated
    ok = 'Sure: {"errors":[{"span":"a","category":"grammar","severity":"minor"}]} thanks'
    assert J.parse_reply(ok) == [{"span": "a", "category": "grammar", "severity": "minor"}]
    seven = {"errors": [{"span": str(i), "category": "grammar", "severity": "minor"} for i in range(7)]}
    bad_items = [
        '{"errors":[{"span":"b","category":"style","severity":"minor"}]}',  # unknown category
        '{"errors":[{"span":"b","category":"grammar","severity":"critical"}]}',  # unknown severity
        '{"errors":[{"category":"grammar","severity":"minor"}]}',  # missing span
        '{"errors":[{"span":1,"category":"grammar","severity":"minor"}]}',  # non-string span
        '{"errors":[{"span":"b","category":"grammar","severity":"minor","why":"x"}]}',  # extra key
        '{"errors":["junk"]}', '{"errors":[], "note":"x"}', json.dumps(seven),  # junk item, extra key, > maxItems
        "", "[]", '{"err": []}', '{"errors": "none"}']
    for bad in bad_items:
        with pytest.raises(J.ParseError):
            J.parse_reply(bad)


def test_schema_invalid_reply_in_fallback_mode_is_a_failed_call(server_factory):
    """guided_json: false: a reply that breaks the schema is a failed call (group mean, skip rule), not 'no errors'."""
    s = server_factory([(200, reply('{"errors":[{"span":"x","category":"style","severity":"minor"}]}'))])
    r = run(client(s, retries=1, guided_json=False).judge(ITEM))
    assert not r.ok and r.failure == "parse" and r.errors is None
    assert "response_format" not in s.requests[0]["body"]


def test_cache_hit_skips_the_server_and_holds_no_key(server_factory, tmp_path):
    s = server_factory([OK])
    c = client(s, tmp_path)
    assert run(c.judge(ITEM)).ok and len(s.requests) == 1
    r = run(c.judge(ITEM))
    assert r.ok and r.cached and len(s.requests) == 1
    other = J.JudgeItem("mk-sq", "general", "Член 5.", "Neni 6.")  # domain is part of the key
    run(c.judge(other))
    assert len(s.requests) == 2
    c.cache.close()
    raw = (tmp_path / "c.sqlite").read_bytes()
    assert KEY.encode() not in raw
    rows = sqlite3.connect(tmp_path / "c.sqlite").execute("SELECT * FROM judge").fetchall()
    assert all(KEY not in json.dumps(r) for r in rows)
    assert KEY not in repr(c.transport)


def test_failures_are_not_cached(server_factory, tmp_path):
    s = server_factory([(200, reply("nope"))])
    c = client(s, tmp_path, retries=0)
    assert not run(c.judge(ITEM)).ok
    assert c.cache.get(c.cache.key(c.model, ITEM)) is None


def test_concurrency_limit_per_model_and_dedup(server_factory):
    s = server_factory([("sleep", 0.15, *OK)])
    c = client(s, concurrency=2)
    items = [J.JudgeItem("mk-sq", "legal", "a", f"t{i}") for i in range(6)] + [ITEM, ITEM]
    res = run(c.judge_many(items))
    assert all(r.ok for r in res) and len(res) == 8
    assert len(s.requests) == 7  # the duplicate ITEM is sent once
    assert s.max_inflight <= 2


def test_panel_runs_both_judges_and_env_handling(server_factory, tmp_path):
    s = server_factory([OK])
    jcfg = {"base_url_env": "LITELLM_BASE_URL", "api_key_env": "LITELLM_API_KEY", "timeout_s": 5, "retries": 0,
            "max_tokens": 200, "temperature": 0.0, "guided_json": False,
            "models": {"gemma": {"model_env": "JUDGE_GEMMA_MODEL", "concurrency": 1, "extra_body": {}},
                       "qwen": {"model_env": "JUDGE_QWEN_MODEL", "concurrency": 1,
                                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}}}
    env = {"LITELLM_BASE_URL": s.url, "LITELLM_API_KEY": KEY, "JUDGE_GEMMA_MODEL": "g4", "JUDGE_QWEN_MODEL": "q"}
    assert all(J.env_status(jcfg, env).values())
    panel = J.build_panel(jcfg, tmp_path / "p.sqlite", env=env)
    out = panel.run([ITEM])
    assert out["gemma"][0].ok and out["qwen"][0].ok
    models = sorted(r["body"]["model"] for r in s.requests)
    assert models == ["g4", "q"]
    assert all("response_format" not in r["body"] for r in s.requests)  # guided_json off
    panel.close()
    with pytest.raises(SystemExit, match="LITELLM_API_KEY"):
        J.build_panel(jcfg, None, env={"LITELLM_BASE_URL": s.url})


def test_load_dotenv(tmp_path, monkeypatch):
    p = tmp_path / ".env"
    p.write_text('# keys\nexport LITELLM_API_KEY="abc"\nJUDGE_QWEN_MODEL=q\n\nBAD LINE\n')
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    monkeypatch.setenv("JUDGE_QWEN_MODEL", "already")
    assert J.load_dotenv(p) == 1
    import os

    assert os.environ["LITELLM_API_KEY"] == "abc" and os.environ["JUDGE_QWEN_MODEL"] == "already"
    monkeypatch.delenv("LITELLM_API_KEY")
