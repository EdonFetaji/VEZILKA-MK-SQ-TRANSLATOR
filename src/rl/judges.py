"""Async client for the two remote LLM judges (Gemma 4, Qwen) on an OpenAI-compatible server (LiteLLM).

* Transport: one small adapter (``OpenAITransport``: POST ``{base_url}/chat/completions`` with a Bearer key).
  Swap it if an endpoint is not OpenAI-compatible; nothing else changes.
* Concurrency is per judge model (an ``asyncio.Semaphore``; default 1 = the shared server's "one request in
  flight per model" rule). Identical requests are de-duplicated before sending.
* Retries with exponential backoff on 429 / 5xx / timeouts / transport errors, and on unparseable JSON.
* A sqlite cache keyed on (model, prompt version, direction, domain, source, translation) stores parsed results
  only. API keys never go into the cache, configs or logs; they are read from the environment at start-up.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from src.rl import judge_prompt
from src.rl.spans import CATEGORIES, MAX_ERRORS, SEVERITIES


class TransientError(Exception):
    """Worth retrying: 429, 5xx, timeout, connection error."""


class PermanentError(Exception):
    """Not worth retrying: 4xx other than 429 (bad request, auth)."""


class ParseError(Exception):
    """The reply is not the JSON the schema asks for."""


@dataclass(frozen=True)
class JudgeItem:
    direction: str  # mk-sq | sq-mk
    domain: str  # legal | general
    source: str
    translation: str


@dataclass
class JudgeResult:
    ok: bool
    errors: list[dict[str, str]] | None = None
    failure: str | None = None  # http | timeout | parse | permanent | circuit
    cached: bool = False
    latency_s: float = 0.0
    attempts: int = 0


class Transport(Protocol):
    async def chat(self, messages: list[dict[str, str]], *, model: str, max_tokens: int, temperature: float,
                   schema: dict[str, Any] | None, extra_body: dict[str, Any]) -> str: ...

    async def aclose(self) -> None: ...


class OpenAITransport:
    """OpenAI-compatible ``/chat/completions`` (LiteLLM, vLLM). The key is held in memory only."""

    def __init__(self, base_url: str, api_key: str, timeout_s: float = 120.0) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._timeout = timeout_s
        self._client = None
        self._loop = None

    def _http(self):
        """One httpx client per event loop (each reward step runs its own loop; clients are loop-bound)."""
        import httpx

        loop = asyncio.get_running_loop()
        if self._client is None or self._loop is not loop:
            self._client = httpx.AsyncClient(timeout=self._timeout, headers=self._headers)
            self._loop = loop
        return self._client

    def __repr__(self) -> str:  # never print the key
        return f"OpenAITransport({self.url!r})"

    async def chat(self, messages, *, model, max_tokens, temperature, schema, extra_body) -> str:
        import httpx

        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens,
                                "temperature": temperature, **extra_body}
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "mqm_errors", "schema": schema, "strict": True}}
        try:
            r = await self._http().post(self.url, json=body)
        except httpx.TimeoutException as e:
            raise TransientError(f"timeout: {type(e).__name__}") from None
        except httpx.TransportError as e:
            raise TransientError(f"transport: {type(e).__name__}") from None
        if r.status_code == 429 or r.status_code >= 500:
            raise TransientError(f"http {r.status_code}: {r.text[:200]}")
        if r.status_code >= 400:
            raise PermanentError(f"http {r.status_code}: {r.text[:200]}")
        try:
            msg = r.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise ParseError("no choices[0].message in the reply") from None
        return msg.get("content") or ""

    async def aclose(self) -> None:
        if self._client is not None and self._loop is asyncio.get_running_loop():
            await self._client.aclose()
        self._client = None


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_reply(text: str) -> list[dict[str, str]]:
    """``{"errors": [...]}`` -> the error list, validated against ``judge_prompt.SCHEMA`` in Python as well (the
    guided_json: false fallback relies on this). Only code fences / text around the object are tolerated; any schema
    violation (unknown category or severity, missing or extra keys, non-string span, more than 6 errors) raises
    ``ParseError``: the call counts as failed (group-mean penalty, counts toward the skip rule), never as "no errors"."""
    t = _FENCE.sub("", (text or "").strip())
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        raise ParseError("no JSON object")
    try:
        obj = json.loads(t[i:j + 1])
    except json.JSONDecodeError as e:
        raise ParseError(f"invalid JSON: {e.msg}") from None
    if not isinstance(obj, dict) or set(obj) != {"errors"} or not isinstance(obj["errors"], list):
        raise ParseError("top level must be exactly {'errors': [...]}")
    if len(obj["errors"]) > MAX_ERRORS:
        raise ParseError(f"{len(obj['errors'])} errors > maxItems {MAX_ERRORS}")
    out = []
    for e in obj["errors"]:
        if not isinstance(e, dict) or set(e) != {"span", "category", "severity"}:
            raise ParseError(f"error item must have exactly span/category/severity: {e!r}"[:200])
        if not isinstance(e["span"], str) or e["category"] not in CATEGORIES or e["severity"] not in SEVERITIES:
            raise ParseError(f"invalid error item: {e!r}"[:200])
        out.append({"span": e["span"], "category": e["category"], "severity": e["severity"]})
    return out


class JudgeCache:
    """sqlite: key -> parsed errors JSON. Thread-safe; results only (no keys, no prompts)."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(self.path), check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS judge (key TEXT PRIMARY KEY, model TEXT, errors TEXT, "
                             "created REAL)")
            self._db.commit()

    @staticmethod
    def key(model: str, item: JudgeItem) -> str:
        raw = json.dumps([judge_prompt.PROMPT_VERSION, model, item.direction, item.domain, item.source,
                          item.translation], ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str) -> list[dict[str, str]] | None:
        if not self._db:
            return None
        with self._lock:
            row = self._db.execute("SELECT errors FROM judge WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, model: str, errors: list[dict[str, str]]) -> None:
        if not self._db:
            return
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO judge VALUES (?, ?, ?, ?)",
                             (key, model, json.dumps(errors, ensure_ascii=False), time.time()))
            self._db.commit()

    def close(self) -> None:
        if self._db:
            self._db.close()
            self._db = None


@dataclass
class JudgeClient:
    """One judge model. ``judge_many`` keeps order, de-duplicates, uses the cache and the per-model semaphore."""

    name: str
    model: str
    transport: Transport
    cache: JudgeCache = field(default_factory=lambda: JudgeCache(None))
    concurrency: int = 1
    retries: int = 4
    backoff_s: float = 1.0
    backoff_max_s: float = 30.0
    max_tokens: int = 200
    temperature: float = 0.0
    guided_json: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)
    breaker_failures: int = 20  # after this many failed calls in a row ...
    breaker_cooldown_s: float = 300.0  # ... fail fast (no request) for this long, then try again

    def __post_init__(self) -> None:
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None
        self._probe: asyncio.Lock | None = None
        self._fails_in_row = 0
        self._open_until = 0.0
        self._tripped = False  # the breaker has opened: after the cooldown, calls go through one probe at a time

    def _record(self, ok: bool) -> None:
        if ok:
            self._fails_in_row = 0
            self._tripped = False
            return
        self._fails_in_row += 1
        if self.breaker_failures and self._fails_in_row >= self.breaker_failures:
            self._open_until = time.monotonic() + self.breaker_cooldown_s
            self._tripped = True
            # half-open after the cooldown: the first call is a probe, and one more failure re-opens the breaker
            # (a dead model costs one probe per cooldown, not another `breaker_failures` retried calls)
            self._fails_in_row = self.breaker_failures - 1

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(max(1, int(self.concurrency))), loop
            self._probe = asyncio.Lock()
        return self._sem

    def is_open(self) -> bool:
        return time.monotonic() < self._open_until

    def note_deadline(self) -> None:
        """A step deadline cut this judge's calls short, or a call raised an unexpected error: one failure toward the
        breaker."""
        self._record(False)

    async def judge(self, item: JudgeItem) -> JudgeResult:
        key = self.cache.key(self.model, item)
        hit = self.cache.get(key)
        if hit is not None:
            return JudgeResult(True, hit, cached=True)
        if self.is_open():  # circuit open: the server is down, don't wait on it
            return JudgeResult(False, None, failure="circuit")
        msgs = judge_prompt.build_messages(item.direction, item.domain, item.source, item.translation)
        schema = judge_prompt.SCHEMA if self.guided_json else None
        failure, attempts, t0 = "http", 0, time.monotonic()
        async with self._semaphore():
            # re-check after the queue: calls started together all passed the check above before the first failed
            if self.is_open():
                return JudgeResult(False, None, failure="circuit")
            if self._tripped:  # half-open: one probe at a time; the others wait and then see its outcome
                async with self._probe:
                    return await self._attempts(item, key, msgs, schema, t0)
            return await self._attempts(item, key, msgs, schema, t0)

    async def _attempts(self, item: JudgeItem, key: str, msgs, schema, t0: float) -> JudgeResult:
        failure, attempts = "http", 0
        for attempt in range(self.retries + 1):
            if self.is_open():  # tripped meanwhile (e.g. by the probe ahead of us): stop, no extra failure counted
                return JudgeResult(False, None, failure="circuit", latency_s=time.monotonic() - t0, attempts=attempts)
            attempts = attempt + 1
            try:
                text = await self.transport.chat(msgs, model=self.model, max_tokens=self.max_tokens,
                                                 temperature=self.temperature, schema=schema,
                                                 extra_body=self.extra_body)
                errors = parse_reply(text)
            except PermanentError:
                failure = "permanent"
                break
            except ParseError:
                failure = "parse"
            except TransientError as e:
                failure = "timeout" if str(e).startswith("timeout") else "http"
            else:
                self.cache.put(key, self.model, errors)
                self._record(True)
                return JudgeResult(True, errors, latency_s=time.monotonic() - t0, attempts=attempts)
            if attempt < self.retries:
                delay = min(self.backoff_max_s, self.backoff_s * 2 ** attempt)
                await asyncio.sleep(delay * (0.5 + random.random() / 2))
        self._record(False)
        return JudgeResult(False, None, failure=failure, latency_s=time.monotonic() - t0, attempts=attempts)

    async def judge_many(self, items: Sequence[JudgeItem]) -> list[JudgeResult]:
        uniq: dict[JudgeItem, int] = {}
        order = []
        for it in items:
            if it not in uniq:
                uniq[it] = len(order)
                order.append(it)
        results = await asyncio.gather(*(self.judge(it) for it in order))
        return [results[uniq[it]] for it in items]


def run_sync(coro):
    """Run a coroutine from sync code, also when an event loop is already running in this thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def worker():
        try:
            box["v"] = asyncio.run(coro)
        except BaseException as e:  # noqa: BLE001 (re-raised in the caller's thread)
            box["e"] = e

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    if "e" in box:
        raise box["e"]
    return box["v"]


class JudgePanel:
    """Both judges on the same items, concurrently (each judge respects its own concurrency limit).

    ``deadline_s``: wall-clock budget for one ``run`` (one RL step). Calls still pending at the deadline are
    cancelled and returned as failed (``failure="deadline"``), so a hung or slow server costs at most this long per
    step and only the judge term is dropped."""

    def __init__(self, clients: dict[str, JudgeClient], deadline_s: float | None = None) -> None:
        self.clients = clients
        self.deadline_s = deadline_s

    @property
    def names(self) -> list[str]:
        return list(self.clients)

    def run(self, items: Sequence[JudgeItem]) -> dict[str, list[JudgeResult]]:
        uniq = list(dict.fromkeys(items))

        async def go():
            try:
                tasks = {(n, it): asyncio.ensure_future(c.judge(it)) for n, c in self.clients.items() for it in uniq}
                _, pending = await asyncio.wait(tasks.values(), timeout=self.deadline_s)
                for t in pending:
                    t.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                    for n, c in self.clients.items():
                        if any(tasks[(n, it)] in pending for it in uniq):
                            c.note_deadline()
                out = {}
                for n, c in self.clients.items():
                    res = {}
                    for it in uniq:
                        t = tasks[(n, it)]
                        if t in pending or t.cancelled():
                            res[it] = JudgeResult(False, None, failure="deadline")
                            continue
                        exc = t.exception()
                        if exc is None:
                            res[it] = t.result()
                        elif isinstance(exc, Exception):  # unexpected (decode / ssl / KeyError ...): a failed call,
                            c.note_deadline()            # counted toward the breaker; only the judge term drops
                            res[it] = JudgeResult(False, None, failure=f"error:{type(exc).__name__}")
                        else:  # KeyboardInterrupt, SystemExit: never swallowed
                            raise exc
                    out[n] = [res[it] for it in items]
                return out
            finally:
                await self.aclose()  # the http clients belong to this loop

        return run_sync(go()) if items else {n: [] for n in self.clients}

    async def aclose(self) -> None:
        seen = set()
        for c in self.clients.values():
            if id(c.transport) not in seen:
                seen.add(id(c.transport))
                await c.transport.aclose()

    def close(self) -> None:
        for c in self.clients.values():
            c.cache.close()


def active_models(jcfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The judge models to run: ``judges.models`` filtered by ``judges.use`` (null = all)."""
    use = jcfg.get("use")
    if not use:
        return dict(jcfg["models"])
    unknown = [n for n in use if n not in jcfg["models"]]
    if unknown:
        raise SystemExit(f"judges.use names unknown judge models {unknown}; known: {sorted(jcfg['models'])}")
    return {n: jcfg["models"][n] for n in use}


def env_status(jcfg: dict[str, Any], env: dict[str, str] | None = None) -> dict[str, bool]:
    """Which judge env vars are set (values never returned); only the models in ``judges.use``."""
    env = os.environ if env is None else env
    names = [jcfg["base_url_env"], jcfg["api_key_env"], *(m["model_env"] for m in active_models(jcfg).values())]
    return {n: bool(env.get(n)) for n in names}


def build_panel(jcfg: dict[str, Any], cache_path: str | Path | None, env: dict[str, str] | None = None,
                transport: Transport | None = None) -> JudgePanel:
    """The panel from the ``judges`` config block; base URL, key and model names from the environment."""
    env = os.environ if env is None else env
    missing = [n for n, ok in env_status(jcfg, env).items() if not ok]
    if missing and transport is None:
        raise SystemExit(f"judges enabled but env vars missing: {missing} (put them in .env or export them; "
                         "or set judges.enabled: false)")
    if transport is None:
        transport = OpenAITransport(env[jcfg["base_url_env"]], env[jcfg["api_key_env"]], float(jcfg["timeout_s"]))
    cache = JudgeCache(cache_path)
    clients = {}
    for name, m in active_models(jcfg).items():
        clients[name] = JudgeClient(name=name, model=env.get(m["model_env"], name), transport=transport, cache=cache,
                                    concurrency=int(m.get("concurrency", 1)), retries=int(jcfg["retries"]),
                                    max_tokens=int(jcfg["max_tokens"]), temperature=float(jcfg["temperature"]),
                                    guided_json=bool(jcfg.get("guided_json", True)),
                                    extra_body=dict(m.get("extra_body") or {}),
                                    breaker_failures=int((jcfg.get("circuit_breaker") or {}).get("failures", 20)),
                                    breaker_cooldown_s=float((jcfg.get("circuit_breaker") or {}).get("cooldown_s", 300)))
    deadline = jcfg.get("step_deadline_s")
    return JudgePanel(clients, deadline_s=float(deadline) if deadline else None)


_SECRETS = re.compile(r"(?i)\bbearer\s+\S+|\bsk-[A-Za-z0-9_\-]{4,}|\b[A-Za-z0-9_\-]{32,}\b")


def redact(text: str) -> str:
    """Mask anything key-like (``sk-...``, ``Bearer ...``, long tokens) before a server message is printed."""
    return _SECRETS.sub("[REDACTED]", str(text))


def load_dotenv(path: str | Path) -> int:
    """Read KEY=VALUE lines from a .env file into os.environ (existing vars win). Returns how many were set."""
    p = Path(path)
    if not p.exists():
        return 0
    n = 0
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v
            n += 1
    return n
