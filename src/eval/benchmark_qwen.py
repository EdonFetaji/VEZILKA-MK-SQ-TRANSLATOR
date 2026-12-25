"""Benchmark the team's Qwen chat model (LiteLLM) on our eval sets, scored exactly like our models.

    export LITELLM_BASE_URL=https://litellm.vezilka.ai/v1
    export LITELLM_API_KEY=...            # team key
    export QWEN_MODEL=qwen4-N             # the team's instance
    uv run python -m src.eval.benchmark_qwen --limit 20                  # smoke test
    uv run python -m src.eval.benchmark_qwen                             # FLORES_DEV, FLORES_DEVTEST, NTREX
    uv run python -m src.eval.benchmark_qwen --no-think                  # ask the server to skip thinking

**Prompt.** The model gets TranslateGemma's own instruction as a single user message: the text inside
the user turn of the base TranslateGemma chat template (``TranslationTask`` renders the same template for
training/eval). No instruction is written here, so Qwen and TG-* see the same instruction.

**Decoding.** Chat completions, ``temperature 0``, ``max_tokens 32768`` (the model thinks first and the
reasoning counts against it). Any ``<think>…</think>`` left in ``content`` is removed. A reply cut off at
``max_tokens`` is recorded with ``hit_limit: true`` (its hyp is whatever answer text came back, often empty).

**Rules of the shared server.** One request in flight per model (strictly sequential here), retry with
exponential backoff on 429 / 5xx / timeouts.

**Resume.** Each translation is appended to ``partial.<SET>.<dir>.jsonl`` as it arrives; a restart picks
up where it stopped. A finished set becomes ``hyps.<SET>.<dir>.jsonl`` (decode schema), and then the same
scoring as ``training_pipeline.evaluate_model`` runs (COMET-22, OpenLID, 10k bootstrap, ``scores.json``)
into ``runs/<RUN>/eval/final`` (copy: ``results/<RUN>-scores.json``) (``<RUN>`` default ``QWEN-<model>``, ``-nothink`` with ``--no-think``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from src.eval.benchmark_google_translate import DEFAULT_SETS, ROOT, complete, score
from src.eval.decode import DERIVED, DIRECTIONS, SETS, load_rows

THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
RETRY = (408, 409, 425, 429, 500, 502, 503, 504)


class Instruction:
    """TranslateGemma's user-turn text for (text, src, tgt), from the base model's chat template."""

    def __init__(self) -> None:
        from transformers import AutoTokenizer

        from training_pipeline import base_model

        path, rev = base_model()
        self.source = f"{path}@{rev}" if rev else path
        self.tok = AutoTokenizer.from_pretrained(path, revision=rev)

    def __call__(self, text: str, src: str, tgt: str) -> str:
        msg = [{"role": "user", "content": [{"type": "text", "source_lang_code": src,
                                             "target_lang_code": tgt, "text": text}]}]
        p = self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        start, end = "<start_of_turn>user\n", "<end_of_turn>"
        if start not in p or end not in p:
            raise ValueError(f"unexpected TranslateGemma template output: {p[:200]!r}")
        return p.split(start, 1)[1].split(end, 1)[0]


class Qwen:
    def __init__(self, base_url: str, key: str, model: str, max_tokens: int, temperature: float,
                 think: bool, timeout: float) -> None:
        self.url, self.model = base_url.rstrip("/"), model
        self.http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {key}"})
        self.params: dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature}
        if not think:  # vLLM / Qwen chat-template switch; passed through by LiteLLM
            self.params["chat_template_kwargs"] = {"enable_thinking": False}

    def check(self) -> None:
        r = self.http.get(f"{self.url}/models")
        r.raise_for_status()
        ids = [m["id"] for m in r.json().get("data", [])]
        if self.model not in ids:
            raise SystemExit(f"{self.model} is not in /models for this key: {ids}")

    def ask(self, prompt: str, tries: int = 8) -> dict[str, Any]:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], **self.params}
        for k in range(tries):
            try:
                r = self.http.post(f"{self.url}/chat/completions", json=body)
                if r.status_code in RETRY and k < tries - 1:
                    raise httpx.HTTPStatusError("retry", request=r.request, response=r)
                if r.status_code >= 400:
                    raise SystemExit(f"API error {r.status_code}: {r.text[:500]}")
                return r.json()
            except (httpx.HTTPStatusError, httpx.TransportError) as e:
                if k == tries - 1:
                    raise SystemExit(f"giving up after {tries} tries: {e}") from None
                wait = min(60, 2**k)
                print(f"  retry {k + 1}/{tries - 1} in {wait}s ({e})", flush=True)
                time.sleep(wait)
        raise RuntimeError("unreachable")


def answer(resp: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """(translation, finish_reason, usage) from a chat completion; strips any reasoning text."""
    ch = resp["choices"][0]
    text = ch["message"].get("content") or ""
    text = THINK.sub("", text)
    if "</think>" in text:  # opening tag eaten by the template, closing tag left in the content
        text = text.split("</think>", 1)[1]
    return text.strip(), ch.get("finish_reason") or "", resp.get("usage") or {}


def run_set(q: Qwen, inst: Instruction, rows: list[dict[str, Any]], name: str, direction: str,
            out: Path) -> dict[str, Any]:
    src, tgt = direction.split("-")
    key = f"{name}.{direction}"
    final = out / f"hyps.{key}.jsonl"
    partial = out / f"partial.{key}.jsonl"
    done: dict[int, dict[str, Any]] = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["i"]] = r
    t0, n_new = time.monotonic(), 0
    with partial.open("a", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            if i in done:
                continue
            rec = {"i": i, "id": row["id"], "src": row[src], "ref": row[tgt], "hyp": "", "src_tokens": None,
                   "hyp_tokens": None, "hit_limit": False, "finish_reason": None, "reasoning_tokens": None}
            if row[src].strip():
                hyp, finish, usage = answer(q.ask(inst(row[src], src, tgt)))
                details = usage.get("completion_tokens_details") or {}
                rec |= {"hyp": " ".join(hyp.split("\n")).strip(), "hyp_tokens": usage.get("completion_tokens"),
                        "hit_limit": finish == "length", "finish_reason": finish,
                        "reasoning_tokens": details.get("reasoning_tokens")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[i] = rec
            n_new += 1
            if n_new % 10 == 0:
                rate = (time.monotonic() - t0) / n_new
                print(f"  {key}: {len(done)}/{len(rows)}  ({rate:.1f} s/seg, "
                      f"~{rate * (len(rows) - len(done)) / 60:.0f} min left)", flush=True)
    with final.open("w", encoding="utf-8") as f:
        for i in range(len(rows)):
            f.write(json.dumps(done[i], ensure_ascii=False) + "\n")
    partial.unlink()
    return {"file": final.name, "n": len(rows), "hit_limit": sum(r["hit_limit"] for r in done.values()),
            "empty_hyp": sum(not r["hyp"] for r in done.values())}


def main(argv: list[str] | None = None) -> int:
    from src.rl.judges import load_dotenv

    load_dotenv(ROOT / ".env")  # gitignored LITELLM_* / QWEN_MODEL; already-exported vars win. Before the parser:
    # its defaults read the environment
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=os.environ.get("QWEN_MODEL"), help="default $QWEN_MODEL")
    ap.add_argument("--base-url", default=os.environ.get("LITELLM_BASE_URL", "https://litellm.vezilka.ai/v1"))
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS, choices=sorted(set(SETS) - set(DERIVED)))
    ap.add_argument("--max-tokens", type=int, default=32768, help="includes the reasoning tokens")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-think", action="store_true", help="send chat_template_kwargs.enable_thinking=false")
    ap.add_argument("--timeout", type=float, default=900, help="seconds per request")
    ap.add_argument("--run", default=None, help="run id (default QWEN-<model>[-nothink])")
    ap.add_argument("--out", type=Path, default=None, help="default runs/<RUN>/eval/final")
    ap.add_argument("--limit", type=int, default=None, help="first N rows per set (smoke test)")
    ap.add_argument("--force", action="store_true", help="redo sets that already have a hyps file")
    ap.add_argument("--no-score", action="store_true", help="translate only")
    a = ap.parse_args(argv)
    key = os.environ.get("LITELLM_API_KEY")
    if not key or not a.model:
        raise SystemExit("set LITELLM_API_KEY and QWEN_MODEL (or --model)")

    run_id = a.run or f"QWEN-{a.model}" + ("-nothink" if a.no_think else "")
    out = a.out or ROOT / "runs" / run_id / "eval" / "final"
    out.mkdir(parents=True, exist_ok=True)
    q = Qwen(a.base_url, key, a.model, a.max_tokens, a.temperature, not a.no_think, a.timeout)
    q.check()
    inst = Instruction()
    data = {name: load_rows(name, a.limit) for name in a.sets}
    print(f"{run_id}: {sum(map(len, data.values())) * 2} segments, one request at a time")
    t0, files = time.monotonic(), {}
    for name, rows in data.items():
        for d in DIRECTIONS:
            k = f"{name}.{d}"
            if complete(out / f"hyps.{k}.jsonl", len(rows)) and not a.force:
                print(f"{k}: done already")
                files[k] = {"file": f"hyps.{k}.jsonl", "n": len(rows), "cached": True}
                continue
            if a.force:
                (out / f"partial.{k}.jsonl").unlink(missing_ok=True)
            print(f"{k}: {len(rows)} segments")
            files[k] = run_set(q, inst, rows, name, d, out)
    system = f"{a.model} via LiteLLM ({a.base_url})"
    meta = {"system": system,
            "decoding": {"engine": "OpenAI-compatible chat completions (LiteLLM)", "model": a.model,
                         "temperature": a.temperature, "max_tokens": a.max_tokens, "thinking": not a.no_think,
                         "prompt": f"TranslateGemma instruction (user turn of {inst.source} chat template)",
                         "concurrency": 1},
            "files": files, "seconds": round(time.monotonic() - t0, 1),
            "created": datetime.now(UTC).isoformat(timespec="seconds")}
    (out / "decode.json").write_text(json.dumps(meta, indent=2) + "\n")
    if not a.no_score:
        score(run_id, out, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
