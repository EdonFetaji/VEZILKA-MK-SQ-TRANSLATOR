"""Translate with TG-20 (vLLM, directly or behind LiteLLM), using its exact training/eval prompt.

    export LITELLM_API_KEY=...                                          # team key (omit for a bare vLLM)
    python client.py --dir mk-sq "Добро утро."
    python client.py --dir sq-mk --file in.sq.txt --out out.mk.txt

The chat endpoint drops TranslateGemma's ``source_lang_code`` / ``target_lang_code``, so the prompt is
rendered here with the model's chat template (as ``TranslationTask.format`` / ``src.eval.decode`` do:
template ``<bos>`` stripped; the server's tokenizer adds one) and sent as text to ``/v1/completions``.
Only standard OpenAI fields are used, so a LiteLLM proxy passes them through. Greedy,
``max_tokens = min(1024, 2 * source_tokens + 32)``, stop at ``<end_of_turn>``.
Needs only ``httpx`` and ``transformers`` (tokenizer).
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from transformers import AutoTokenizer

URL = "https://litellm.vezilka.ai"
STOP = ["<end_of_turn>"]


class Translator:
    def __init__(self, tokenizer: str, url: str = URL, model: str = "tg-20", api_key: str | None = None,
                 concurrency: int = 32) -> None:
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        self.url, self.model, self.concurrency = url.rstrip("/").removesuffix("/v1/completions"), model, concurrency
        self.bos = self.tok.bos_token if self.tok("x")["input_ids"][:1] == [self.tok.bos_token_id] else ""
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.Client(timeout=600, headers=headers, limits=httpx.Limits(max_connections=concurrency))

    def body(self, text: str, direction: str) -> dict:
        src, tgt = direction.split("-")
        msg = [{"role": "user", "content": [{"type": "text", "source_lang_code": src,
                                             "target_lang_code": tgt, "text": text}]}]
        prompt = self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        prompt = prompt.removeprefix(self.bos) if self.bos else prompt
        n_src = len(self.tok(text, add_special_tokens=False)["input_ids"])
        return {"model": self.model, "prompt": prompt, "temperature": 0.0,
                "max_tokens": min(1024, 2 * n_src + 32), "stop": STOP}

    def _post(self, body: dict | None) -> str:
        if body is None:
            return ""
        return self.http.post(f"{self.url}/v1/completions", json=body).raise_for_status().json()["choices"][0]["text"].strip()

    def translate(self, texts: list[str], direction: str) -> list[str]:
        bodies = [self.body(t, direction) if t.strip() else None for t in texts]  # tokenize up front (not thread-safe)
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(self._post, bodies))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("texts", nargs="*")
    ap.add_argument("--dir", default="mk-sq", choices=["mk-sq", "sq-mk"])
    ap.add_argument("--file", help="one sentence per line")
    ap.add_argument("--out", help="default: stdout")
    ap.add_argument("--url", default=URL, help="server base URL (bare vLLM: http://<host>:8000)")
    ap.add_argument("--model", default="tg-20")
    ap.add_argument("--api-key", default=os.environ.get("LITELLM_API_KEY"), help="default: $LITELLM_API_KEY")
    ap.add_argument("--tokenizer", default="EdonFetaji/translategemma-mk-sq-tg20", help="model repo or dir (for the tokenizer)")
    ap.add_argument("--concurrency", type=int, default=32, help="requests in flight")
    a = ap.parse_args()
    texts = Path(a.file).read_text(encoding="utf-8").splitlines() if a.file else a.texts
    if not texts:
        ap.error("give sentences or --file")
    out = "\n".join(h.replace("\n", " ") for h in Translator(a.tokenizer, a.url, a.model, a.api_key, a.concurrency).translate(texts, a.dir))
    Path(a.out).write_text(out + "\n", encoding="utf-8") if a.out else sys.stdout.write(out + "\n")


if __name__ == "__main__":
    main()
