# TG-20 Translation API: Reference

A Macedonian ↔ Albanian translation model behind an OpenAI-compatible HTTP API.

## Base

| | |
|---|---|
| Base URL | `https://litellm.vezilka.ai/v1` |
| Model | `tg-20` |
| Auth | Header `Authorization: Bearer <API_KEY>` (team LiteLLM key) |
| Content type | `application/json` |
| Languages | `mk` Macedonian, `sq` Albanian |

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/completions` | Translate (normal or streaming) |
| `GET` | `/v1/models` | List models / health check (`tg-20` must be listed) |

> Use `/v1/completions`. `/v1/chat/completions` is **not supported** for this model: it returns output, but the language codes are lost and quality drops.

---

## POST `/v1/completions`

### Request body

| Field | Type | Required | Value |
|---|---|---|---|
| `model` | string | yes | `"tg-20"` |
| `prompt` | string | yes | The translation prompt, built from the source text and language pair. See [Building the prompt](#building-the-prompt). |
| `temperature` | number | yes | `0` |
| `max_tokens` | integer | yes | `min(1024, 2 × source_token_count + 32)` |
| `stop` | string[] | yes | `["<end_of_turn>"]` |
| `stream` | boolean | no | `false` (default) or `true` for token streaming (SSE) |

### Building the prompt

The prompt is generated with the model's tokenizer chat template, which is public on Hugging Face: `EdonFetaji/translategemma-mk-sq-tg20`. Build it in your service; don't write it by hand.

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("EdonFetaji/translategemma-mk-sq-tg20")   # tokenizer only, a few MB

def build_request(text: str, src: str, tgt: str, stream: bool = False) -> dict:
    msg = [{"role": "user", "content": [{"type": "text", "source_lang_code": src,
                                         "target_lang_code": tgt, "text": text}]}]
    prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True).removeprefix(tok.bos_token)
    n = len(tok(text, add_special_tokens=False).input_ids)
    return {"model": "tg-20", "prompt": prompt, "temperature": 0,
            "max_tokens": min(1024, 2 * n + 32), "stop": ["<end_of_turn>"], "stream": stream}
```

The same template works in Node with `@huggingface/transformers` (`AutoTokenizer.from_pretrained(...)`, then `tokenizer.apply_chat_template(...)`).

### Response (`stream: false`)

`200 OK`, `application/json`:

```json
{
  "id": "cmpl-...",
  "object": "text_completion",
  "created": 1765540000,
  "model": "tg-20",
  "choices": [
    { "index": 0, "text": " Mirëmëngjes, si jeni?", "finish_reason": "stop" }
  ],
  "usage": { "prompt_tokens": 78, "completion_tokens": 9, "total_tokens": 87 }
}
```

| Field | Meaning |
|---|---|
| `choices[0].text` | The translation. Trim whitespace. |
| `choices[0].finish_reason` | `"stop"`: complete. `"length"`: cut off at `max_tokens`. |
| `usage` | Token counts, useful for metering. |

---

## Streaming (`stream: true`)

The response is **Server-Sent Events** (`Content-Type: text/event-stream`).
- Each event is one line, `data: <json>`, followed by a blank line.
- The stream ends with `data: [DONE]`.

### Event format

```
data: {"id":"cmpl-...","object":"text_completion","created":1765540000,"model":"tg-20","choices":[{"index":0,"text":" Mirë","finish_reason":null}]}

data: {"id":"cmpl-...","object":"text_completion","created":1765540000,"model":"tg-20","choices":[{"index":0,"text":"mëngjes,","finish_reason":null}]}

data: {"id":"cmpl-...","object":"text_completion","created":1765540000,"model":"tg-20","choices":[{"index":0,"text":" si jeni?","finish_reason":"stop"}]}

data: [DONE]
```

| Field | Meaning |
|---|---|
| `choices[0].text` | The next piece of the translation. Concatenate all pieces in order. |
| `choices[0].finish_reason` | `null` while generating, then `"stop"` or `"length"` on the last chunk. |

How to handle the stream:
- **Parsing:** read line by line, skip empty lines, strip the `data: ` prefix, and stop at `[DONE]`.
- **Result:** the concatenated text is identical to the non-streaming response; trim the final result.
- **Errors mid-stream:** if the connection drops before `[DONE]`, treat the result as incomplete and retry the whole request.

### Streaming examples

**curl**
```bash
curl -N https://litellm.vezilka.ai/v1/completions \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d "$(python build_request.py 'Добро утро, како сте?' mk sq --stream)"
```

**Python (OpenAI SDK)**
```python
from openai import OpenAI
client = OpenAI(base_url="https://litellm.vezilka.ai/v1", api_key=API_KEY)

req = build_request("Добро утро, како сте?", "mk", "sq")
for chunk in client.completions.create(**req | {"stream": True}):
    print(chunk.choices[0].text, end="", flush=True)
```

**Python (raw HTTP, httpx)**
```python
import json, httpx

with httpx.stream("POST", "https://litellm.vezilka.ai/v1/completions",
                  headers={"Authorization": f"Bearer {API_KEY}"},
                  json=build_request("Добро утро, како сте?", "mk", "sq", stream=True), timeout=600) as r:
    r.raise_for_status()
    for line in r.iter_lines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: "):]
        if data == "[DONE]":
            break
        print(json.loads(data)["choices"][0]["text"], end="", flush=True)
```

**Re-streaming to your own frontend (FastAPI)**
```python
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI

app, llm = FastAPI(), AsyncOpenAI(base_url="https://litellm.vezilka.ai/v1", api_key=API_KEY)

@app.get("/translate")
async def translate(text: str, src: str = "mk", tgt: str = "sq"):
    async def events():
        async for chunk in await llm.completions.create(**build_request(text, src, tgt) | {"stream": True}):
            yield f"data: {json.dumps({'text': chunk.choices[0].text})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")
```

---

## Non-streaming example

**curl**
```bash
curl https://litellm.vezilka.ai/v1/completions \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d "$(python build_request.py 'Добро утро, како сте?' mk sq)"
```

**Python**
```python
r = client.completions.create(**build_request("Mirëmëngjes, si jeni?", "sq", "mk"))
print(r.choices[0].text.strip())
```

`build_request.py` (the CLI helper used by the curl examples):
```python
import json, sys
# paste the build_request() function from above here
text, src, tgt = sys.argv[1:4]
print(json.dumps(build_request(text, src, tgt, stream="--stream" in sys.argv), ensure_ascii=False))
```

---

## Errors

Errors return JSON: `{"error": {"message": "...", "type": "...", "code": "..."}}`.

| Status | Cause | Action |
|---|---|---|
| `400` | Malformed body or unsupported field | Fix the request; send only the fields above |
| `401` / `403` | Missing or invalid key | Check the `Authorization` header |
| `404` | Wrong path or model name | Use `/v1/completions` and `"tg-20"` |
| `429` | Rate limit | Retry with exponential backoff (1, 2, 4, 8 s) |
| `500` / `502` / `503` / `504` | Upstream error or overload | Retry with backoff, up to 5 attempts |

---

## Usage guidelines

- **One segment per request:** a sentence or paragraph. Split long documents before sending.
- **Concurrency:** parallel requests are batched server-side. Around 32 in flight per client is a good default; for more, coordinate with the team (rate limits).
- **Determinism:** `temperature: 0` means the same input gives the same output, so responses are safe to cache.
- **Timeouts:** use about 600 s per request.
- **Latency:** with streaming, the first tokens arrive in a fraction of a second; a full sentence takes about 0.3–1 s.
- **Empty input:** skip it client-side; don't send an empty `text`.
