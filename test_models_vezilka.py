"""Demo: call the self-hosted Vezilka models through LiteLLM (an OpenAI-compatible HTTP API).

Not a pytest test (despite the name): it holds no test functions and does nothing on import.

    uv run --no-sync python test_models_vezilka.py                       # list models, then ask every configured one
    uv run --no-sync python test_models_vezilka.py --model gemma-3-27b   # ask one model (an id from the list)
    uv run --no-sync python test_models_vezilka.py --prompt "Добар ден, како сте?"

Config comes from the environment, after loading the gitignored .env at the repo root (variables already set win):
    LITELLM_BASE_URL   default https://litellm.vezilka.ai/v1
    LITELLM_API_KEY    your key (never printed)
    JUDGE_GEMMA_MODEL  model id, e.g. as listed by step 1
    JUDGE_QWEN_MODEL   model id
"""

import os
from pathlib import Path

import requests

DEFAULT_BASE_URL = "https://litellm.vezilka.ai/v1"
DEFAULT_SOURCE = (
    "Собранието ќе гласа за предлог-законот следната недела."  # "Parliament will vote on the bill next week."
)
TIMEOUT_S = 120


def load_env_file(path):
    """Read KEY=VALUE lines from .env into os.environ; variables that are already set are kept."""
    import os
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def explain_http_error(resp):
    """A readable message for the usual failures (the body is shown, it never contains our key)."""
    hints = {
        401: "unauthorized: the API key is missing, wrong or revoked",
        403: "forbidden: the key may not use this model",
        404: "not found: wrong base URL, or a model id the server doesn't know (see step 1's list)",
        429: "rate limited: wait and retry (one request at a time per model)",
    }
    hint = hints.get(resp.status_code, "server error" if resp.status_code >= 500 else "request failed")
    return f"HTTP {resp.status_code} ({hint}): {resp.text[:300]}"


def list_models(requests, base_url, headers):
    """Step 1: GET /models - which model ids this key can see."""
    url = f"{base_url}/models"
    print(f"\n[step 1] GET {url}")
    resp = requests.get(url, headers=headers, timeout=TIMEOUT_S)
    if resp.status_code != 200:
        print("  " + explain_http_error(resp))
        return []
    ids = sorted(m["id"] for m in resp.json().get("data", []))  # OpenAI format: {"data": [{"id": ...}, ...]}
    for model_id in ids:
        print(f"  - {model_id}")
    if not ids:
        print("  (no models visible to this key)")
    return ids


def ask(requests, base_url, headers, model, prompt):
    """Step 2: POST /chat/completions - one chat request, waited for before the next one is sent."""
    import time

    url = f"{base_url}/chat/completions"
    body = {
        "model": model,  # which model LiteLLM routes the request to
        "messages": [  # the conversation so far: here one system and one user message
            {"role": "system", "content": "You are a professional Macedonian-to-Albanian translator."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,  # deterministic-ish output for a translation
        "max_tokens": 300,  # upper bound on the reply length
    }
    print(f"\n[step 2] POST {url}  model={model}")
    start = time.perf_counter()
    try:
        resp = requests.post(url, headers=headers, json=body, timeout=TIMEOUT_S)
    except requests.Timeout:
        print(f"  timed out after {TIMEOUT_S} s (the model may be loading or busy)")
        return
    except requests.ConnectionError as e:
        print(f"  could not connect: {e}")
        return
    latency = time.perf_counter() - start
    if resp.status_code != 200:
        print("  " + explain_http_error(resp))
        return
    data = resp.json()
    reply = data["choices"][0]["message"]["content"]  # the assistant's answer
    usage = data.get("usage", {})  # token counts, if the server reports them
    print(f"  reply:   {reply.strip()}")
    print(f"  latency: {latency:.2f} s")
    print(
        f"  tokens:  prompt {usage.get('prompt_tokens', '?')}, completion {usage.get('completion_tokens', '?')}, "
        f"total {usage.get('total_tokens', '?')}"
    )


def main():
    import argparse
    import os
    import sys
    from pathlib import Path

    import requests

    ap = argparse.ArgumentParser(description="Call the Vezilka LiteLLM models (OpenAI-compatible API).")
    ap.add_argument(
        "--model", help="ask only this model id (default: JUDGE_GEMMA_MODEL and JUDGE_QWEN_MODEL)"
    )
    ap.add_argument("--prompt", help="the text to translate mk->sq (default: a short legal sentence)")
    args = ap.parse_args()

    # 0. configuration: .env first (gitignored), then the environment
    load_env_file(Path(__file__).resolve().parent / ".env")
    base_url = os.environ.get("LITELLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    api_key = os.environ.get("LITELLM_API_KEY", "")
    print(f"base url: {base_url}")
    print(
        f"key:      {'set, ' + str(len(api_key)) + ' chars' if api_key else 'NOT SET (put LITELLM_API_KEY in .env)'}"
    )
    if not api_key:
        sys.exit(1)

    # every request carries the key as a Bearer token; this dict is never printed
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        list_models(requests, base_url, headers)
    except requests.RequestException as e:
        print(f"  could not list models: {type(e).__name__}: {e}")

    if args.model:
        models = [args.model]
    else:
        models = [m for m in (os.environ.get("JUDGE_GEMMA_MODEL"), os.environ.get("JUDGE_QWEN_MODEL")) if m]
    if not models:
        print("\nno model to ask: pass --model <id> or set JUDGE_GEMMA_MODEL / JUDGE_QWEN_MODEL")
        sys.exit(1)

    source = args.prompt or DEFAULT_SOURCE
    prompt = f"Translate this Macedonian text into Albanian. Reply with the translation only.\n\n{source}"
    for model in models:  # sequential on purpose: one request in flight per model (server rule)
        ask(requests, base_url, headers, model, prompt)


if __name__ == "__main__":
    main()
    # load_env_file(Path(__file__).resolve().parent / ".env")
    # list_models(
    #     requests,
    #     DEFAULT_BASE_URL,
    #     {
    #         "Authorization": f"Bearer {os.environ.get('LITELLM_API_KEY', '')}",
    #         "Content-Type": "application/json",
    #     },
    # )
