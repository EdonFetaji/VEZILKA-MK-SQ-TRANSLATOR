"""Shared helpers: processor, prompt rendering (TranslateGemma's native prompt, as SFT and eval), stop tokens."""

from __future__ import annotations

from typing import Any

from src.rl import config as C

STOP_TOKENS = ("<eos>", "<end_of_turn>")


def load_processor(cfg: dict[str, Any]):
    from transformers import AutoProcessor, AutoTokenizer

    p = cfg["policy"]
    path, rev = C.resolve_model(p["processor"]), p.get("processor_revision")
    try:
        return AutoProcessor.from_pretrained(path, revision=rev)
    except (OSError, ValueError, TypeError):
        return AutoTokenizer.from_pretrained(path, revision=rev)


def tokenizer_of(processor: Any):
    return getattr(processor, "tokenizer", processor)


def stop_ids(processor: Any) -> set[int]:
    tok = tokenizer_of(processor)
    ids = {tok.convert_tokens_to_ids(t) for t in STOP_TOKENS}
    ids.discard(tok.unk_token_id)
    ids.discard(None)
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return {int(i) for i in ids}


def render_prompts(processor: Any, rows: list[dict[str, Any]]) -> list[str]:
    """``rows``: dicts with ``src`` and ``direction``. The exact training/eval prompt (TranslationTask)."""
    from src.train_tasks.translation import TranslationTask

    task = TranslationTask(processor)
    out = []
    for r in rows:
        s, t = r["direction"].split("-")
        out.append(task.format({s: r["src"], t: r.get("ref", "")}, r["direction"])["prompt"])
    return out


def load_policy(cfg: dict[str, Any], dtype: str = "bfloat16"):
    """TG-20 (or ``policy.model``) as ``AutoModelForImageTextToText``, as decode.py and the SFT trainer load it."""
    import torch
    from transformers import AutoModelForImageTextToText

    p = cfg["policy"]
    return AutoModelForImageTextToText.from_pretrained(
        C.resolve_model(p["model"]), revision=p.get("revision"), dtype=getattr(torch, dtype),
        attn_implementation=p.get("attn_implementation", "sdpa"))


def load_lid_if_needed(rcfg: dict[str, Any]):
    """OpenLID (as eval uses) when ``langid_mode: gate``; otherwise None. Fails loudly instead of silently
    skipping a gate the config asked for."""
    if rcfg.get("langid_mode", "off") != "gate":
        return None
    from src.eval.metrics import load_lid

    return load_lid()
