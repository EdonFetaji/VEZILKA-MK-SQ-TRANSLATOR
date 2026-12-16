"""Export a run (default TG-20) as a text-only checkpoint for vLLM: ``Gemma3ForCausalLM``, no vision tower.

    python export.py      # -> ~/models/tg-20-text; needs only huggingface_hub

TranslateGemma is saved as ``Gemma3ForConditionalGeneration`` (SigLIP vision tower + projector, ~0.4B
params). Translation never uses them, so this keeps only ``language_model.*`` (renamed to the causal-LM
names) and the text config. The language-model tensors are copied byte for byte (safetensors headers
rewritten, no torch, no dtype change), so outputs on text are identical; vLLM then loads a plain decoder:
less memory, faster start, no multimodal profiling or encoder cache.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

REPO = "EdonFetaji/translategemma-mk-sq"
PREFIX = "language_model."  # language_model.model.layers.0... -> model.layers.0...
COPY = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]


def _header(f) -> tuple[dict, int]:
    n = struct.unpack("<Q", f.read(8))[0]
    return json.loads(f.read(n)), 8 + n


def strip_shard(src: Path, dst: Path) -> dict[str, str]:
    """Write ``dst`` with only the language-model tensors of ``src`` (renamed). Returns ``{name: shard}``."""
    with open(src, "rb") as f:
        head, base = _header(f)
        keep = sorted((k, v) for k, v in head.items() if k.startswith(PREFIX))
        if not keep:  # vision-only shard
            return {}
        out, pos = {"__metadata__": head.get("__metadata__", {"format": "pt"})}, 0
        for k, v in keep:
            a, b = v["data_offsets"]
            out[k[len(PREFIX):]] = {**v, "data_offsets": [pos, pos + b - a]}
            pos += b - a
        raw = json.dumps(out, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)  # header padded to 8 bytes, as safetensors writes it
        with open(dst, "wb") as g:
            g.write(struct.pack("<Q", len(raw)) + raw)
            for _, v in keep:
                a, b = v["data_offsets"]
                f.seek(base + a)
                left = b - a
                while left:
                    chunk = f.read(min(left, 1 << 26))
                    g.write(chunk)
                    left -= len(chunk)
    return {k[len(PREFIX):]: dst.name for k, _ in keep}


def text_config(cfg: dict) -> dict:
    """The causal-LM config: ``text_config`` + bf16, plus the pre-``rope_parameters`` rope keys so older
    vLLM / transformers read the same RoPE (local 10k; global 1M with linear x8)."""
    t = {**cfg["text_config"], "architectures": ["Gemma3ForCausalLM"], "dtype": "bfloat16",
         "torch_dtype": "bfloat16", "tie_word_embeddings": cfg.get("tie_word_embeddings", True)}
    rp = t.get("rope_parameters") or {}
    if "full_attention" in rp:
        full, local = rp["full_attention"], rp.get("sliding_attention", {})
        t.setdefault("rope_theta", full.get("rope_theta"))
        t.setdefault("rope_local_base_freq", local.get("rope_theta", 10000))
        if full.get("rope_type", "default") != "default":
            t.setdefault("rope_scaling", {"rope_type": full["rope_type"], "factor": full["factor"]})
    return t


def export(src: Path, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text())
    if cfg["architectures"] != ["Gemma3ForConditionalGeneration"]:
        raise ValueError(f"expected Gemma3ForConditionalGeneration, got {cfg['architectures']}")
    shards = sorted(set(json.loads((src / "model.safetensors.index.json").read_text())["weight_map"].values()))
    weight_map: dict[str, str] = {}
    for s in shards:
        weight_map |= strip_shard(src / s, out / s)
        print(f"{s}: {sum(v == s for v in weight_map.values())} tensors")
    size = sum((out / s).stat().st_size for s in set(weight_map.values()))
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": size}, "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    (out / "config.json").write_text(json.dumps(text_config(cfg), indent=2))
    for f in COPY:
        if (src / f).exists():
            shutil.copyfile(src / f, out / f)
    print(f"{len(weight_map)} tensors, {size / 1e9:.1f} GB -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="TG-20", help=f"run folder in {REPO}")
    ap.add_argument("--src", type=Path, default=None, help="local <run>/model dir (default: download it)")
    ap.add_argument("--out", type=Path, default=Path("~/models/tg-20-text").expanduser())
    ap.add_argument("--revision", default=None)
    a = ap.parse_args()
    src = a.src
    if src is None:
        from huggingface_hub import snapshot_download

        root = a.out.parent / "hub"
        snapshot_download(REPO, allow_patterns=[f"{a.run}/model/*"], local_dir=root, revision=a.revision)
        src = root / a.run / "model"
    export(src, a.out)


if __name__ == "__main__":
    main()
