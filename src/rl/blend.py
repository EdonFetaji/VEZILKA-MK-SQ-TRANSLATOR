"""Merge an RL LoRA adapter into TG-20, and blend the result back toward TG-20 (plan §6.2).

    python -m src.rl.blend merge --adapter runs/rl/RL-GRPO/checkpoint-300 --out-id RL-GRPO
    python -m src.rl.blend blend --rl-id RL-GRPO --alphas 0.5 0.7 0.9      # -> RL-GRPO-b0.5, -b0.7, -b0.9

Blend: ``W = alpha * W_rl + (1 - alpha) * W_tg20`` for every tensor (= TG-20 + alpha * delta). Done shard by shard on
safetensors files, so only one shard of each model is in memory. Output dirs are ``<out_dir>/<id>/model`` with the
config and processor files copied, which is what ``eval`` / ``eval-all --extra`` read (src/rl/registry.py).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from src.rl import config as C

AUX_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "tokenizer.model", "processor_config.json", "preprocessor_config.json",
             "chat_template.jinja", "chat_template.json")


def blend_tensors(base, rl, alpha: float):
    """alpha * rl + (1 - alpha) * base, computed in fp32, returned in base's dtype."""
    if base.shape != rl.shape:
        raise ValueError(f"shape mismatch {tuple(base.shape)} vs {tuple(rl.shape)}")
    return (alpha * rl.float() + (1.0 - alpha) * base.float()).to(base.dtype)


def _shards(model_dir: Path) -> dict[str, str]:
    """tensor name -> shard file name."""
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    from safetensors import safe_open

    single = model_dir / "model.safetensors"
    with safe_open(str(single), "pt") as f:
        return dict.fromkeys(f.keys(), single.name)


def blend_dirs(base_dir: str | Path, rl_dir: str | Path, alpha: float, out_dir: str | Path) -> Path:
    """Blend two same-architecture safetensors checkpoints into ``out_dir`` (output sharded like ``rl_dir``)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_dir, rl_dir, out = Path(base_dir), Path(rl_dir), Path(out_dir)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha {alpha} not in [0, 1]")
    bmap, rmap = _shards(base_dir), _shards(rl_dir)
    if set(bmap) != set(rmap):
        diff = sorted(set(bmap) ^ set(rmap))[:5]
        raise ValueError(f"tensor names differ between the two models, e.g. {diff}")
    out.mkdir(parents=True, exist_ok=True)
    by_shard: dict[str, list[str]] = {}
    for name, shard in rmap.items():
        by_shard.setdefault(shard, []).append(name)
    changed = 0
    for shard, names in sorted(by_shard.items()):
        tensors = {}
        with safe_open(str(rl_dir / shard), "pt") as fr:
            for name in names:
                with safe_open(str(base_dir / bmap[name]), "pt") as fb:
                    b, r = fb.get_tensor(name), fr.get_tensor(name)
                    changed += int(not torch.equal(b, r.to(b.dtype)))
                    tensors[name] = blend_tensors(b, r, alpha)
        save_file(tensors, str(out / shard), metadata={"format": "pt"})
    if (rl_dir / "model.safetensors.index.json").exists():
        shutil.copy2(rl_dir / "model.safetensors.index.json", out / "model.safetensors.index.json")
    for f in AUX_FILES:
        if (rl_dir / f).exists():
            shutil.copy2(rl_dir / f, out / f)
    info = {"base": str(base_dir), "rl": str(rl_dir), "alpha": alpha, "tensors": len(rmap),
            "tensors_changed_vs_base": changed}
    (out / "blend.json").write_text(json.dumps(info) + "\n")
    print(f"blend alpha={alpha:g}: {changed} of {len(rmap)} tensors differ between RL and base"
          + ("  (WARNING: none: is the adapter merged?)" if changed == 0 else ""))
    return out


def merge_adapter(cfg: dict[str, Any], adapter_dir: str | Path, out_dir: str | Path) -> Path:
    """TG-20 + LoRA adapter, merged, saved in bf16 with the processor (loads like any eval model)."""
    import torch
    from peft import PeftModel

    from src.rl.common import load_policy, load_processor

    model = load_policy(cfg, dtype="float32")  # merge in fp32 (no bf16 rounding of W + BA), cast once at the end
    merged = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload().to(torch.bfloat16)
    out = Path(out_dir)
    merged.save_pretrained(str(out), safe_serialization=True)
    load_processor(cfg).save_pretrained(str(out))
    (out / "merge.json").write_text(json.dumps({"base": cfg["policy"]["model"], "adapter": str(adapter_dir),
                                                "dtype": str(torch.bfloat16)}) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="merge an RL adapter into TG-20; blend RL with TG-20")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--adapter", required=True, help="adapter dir (e.g. runs/rl/RL-GRPO/checkpoint-300)")
    m.add_argument("--out-id", required=True, help="model id, e.g. RL-GRPO (written to <out_dir>/<id>/model)")
    b = sub.add_parser("blend")
    b.add_argument("--rl-id", required=True)
    b.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    args = ap.parse_args(argv)
    cfg = C.load(args.config)
    root = C.out_dir(cfg)
    if args.cmd == "merge":
        out = merge_adapter(cfg, C.resolve_path(args.adapter), root / args.out_id / "model")
        print(f"merged -> {out}")
    else:
        base = Path(C.resolve_model(cfg["policy"]["model"]))
        for a in args.alphas:
            out = blend_dirs(base, root / args.rl_id / "model", a, root / f"{args.rl_id}-b{a:g}" / "model")
            print(f"blend alpha={a:g} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
