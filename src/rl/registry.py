"""RL model ids for ``training_pipeline.py eval`` / ``eval-all --extra`` / ``select-best --extra``.

An RL id starts with ``RL-`` (``RL-GRPO``, ``RL-GRPO-b0.7``, ``RL-ARPO``, ``RL-GRPO-ckpt300``) and names a merged
model at ``<out_dir>/<id>/model`` (``out_dir`` from src/rl/configs/grpo.yaml or env ``RL_OUT_DIR``).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from src.rl import config as C

_ID = re.compile(r"^RL-[A-Za-z0-9][A-Za-z0-9._-]*$")


def is_rl_id(run_id: str) -> bool:
    return bool(_ID.match(run_id or ""))


def model_dir(run_id: str, out_dir: str | Path | None = None) -> Path:
    """The merged model dir of an RL id; raises if it is not an RL id or has no ``config.json``."""
    if not is_rl_id(run_id):
        raise ValueError(f"{run_id!r} is not an RL id (RL-<name>)")
    root = Path(out_dir) if out_dir else C.resolve_path(os.environ.get("RL_OUT_DIR") or C.load()["out_dir"])
    d = root / run_id / "model"
    if not (d / "config.json").exists():
        raise FileNotFoundError(f"{d} has no config.json: merge the adapter first (python -m src.rl.blend merge ...)")
    return d
