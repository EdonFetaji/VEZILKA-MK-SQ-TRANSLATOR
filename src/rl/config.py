"""Load ``src/rl/configs/*.yaml`` with env-var overrides for paths. Secrets only ever come from the environment."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "src" / "rl" / "configs" / "grpo.yaml"

#: env var -> dotted config key (paths and model locations; never secrets)
ENV_OVERRIDES = {
    "RL_OUT_DIR": "out_dir",
    "RL_POLICY_MODEL": "policy.model",
    "RL_PROCESSOR": "policy.processor",
    "RL_JUDGE_CACHE": "judges.cache",
}


def _set(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    *head, last = dotted.split(".")
    for k in head:
        cfg = cfg.setdefault(k, {})
    cfg[last] = value


def _get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    for k in dotted.split("."):
        if not isinstance(cfg, dict) or k not in cfg:
            return default
        cfg = cfg[k]
    return cfg


def load(path: str | Path | None = None, overrides: dict[str, Any] | None = None,
         env: dict[str, str] | None = None, profile: str | None = None) -> dict[str, Any]:
    """The config dict: file, then the ``profiles.<profile>`` overrides, then env overrides (``ENV_OVERRIDES``),
    then ``overrides`` (dotted keys)."""
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    cfg = copy.deepcopy(cfg)
    if profile:
        prof = (cfg.get("profiles") or {}).get(profile)
        if prof is None:
            raise SystemExit(f"unknown profile {profile!r}; known: {sorted(cfg.get('profiles') or {})}")
        for key, value in prof.items():
            _set(cfg, key, value)
        cfg["profile"] = profile
    env = os.environ if env is None else env
    for var, key in ENV_OVERRIDES.items():
        if env.get(var):
            _set(cfg, key, env[var])
    for key, value in (overrides or {}).items():
        _set(cfg, key, value)
    return cfg


def resolve_path(p: str | Path) -> Path:
    """Absolute path; relative paths are relative to the repo root."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def out_dir(cfg: dict[str, Any]) -> Path:
    return resolve_path(cfg["out_dir"])


def get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    return _get(cfg, dotted, default)


def resolve_model(spec: str) -> str:
    """A model location for ``from_pretrained``: an existing local dir (relative to the repo root allowed),
    otherwise the string unchanged (a hub id)."""
    p = resolve_path(spec)
    return str(p) if p.exists() else spec
