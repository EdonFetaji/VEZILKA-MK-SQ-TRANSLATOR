"""Publish RL results to a NEW private HF repo (``<namespace>/tg-mk-sq-rl``, same namespace as the TG repos).

    python -m src.rl.publish RL-GRPO [--with-weights] [--dry-run]

Uploads, per RL id, only an allow-list: the LoRA adapter (``adapter/``), configs and reports (``*.json``,
``*.yaml``), eval outputs (``runs/<id>/eval/final/``) and, with ``--with-weights``, the merged model. Never the
judge cache, ``.env``, checkpoints' optimizer state or anything else. The repo is created private on the first
real upload; ``--dry-run`` lists what would go up and touches nothing.
"""

from __future__ import annotations

import argparse
import fnmatch
from pathlib import Path
from typing import Any

from src.rl import config as C

ALLOW = ("adapter/*", "*.json", "*.yaml", "eval/final/*")
WEIGHTS = ("model/*",)
DENY = ("*judge_cache*", "*.sqlite*", "*.env", ".env*", "*optimizer*", "*scheduler*", "*rng_state*", "checkpoint-*")


def repo_id(cfg: dict[str, Any]) -> str:
    from src.pipeline.hub import PUBLIC_REPO

    return f"{PUBLIC_REPO.split('/')[0]}/{cfg['publish']['repo']}"


def allowed(rel: str, with_weights: bool) -> bool:
    if any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(Path(rel).name, p) for p in DENY):
        return False
    pats = ALLOW + (WEIGHTS if with_weights else ())
    return any(fnmatch.fnmatch(rel, p) for p in pats)


def collect(run_dir: Path, eval_dir: Path | None, with_weights: bool) -> dict[str, Path]:
    """``{path in repo (relative to the id folder): local file}``."""
    files: dict[str, Path] = {}
    for p in sorted(run_dir.rglob("*")) if run_dir.exists() else []:
        rel = p.relative_to(run_dir).as_posix()
        if p.is_file() and allowed(rel, with_weights):
            files[rel] = p
    if eval_dir and eval_dir.exists():
        for p in sorted(eval_dir.iterdir()):
            if p.is_file() and not p.name.startswith("partial."):
                files[f"eval/final/{p.name}"] = p
    return files


def publish(cfg: dict[str, Any], run_id: str, with_weights: bool = False, dry_run: bool = False, api=None) -> dict:
    from src.pipeline.hub import RUNS_DIR

    files = collect(C.out_dir(cfg) / run_id, RUNS_DIR / run_id / "eval" / "final", with_weights)
    repo = repo_id(cfg)
    if dry_run or not files:
        for rel in files:
            print(f"(dry run) {repo}/{run_id}/{rel}")
        return {"repo": repo, "files": len(files), "uploaded": False}
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    api.create_repo(repo, repo_type="model", private=bool(cfg["publish"].get("private", True)), exist_ok=True)
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo=f"{run_id}/{rel}", path_or_fileobj=str(p)) for rel, p in files.items()]
    api.create_commit(repo, operations=ops, repo_type="model", commit_message=f"{run_id}: RL results")
    print(f"published {len(files)} files -> {repo}/{run_id}/")
    return {"repo": repo, "files": len(files), "uploaded": True}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="publish an RL run to the private RL repo")
    ap.add_argument("run_id")
    ap.add_argument("--config", default=None)
    ap.add_argument("--with-weights", action="store_true", help="also upload the merged model (~24 GB)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    publish(C.load(args.config), args.run_id, args.with_weights, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
