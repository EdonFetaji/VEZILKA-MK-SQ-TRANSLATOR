"""TG-20 data: Gazette full train split + G_REPLAY (budgeted sample of G), seeded interleave; GAZ_DEV subset."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pyarrow as pa
import pytest
from test_opus_g import FakeProcessor, FakeScorer
from test_opus_g import fake_cache as fake_opus_cache

from src.datasets.gazette import GazetteLoader
from src.datasets.opus import freeze_g
from src.pipeline import mixture
from src.pipeline.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "src" / "configs"


def fake_gazette(tmp_path: Path, n: int = 300) -> GazetteLoader:
    loader = GazetteLoader(cache_dir=str(tmp_path))
    tbl = pa.table({"mk": [f"член {i}" for i in range(n)], "sq": [f"neni {i}" for i in range(n)],
                    "source_id": ["gazette"] * n, "doc_id": [f"{i // 10:03d}.pdf" for i in range(n)],
                    "meta": [json.dumps({"year": 2015})] * n})
    path = loader.path("train")
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(path), "wb") as f, pa.ipc.new_stream(f, tbl.schema) as w:
        w.write_table(tbl, max_chunksize=100)
    path.with_suffix(".json").write_text(json.dumps({"rows": n, "revision": "fedcba9876543210"}))
    return loader


def test_gazette_subset_and_no_slices(tmp_path):
    loader = fake_gazette(tmp_path)
    ds = loader.load("train")
    a, b = loader.select(ds, subset=50), loader.select(ds, subset=50)
    assert len(a) == 50 and a["mk"] == b["mk"]  # fixed per seed
    assert loader.select(ds, subset=50, seed=2)["mk"] != a["mk"]
    assert len(loader.select(ds, max_rows=7)) == 7
    with pytest.raises(NotImplementedError, match="full train split"):
        loader.select(ds, slice="L_ARMS")


def test_tg20_full_train_plus_replay_interleaved(tmp_path, monkeypatch):
    fake_gazette(tmp_path)
    opus_loader = fake_opus_cache(tmp_path, monkeypatch)
    freeze_g(opus_loader, seed=1, scorer=FakeScorer(), held_out=set(), log=lambda *_: None)
    loaders = {"gazette": lambda **kw: GazetteLoader(cache_dir=str(tmp_path)),
               "opus": lambda **kw: type(opus_loader)(cache_dir=str(tmp_path))}
    monkeypatch.setattr(mixture, "get_loader", lambda name: loaders[name])
    cfg = load_config(CONFIGS / "TG-20.yaml")
    gaz, g_replay = cfg.data.mixture
    assert gaz.name == "GAZ_TRAIN" and gaz.split == "train" and not gaz.select
    assert g_replay.directions == "frozen" and g_replay.select == {"tag": "G_REPLAY"}
    g_tokens = sum(len(f"{c['prompt']}{c['completion']}".split()) + 1 for c in
                   mixture.entry_examples(dataclasses.replace(g_replay, tokens_m=None), FakeProcessor(), 2048)[0])
    small = dataclasses.replace(g_replay, tokens_m=g_tokens / 2 / 1e6)
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, mixture=[gaz, small]))

    ds, man = mixture.build_train_dataset(cfg, FakeProcessor())
    ds2, _ = mixture.build_train_dataset(cfg, FakeProcessor())
    assert ds["completion"] == ds2["completion"]  # deterministic per seed
    e_l, e_g = man["entries"]
    assert e_l["records"] == 300 and e_l["examples"] == 600  # all train rows, both directions
    assert e_g["tokens"] <= small.tokens_m * 1e6 and e_g["budget"]["seed"] == cfg.seed
    assert len(ds) == e_l["examples"] + e_g["examples"]
    assert set(man["token_shares"]) == {"GAZ_TRAIN", "G_REPLAY"} and "interleave" in man["order"]
    g_pos = [i for i, c in enumerate(ds["completion"]) if not ("neni" in c or "член" in c)]
    assert len(g_pos) == e_g["examples"] > 0
    assert min(g_pos) < len(ds) - len(g_pos)  # interleaved, not GAZ_TRAIN then G_REPLAY


def test_g_replay_shares_g_frozen_file(tmp_path, monkeypatch):
    loader = fake_opus_cache(tmp_path, monkeypatch)
    freeze_g(loader, seed=1, scorer=FakeScorer(), held_out=set(), log=lambda *_: None)
    assert len(loader.select(None, tag="G_REPLAY")) == len(loader.select(None, tag="G"))
    assert loader.frozen_file(tag="G_REPLAY") == loader.frozen_file(tag="G")


def test_sample_to_budget():
    idx = mixture.sample_to_budget([10] * 100, 255, seed=1)
    assert len(idx) == 25 and idx == sorted(idx)
    assert idx == mixture.sample_to_budget([10] * 100, 255, seed=1)
    assert idx != mixture.sample_to_budget([10] * 100, 255, seed=2)
