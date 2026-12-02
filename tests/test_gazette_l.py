"""TG-20 data: Gazette train cut into L_MAIN / L_ARMS / L_FRESH (freeze L), select, G_REPLAY budget,
L_MAIN + G_REPLAY seeded interleave."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pyarrow as pa
import pytest
from test_opus_g import FakeProcessor, FakeScorer
from test_opus_g import fake_cache as fake_opus_cache

from src.datasets.gazette import L_SLICES, GazetteLoader, freeze_l, split_issues
from src.datasets.opus import freeze_g, norm
from src.pipeline import mixture
from src.pipeline.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "src" / "configs"


def fake_gazette(tmp_path: Path, years=(2015, 2016), issues_per_year=25, rows_per_issue=8) -> GazetteLoader:
    loader = GazetteLoader(cache_dir=str(tmp_path))
    mk, sq, doc, meta = [], [], [], []
    for y in years:
        for k in range(issues_per_year):
            for r in range(rows_per_issue + k % 3):  # issues of different sizes
                mk.append(f"член {y} {k} {r}")
                sq.append(f"neni {y} {k} {r}")
                doc.append(f"{y}-{k:03d}.pdf")
                meta.append(json.dumps({"year": y}))
    mk[0], sq[0] = "Ова е dev реченица", "Kjo është fjali dev"
    tbl = pa.table({"mk": mk, "sq": sq, "source_id": ["gazette"] * len(mk), "doc_id": doc, "meta": meta})
    path = loader.path("train")
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(path), "wb") as f, pa.ipc.new_stream(f, tbl.schema) as w:
        w.write_table(tbl, max_chunksize=100)
    path.with_suffix(".json").write_text(json.dumps({"rows": len(mk), "revision": "fedcba9876543210"}))
    return loader


def test_split_issues_shares_and_determinism():
    rows = {f"i{k}": 10 + k % 7 for k in range(200)}
    year = {f"i{k}": str(2000 + k % 4) for k in range(200)}
    a = split_issues(rows, year, seed=1)
    assert a == split_issues(rows, year, seed=1) and a != split_issues(rows, year, seed=2)
    for y in {*year.values()}:
        tot = sum(r for i, r in rows.items() if year[i] == y)
        for name, share in L_SLICES.items():
            got = sum(r for i, r in rows.items() if year[i] == y and a[i] == name)
            assert abs(got / tot - share) < 0.05  # stratified by year, whole issues only


def test_freeze_l_and_select(tmp_path):
    loader = fake_gazette(tmp_path)
    out = freeze_l(loader, seed=1, held_out={norm("ова е DEV реченица")}, log=lambda *_: None)
    side = json.loads((out / "L.json").read_text())
    assert side["removed_gaz_removed"] == 1 and side["kept_rows"] == side["pool_rows"] - 1
    sl = {n: loader.select(None, slice=n) for n in L_SLICES}
    assert sum(len(d) for d in sl.values()) == side["kept_rows"]
    issues = {n: set(d["doc_id"]) for n, d in sl.items()}
    assert not (issues["L_MAIN"] & issues["L_ARMS"]) and not (issues["L_MAIN"] & issues["L_FRESH"])
    assert not (issues["L_ARMS"] & issues["L_FRESH"])  # issue-disjoint
    assert "Ова е dev реченица" not in set(sl["L_MAIN"]["mk"]) | set(sl["L_ARMS"]["mk"]) | set(sl["L_FRESH"]["mk"])
    assert abs(side["slices"]["L_MAIN"]["share"] - 0.68) < 0.06
    assert len(loader.select(None, slice="L_FRESH", max_rows=5)) == 5
    assert loader.frozen_file(slice="L_MAIN") == out / "L_MAIN.arrow"
    assert loader.frozen_file() is None

    ds = loader.load("train")
    a, b = loader.select(ds, subset=50), loader.select(ds, subset=50)
    assert len(a) == 50 and a["mk"] == b["mk"]  # fixed per seed
    assert loader.select(ds, subset=50, seed=2)["mk"] != a["mk"]


def test_select_needs_freeze_l(tmp_path):
    with pytest.raises(FileNotFoundError, match="freeze L"):
        GazetteLoader(cache_dir=str(tmp_path)).select(None, slice="L_MAIN")


def test_tg20_mixture_interleaves_with_replay_budget(tmp_path, monkeypatch):
    gaz = fake_gazette(tmp_path)
    freeze_l(gaz, seed=1, held_out=set(), log=lambda *_: None)
    opus_loader = fake_opus_cache(tmp_path, monkeypatch)
    freeze_g(opus_loader, seed=1, scorer=FakeScorer(), held_out=set(), log=lambda *_: None)
    loaders = {"gazette": lambda **kw: GazetteLoader(cache_dir=str(tmp_path)),
               "opus": lambda **kw: type(opus_loader)(cache_dir=str(tmp_path))}
    monkeypatch.setattr(mixture, "get_loader", lambda name: loaders[name])
    cfg = load_config(CONFIGS / "TG-20.yaml")
    l_main, g_replay = cfg.data.mixture
    assert l_main.name == "L_MAIN" and l_main.select == {"slice": "L_MAIN"}
    assert g_replay.directions == "frozen" and g_replay.select == {"tag": "G_REPLAY"}
    g_tokens = sum(len(f"{c['prompt']}{c['completion']}".split()) + 1 for c in
                   mixture.entry_examples(dataclasses.replace(g_replay, tokens_m=None), FakeProcessor(), 2048)[0])
    small = dataclasses.replace(g_replay, tokens_m=g_tokens / 2 / 1e6)
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, mixture=[l_main, small]))

    ds, man = mixture.build_train_dataset(cfg, FakeProcessor())
    ds2, _ = mixture.build_train_dataset(cfg, FakeProcessor())
    assert ds["completion"] == ds2["completion"]  # deterministic per seed
    e_l, e_g = man["entries"]
    assert e_l["examples"] == 2 * e_l["records"]  # L_MAIN both directions
    assert e_l["records"] < 0.8 * len(GazetteLoader(cache_dir=str(tmp_path)).load("train"))  # a slice, not all
    assert e_g["tokens"] <= small.tokens_m * 1e6 and e_g["budget"]["seed"] == cfg.seed
    assert len(ds) == e_l["examples"] + e_g["examples"]
    assert set(man["token_shares"]) == {"L_MAIN", "G_REPLAY"} and "interleave" in man["order"]
    assert man["entries"][0]["frozen"]["tag"] == "L"
    g_pos = [i for i, c in enumerate(ds["completion"]) if not ("neni" in c or "член" in c or "dev" in c)]
    assert len(g_pos) == e_g["examples"] > 0
    assert min(g_pos) < len(ds) - len(g_pos)  # interleaved, not L_MAIN then G_REPLAY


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
