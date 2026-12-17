"""Gazette eval for TG-00 / TG-10 / TG-10-CD10: pushed-weights fallback (eval), fast_eval model ids + --sets + CIs,
and the report's fast-eval section."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import pytest


def test_pushed_model_dir_uses_state_commit_and_folder(tmp_path, monkeypatch):
    import training_pipeline as tp

    calls = {}

    def fake_download(repo, repo_type, revision, allow_patterns):
        calls.update(repo=repo, revision=revision, allow=allow_patterns)
        d = tmp_path / "snap" / "TG-10" / "model"
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}")
        return str(tmp_path / "snap")

    monkeypatch.setattr(tp.hub, "load_state", lambda: {"runs": {"TG-10": {
        "repo": "ns/repo", "folder": "TG-10", "commit": "abc123", "weights_pushed": True}}})
    assert tp.pushed_model_dir("TG-10", download=fake_download) == tmp_path / "snap" / "TG-10" / "model"
    assert calls == {"repo": "ns/repo", "revision": "abc123", "allow": ["TG-10/model/*"]}
    monkeypatch.setattr(tp.hub, "load_state", lambda: {"runs": {"TG-10": {"weights_pushed": False}}})
    assert tp.pushed_model_dir("TG-10", download=fake_download) is None
    monkeypatch.setattr(tp.hub, "load_state", lambda: {})  # no state on this machine: public repo at main
    tp.pushed_model_dir("TG-10-CD10", download=fake_download)
    assert calls["repo"] == tp.hub.PUBLIC_REPO and calls["revision"] is None


def test_evaluate_falls_back_to_pushed_weights(tmp_path, monkeypatch):
    import training_pipeline as tp

    cfg = SimpleNamespace(run_id="TG-10")
    monkeypatch.setattr(tp.hub, "run_dir", lambda c: tmp_path / "runs" / "TG-10")  # no local model/
    pushed = tmp_path / "snap" / "TG-10" / "model"
    monkeypatch.setattr(tp, "pushed_model_dir", lambda rid: pushed)
    seen = {}
    monkeypatch.setattr(tp, "evaluate_model", lambda rid, model, rev, out, sets, *a, **k: seen.update(model=model, out=out))
    monkeypatch.setattr(tp.tracking, "log_eval", lambda *a, **k: False)
    tp.evaluate(cfg)
    assert seen["model"] == str(pushed) and seen["out"] == tmp_path / "runs" / "TG-10" / "eval" / "final"
    monkeypatch.setattr(tp, "pushed_model_dir", lambda rid: None)
    assert tp.evaluate(cfg) is None


def test_fast_eval_model_ids(tmp_path, monkeypatch):
    from src.rl import config as C
    from src.rl import fast_eval as F

    cfg = C.load()
    path, rev = F.model_path(cfg, "TG-00")
    assert path == "google/translategemma-12b-it" and rev == cfg["policy"]["processor_revision"]
    monkeypatch.setattr(F.C, "REPO_ROOT", tmp_path)
    local = tmp_path / "runs" / "TG-10" / "model"
    local.mkdir(parents=True)
    (local / "config.json").write_text("{}")
    assert F.model_path(cfg, "TG-10") == (str(local), None)
    import training_pipeline as tp

    monkeypatch.setattr(tp, "pushed_model_dir", lambda rid: tmp_path / "snap" / rid / "model")
    assert F.model_path(cfg, "TG-10-CD10") == (str(tmp_path / "snap" / "TG-10-CD10" / "model"), None)
    monkeypatch.setattr(tp, "pushed_model_dir", lambda rid: None)
    with pytest.raises(SystemExit):
        F.model_path(cfg, "TG-10-CD10")


def test_fast_eval_sets_flag_children_and_named_report(tmp_path, monkeypatch):
    from src.rl import fast_eval as F

    rows = [{"id": f"d{i // 2}", "mk": "a", "sq": "b"} for i in range(6)]
    seen_sets = {}

    def fake_load_sets(fcfg):
        seen_sets["sets"] = list(fcfg["sets"])
        return {s: rows for s in fcfg["sets"]}

    monkeypatch.setattr(F, "load_sets", fake_load_sets)
    monkeypatch.setenv("RL_OUT_DIR", str(tmp_path))
    spawned = []

    def fake_run(cmd, check=False):
        spawned.append(cmd)
        m = cmd[cmd.index("src.rl.fast_eval") + 1]
        for s in ("GAZ_DEV", "GAZ_TEST_SUB"):
            for d in F.DIRECTIONS:
                F.write_jsonl(tmp_path / "fast_eval" / m / f"hyps.{s}.{d}.jsonl",
                              [{"i": i, "id": r["id"], "src": "a", "ref": "Ky ligj hyn në fuqi.",
                                "hyp": "Ky ligj hyn në fuqi." if m == "TG-20" else "Ligji fillon."} for i, r in enumerate(rows)])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(F.subprocess, "run", fake_run)
    assert F.main(["TG-00", "TG-10", "TG-10-CD10", "--sets", "GAZ_DEV", "GAZ_TEST_SUB"]) == 0
    assert seen_sets["sets"] == ["GAZ_DEV", "GAZ_TEST_SUB"]
    assert [c[c.index("src.rl.fast_eval") + 1] for c in spawned] == ["TG-20", "TG-00", "TG-10", "TG-10-CD10"]
    assert all(c[c.index("--sets") + 1:c.index("--sets") + 3] == ["GAZ_DEV", "GAZ_TEST_SUB"] for c in spawned)
    rep = json.loads((tmp_path / "fast_eval" / "report-GAZ_DEV-GAZ_TEST_SUB.json").read_text())
    e = rep["TG-00"]["GAZ_TEST_SUB.mk-sq"]
    assert e["chrf++_ci95"][0] <= e["chrf++"] <= e["chrf++_ci95"][1]
    assert e["vs_TG-20"]["chrf++"]["delta"] < 0 and "vs_TG-20" not in rep["TG-20"]["GAZ_TEST_SUB.mk-sq"]


def test_report_fast_section(tmp_path):
    from src.eval import results_report as R

    def entry(v):
        return {"chrf++": v, "chrf++_ci95": [v - 1, v + 1], "bleu": v - 20, "comet22": 0.8,
                "comet22_ci95": [0.79, 0.81]}

    fast = {"_sets": {"GAZ_DEV": 1000, "GAZ_TEST_SUB": 2010}}
    for m, v in (("TG-00", 60.0), ("TG-10", 64.0), ("TG-10-CD10", 63.5), ("TG-20", 78.0)):
        fast[m] = {f"{s}.{d}": entry(v + (8 if d == "sq-mk" else 0)) for s in ("GAZ_DEV", "GAZ_TEST_SUB")
                   for d in R.DIRS}
    fast["TG-00"]["GAZ_TEST_SUB.mk-sq"]["vs_TG-20"] = {"chrf++": {"delta": -18.0, "ci95": [-19.0, -17.0], "beyond": -1}}
    html = R.fast_section(fast)
    assert "TG-20 is +18.0 / +18.0 chrF++" in html and "TG-00 (base)" in html and "-18.00 [-19.00, -17.00]" in html
    assert "not the full-GAZ_TEST numbers" in html
