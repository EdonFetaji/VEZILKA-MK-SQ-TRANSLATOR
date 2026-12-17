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
    published = []
    monkeypatch.setattr(F, "publish_fast", lambda models, sets, out_root, report, api=None: published.append(
        (list(models), list(sets))) or {})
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


# ── results are pushed to HF by every eval script, and pulled from HF by results_report ─────────────────────────────
def test_eval_targets_for_the_three_sft_models(monkeypatch):
    import training_pipeline as tp

    pub, priv = tp.hub.PUBLIC_REPO, tp.hub.PRIVATE_REPO
    assert (pub, priv) == ("EdonFetaji/translategemma-mk-sq", "EdonFetaji/translategemma-mk-sq-private")
    # no pipeline_state.json entries on this machine: the known folders
    assert tp.eval_target("TG-00", {}) == (pub, "TG-00")  # Google's base model: OUR public repo, never google/...
    assert tp.eval_target("TG-10", {}) == (pub, "TG-10")
    assert tp.eval_target("TG-10-CD10", {}) == (pub, "TG-10-CD10")
    assert tp.eval_target("TG-32-s1", {}) == (priv, "TG-32-s1")
    assert tp.eval_target("TG-99", {}) is None
    # pipeline_state.json wins when it has the run
    st = {"runs": {"TG-10": {"repo": "ns/other", "folder": "TG-10-x"}}}
    assert tp.eval_target("TG-10", st) == ("ns/other", "TG-10-x")
    assert tp.eval_target("RL-GRPO-b0.7", {}) == ("EdonFetaji/tg-mk-sq-rl", "RL-GRPO-b0.7")


class FakeApi:
    def __init__(self):
        self.commits, self.created = [], []

    def create_commit(self, repo, operations, repo_type, commit_message):
        self.commits.append((repo, [op.path_in_repo for op in operations]))

    def create_repo(self, repo, repo_type, private, exist_ok):
        self.created.append((repo, private))


def test_publish_fast_routing_folder_and_no_weights(tmp_path, monkeypatch):
    import training_pipeline as tp
    from src.rl import fast_eval as F

    monkeypatch.setattr(tp.hub, "load_state", lambda: {})
    sets = ["GAZ_DEV", "GAZ_TEST_SUB"]
    for m in ("TG-00", "TG-10", "TG-10-CD10", "TG-20", "RL-GRPO"):
        d = tmp_path / m
        d.mkdir()
        for s in sets:
            for dd in F.DIRECTIONS:
                (d / f"hyps.{s}.{dd}.jsonl").write_text("{}\n")
                (d / f"hyps.{s}.{dd}.comet.json").write_text("{}")
        (d / "hyps.FLORES_DEV.mk-sq.jsonl").write_text("{}\n")  # another set list: not part of this upload
        (d / "model.safetensors").write_text("x")  # must never be uploaded
        (d / f"decode-{'-'.join(sets)}.json").write_text("{}")
    report = tmp_path / "report-GAZ_DEV-GAZ_TEST_SUB.json"
    report.write_text("{}")
    api = FakeApi()
    done = F.publish_fast(["TG-20", "TG-00", "TG-10", "TG-10-CD10", "RL-GRPO"], sets, tmp_path, report, api=api)
    pub = tp.hub.PUBLIC_REPO
    assert done["TG-00"] == f"{pub}:TG-00/eval/fast/GAZ_DEV-GAZ_TEST_SUB/"
    assert done["TG-10"] == f"{pub}:TG-10/eval/fast/GAZ_DEV-GAZ_TEST_SUB/"
    assert done["TG-10-CD10"] == f"{pub}:TG-10-CD10/eval/fast/GAZ_DEV-GAZ_TEST_SUB/"
    assert done["TG-20"] == f"{pub}:TG-20/eval/fast/GAZ_DEV-GAZ_TEST_SUB/"  # TG-20's subset decodes (paired Δ)
    assert done["RL-GRPO"] == "EdonFetaji/tg-mk-sq-rl:RL-GRPO/eval/fast/GAZ_DEV-GAZ_TEST_SUB/"
    assert api.created == [("EdonFetaji/tg-mk-sq-rl", True)]  # only the RL repo is (re)created, private
    for repo, paths in api.commits:
        assert all("/eval/fast/GAZ_DEV-GAZ_TEST_SUB/" in p for p in paths)
        assert not any(p.endswith((".safetensors", ".bin", ".pt")) or "FLORES_DEV" in p for p in paths)
        assert {p.rsplit("/", 1)[1] for p in paths} >= {"report.json", "decode.json", "hyps.GAZ_DEV.mk-sq.jsonl",
                                                        "hyps.GAZ_TEST_SUB.sq-mk.comet.json"}
        assert len(paths) == 2 * 2 * 2 + 2  # 2 sets x 2 dirs x (hyps + comet) + decode + report


def test_fast_eval_publishes_unless_no_publish(tmp_path, monkeypatch):
    from src.rl import fast_eval as F

    rows = [{"id": "d0", "mk": "a", "sq": "b"}]
    monkeypatch.setattr(F, "load_sets", lambda fcfg: {s: rows for s in fcfg["sets"]})
    monkeypatch.setenv("RL_OUT_DIR", str(tmp_path))
    for m in ("TG-20", "TG-00"):
        for d in F.DIRECTIONS:
            F.write_jsonl(tmp_path / "fast_eval" / m / f"hyps.GAZ_DEV.{d}.jsonl",
                          [{"i": 0, "id": "d0", "src": "a", "ref": "b", "hyp": "b"}])
    calls = []
    monkeypatch.setattr(F, "publish_fast", lambda models, sets, out_root, report, api=None: calls.append(models) or {})
    assert F.main(["TG-00", "--sets", "GAZ_DEV", "--no-publish"]) == 0 and calls == []
    assert F.main(["TG-00", "--sets", "GAZ_DEV"]) == 0 and calls == [["TG-20", "TG-00"]]


def test_single_model_eval_publishes_like_eval_all(monkeypatch):
    import training_pipeline as tp

    monkeypatch.setattr(tp, "_eval_one", lambda a: 0)
    pubs = []
    monkeypatch.setattr(tp, "publish_eval", lambda rids, publish_selection=True: pubs.append((rids, publish_selection)))
    assert tp.cmd_eval(argparse.Namespace(run="TG-10", no_publish=False)) == 0
    assert pubs == [(("TG-10",), False)]  # eval/final of that model only; never final_selection.json
    assert tp.cmd_eval(argparse.Namespace(run="TG-10", no_publish=True)) == 0 and len(pubs) == 1
    monkeypatch.setattr(tp, "_eval_one", lambda a: 1)
    assert tp.cmd_eval(argparse.Namespace(run="TG-10", no_publish=False)) == 1 and len(pubs) == 1  # failed: no upload


def test_report_pulls_fast_eval_from_the_hub(tmp_path, monkeypatch):
    import training_pipeline as tp
    from src.eval import results_report as R

    monkeypatch.setattr(tp.hub, "load_state", lambda: {})
    monkeypatch.setattr(R, "RESULTS", tmp_path)
    monkeypatch.setattr(R, "ROOT", tmp_path)  # no local runs/ fallback
    hub_files = {}
    for m, v in (("TG-00", 60.0), ("TG-10", 64.0), ("TG-20", 78.0)):
        hub_files[(tp.hub.PUBLIC_REPO, f"{m}/eval/fast/GAZ_DEV-GAZ_TEST_SUB/report.json")] = {
            "_sets": {"GAZ_TEST_SUB": 2000}, m: {"GAZ_TEST_SUB.mk-sq": {"chrf++": v}},
            "TG-20": {"GAZ_TEST_SUB.mk-sq": {"chrf++": 78.0}}}
    asked = []

    def fake_download(repo, path, repo_type):
        asked.append((repo, path))
        if (repo, path) not in hub_files:
            raise FileNotFoundError(path)
        f = tmp_path / ("dl-" + path.replace("/", "_"))
        f.write_text(json.dumps(hub_files[(repo, path)]))
        return str(f)

    fast = R.fetch_fast(download=fake_download)
    assert (tp.hub.PUBLIC_REPO, "TG-10-CD10/eval/fast/GAZ_DEV-GAZ_TEST_SUB/report.json") in asked
    assert fast["TG-00"]["GAZ_TEST_SUB.mk-sq"]["chrf++"] == 60.0 and fast["TG-10"]["GAZ_TEST_SUB.mk-sq"]["chrf++"] == 64.0
    assert "TG-10-CD10" not in fast and (tmp_path / R.FAST).exists()
    assert R.load_fast() == fast
