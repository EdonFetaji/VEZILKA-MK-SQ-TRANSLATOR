"""ARPO tau / loss on hand-computed values, weight-blend math, RL id resolution for the eval hook, publish allow-list."""

from __future__ import annotations

import argparse
import json
import math

import pytest

torch = pytest.importorskip("torch")

from src.rl.arpo import arpo_losses, arpo_tau


def test_arpo_tau_hand_computed():
    # chosen: logp -10 over 10 tokens (-1.0/token); rejected: -24 over 12 tokens (-2.0/token) -> z = 1.0
    t = arpo_tau(torch.tensor([-10.0]), torch.tensor([-24.0]), torch.tensor([10.0]), torch.tensor([12.0]), eta=1.5)
    assert t.item() == pytest.approx(1.0)  # exp(1.5) - 1 = 3.48 -> clamped to 1
    # z = |-1.0 - (-1.1)| = 0.1 -> exp(0.15) - 1 = 0.161834...
    t = arpo_tau(torch.tensor([-10.0]), torch.tensor([-11.0]), torch.tensor([10.0]), torch.tensor([10.0]))
    assert t.item() == pytest.approx(math.exp(0.15) - 1, rel=1e-5)
    # identical per-token log-probs -> z = 0 -> tau = 0 (paper form; X-ALMA's code would give -0.1)
    t = arpo_tau(torch.tensor([-5.0]), torch.tensor([-10.0]), torch.tensor([5.0]), torch.tensor([10.0]))
    assert t.item() == 0.0


def test_arpo_tau_is_detached_and_loss_values():
    lw = torch.tensor([-10.0], requires_grad=True)
    ll = torch.tensor([-11.0], requires_grad=True)
    tau = arpo_tau(lw, ll, torch.tensor([10.0]), torch.tensor([10.0]))
    assert not tau.requires_grad
    loss = arpo_losses(lw, ll, tau, beta=0.1)
    expected = -math.log(1 / (1 + math.exp(-0.1 * (-10.0 - tau.item() * -11.0))))
    assert loss.item() == pytest.approx(expected, rel=1e-6)
    loss.sum().backward()
    # d/dlw = -beta*(1-sigmoid(x)); d/dll = +beta*tau*(1-sigmoid(x)): tau scales the push on the rejected one
    s = 1 / (1 + math.exp(-0.1 * (-10.0 + tau.item() * 11.0)))
    assert lw.grad.item() == pytest.approx(-0.1 * (1 - s), rel=1e-5)
    assert ll.grad.item() == pytest.approx(0.1 * tau.item() * (1 - s), rel=1e-5)


def test_cpo_mode_equals_plain_cpo_sigmoid():
    lw, ll = torch.tensor([-10.0, -3.0]), torch.tensor([-12.0, -2.0])
    cpo = arpo_losses(lw, ll, torch.ones(2), beta=0.1)
    assert torch.allclose(cpo, -torch.nn.functional.logsigmoid(0.1 * (lw - ll)))


def test_arpo_trainer_class_overrides_cpo():
    pytest.importorskip("trl")
    from src.rl.arpo import _trainer_class

    cls = _trainer_class()
    assert {"cpo_loss", "concatenated_forward"} <= set(vars(cls))


def test_blend_math_and_dirs(tmp_path):
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file, save_file

    from src.rl.blend import blend_dirs, blend_tensors

    a = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    b = torch.tensor([3.0, 6.0], dtype=torch.bfloat16)
    assert blend_tensors(a, b, 0.7).tolist() == pytest.approx([2.4, 4.8], abs=0.02)
    assert blend_tensors(a, b, 0.0).tolist() == [1.0, 2.0] and blend_tensors(a, b, 1.0).tolist() == [3.0, 6.0]
    with pytest.raises(ValueError):
        blend_tensors(a, torch.zeros(3), 0.5)
    base, rl = tmp_path / "base", tmp_path / "rl"
    for d, scale in ((base, 1.0), (rl, 3.0)):
        d.mkdir()
        save_file({"w1": torch.full((2, 2), scale)}, str(d / "model-00001-of-00002.safetensors"))
        save_file({"w2": torch.full((3,), 2 * scale)}, str(d / "model-00002-of-00002.safetensors"))
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
            "w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}))
        (d / "config.json").write_text("{}")
    out = blend_dirs(base, rl, 0.5, tmp_path / "out")
    w1 = load_file(str(out / "model-00001-of-00002.safetensors"))["w1"]
    w2 = load_file(str(out / "model-00002-of-00002.safetensors"))["w2"]
    assert torch.allclose(w1, torch.full((2, 2), 2.0)) and torch.allclose(w2, torch.full((3,), 4.0))
    assert (out / "config.json").exists() and json.loads((out / "blend.json").read_text())["alpha"] == 0.5
    with pytest.raises(ValueError):
        blend_dirs(base, rl, 1.5, tmp_path / "bad")


def test_rl_id_resolution(tmp_path):
    from src.rl.registry import is_rl_id, model_dir

    assert is_rl_id("RL-GRPO") and is_rl_id("RL-GRPO-b0.7") and is_rl_id("RL-ARPO")
    assert not is_rl_id("TG-20") and not is_rl_id("RL-") and not is_rl_id("RL-../x")
    (tmp_path / "RL-GRPO-b0.7" / "model").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        model_dir("RL-GRPO-b0.7", tmp_path)
    (tmp_path / "RL-GRPO-b0.7" / "model" / "config.json").write_text("{}")
    assert model_dir("RL-GRPO-b0.7", tmp_path) == tmp_path / "RL-GRPO-b0.7" / "model"
    with pytest.raises(ValueError):
        model_dir("TG-20", tmp_path)


def test_eval_hook_resolves_rl_ids(tmp_path, monkeypatch):
    """``training_pipeline.py eval RL-...`` decodes the merged RL model into runs/<id>/eval/<point>; eval-all and
    select-best take RL ids with --extra and apply the retention rule to them."""
    import training_pipeline as tp

    rl_root = tmp_path / "rl"
    (rl_root / "RL-GRPO" / "model").mkdir(parents=True)
    (rl_root / "RL-GRPO" / "model" / "config.json").write_text("{}")
    monkeypatch.setenv("RL_OUT_DIR", str(rl_root))
    monkeypatch.setattr(tp.hub, "RUNS_DIR", tmp_path / "runs")
    seen = {}

    def fake_eval_model(rid, model, rev, out, sets, force=False, step=None, redo=False, batch_size=None):
        seen.update(rid=rid, model=model, out=out, sets=sets, batch_size=batch_size)
        return {"ok": True}

    monkeypatch.setattr(tp, "evaluate_model", fake_eval_model)
    ns = argparse.Namespace(run="RL-GRPO", point="final", sets=None, force=True, redo=False, batch_size=64)
    assert tp.cmd_eval(ns) == 0
    assert seen["model"] == str(rl_root / "RL-GRPO" / "model")
    assert seen["out"] == tmp_path / "runs" / "RL-GRPO" / "eval" / "final" and seen["batch_size"] == 64
    assert seen["sets"] == tp.decoded_sets()
    ns.run = "RL-MISSING"
    with pytest.raises(FileNotFoundError):
        tp.cmd_eval(ns)

    calls = {}
    monkeypatch.setattr(tp, "cmd_eval", lambda a: calls.setdefault("evals", []).append(a.run) or 0)
    monkeypatch.setattr(tp, "cmd_select_best", lambda a: calls.__setitem__("extra", a.extra) or 0)
    monkeypatch.setattr(tp, "publish_eval", lambda rids=tp.EVAL_ALL, publish_selection=True: calls.update(
        published=rids, publish_selection=publish_selection))
    args = tp.main.__globals__["argparse"].Namespace(force=False, batch_size=64, no_publish=False,
                                                     extra=["RL-GRPO", "RL-GRPO-b0.7"])
    assert tp.cmd_eval_all(args) == 0
    assert calls["evals"][-2:] == ["RL-GRPO", "RL-GRPO-b0.7"]
    assert calls["extra"] == ["RL-GRPO", "RL-GRPO-b0.7"]
    assert calls["published"][-2:] == ("RL-GRPO", "RL-GRPO-b0.7")
    assert calls["publish_selection"] is False  # RL runs never upload final_selection.json to the public repo


def test_select_best_treats_extras_like_arms(monkeypatch, tmp_path):
    import training_pipeline as tp

    monkeypatch.setattr(tp.hub, "RUNS_DIR", tmp_path)
    for rid in ("TG-20", "RL-GRPO"):
        (tmp_path / rid / "eval" / "final").mkdir(parents=True)
        (tmp_path / rid / "eval" / "final" / "scores.json").write_text("{}")
    got = {}

    def fake_select(dirs, arms, n_boot):
        got.update(dirs=set(dirs), arms=set(arms))
        raise SystemExit(0)

    from src.eval import report

    monkeypatch.setattr(report, "select_best", fake_select)
    with pytest.raises(SystemExit):
        tp.cmd_select_best(argparse.Namespace(extra=["RL-GRPO"]))
    assert got["dirs"] == {"TG-20", "RL-GRPO"} and "RL-GRPO" in got["arms"] and "TG-20" not in got["arms"]


def test_publish_allow_list(tmp_path):
    from src.rl.publish import allowed, collect

    run = tmp_path / "RL-GRPO"
    for rel in ("adapter/adapter_model.safetensors", "adapter/adapter_config.json", "train_report.json",
                "judge_cache.sqlite", ".env", "checkpoint-50/optimizer.pt", "model/model.safetensors",
                "step_stats.jsonl"):
        p = run / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    ev = tmp_path / "eval"
    ev.mkdir()
    (ev / "scores.json").write_text("{}")
    (ev / "partial.GAZ_TEST.sq-mk.jsonl").write_text("{}")
    files = collect(run, ev, with_weights=False)
    assert set(files) == {"adapter/adapter_model.safetensors", "adapter/adapter_config.json", "train_report.json",
                          "eval/final/scores.json"}
    assert "model/model.safetensors" in collect(run, ev, with_weights=True)
    assert not allowed("judge_cache.sqlite", True) and not allowed(".env", True)
    assert not allowed("checkpoint-50/adapter_config.json", True)


def test_select_best_with_extras_writes_rl_selection_not_final(monkeypatch, tmp_path):
    import training_pipeline as tp
    from src.eval import report

    monkeypatch.setattr(tp.hub, "RUNS_DIR", tmp_path)
    (tmp_path / "final_selection.json").write_text('{"keep": true}')
    for rid in ("TG-20", "RL-GRPO"):
        (tmp_path / rid / "eval" / "final").mkdir(parents=True)
        (tmp_path / rid / "eval" / "final" / "scores.json").write_text("{}")
    fake = {"selected": "RL-GRPO", "rule": "r", "ranking": [], "models": {}}
    monkeypatch.setattr(report, "select_best", lambda dirs, arms, n_boot: dict(fake))
    monkeypatch.setattr(report, "flat", lambda s: {})
    assert tp.cmd_select_best(argparse.Namespace(extra=["RL-GRPO"])) == 0
    assert json.loads((tmp_path / "final_selection.json").read_text()) == {"keep": True}
    assert json.loads((tmp_path / "rl_selection.json").read_text())["selected"] == "RL-GRPO"


def test_blend_reports_changed_tensors(tmp_path, capsys):
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from src.rl.blend import blend_dirs

    for d, v in (("base", 1.0), ("rl", 1.0)):
        (tmp_path / d).mkdir()
        save_file({"a": torch.full((2,), v), "b": torch.full((2,), v if d == "base" else 2.0)},
                  str(tmp_path / d / "model.safetensors"))
    out = blend_dirs(tmp_path / "base", tmp_path / "rl", 0.5, tmp_path / "out")
    info = json.loads((out / "blend.json").read_text())
    assert info["tensors"] == 2 and info["tensors_changed_vs_base"] == 1
    assert "1 of 2 tensors differ" in capsys.readouterr().out
