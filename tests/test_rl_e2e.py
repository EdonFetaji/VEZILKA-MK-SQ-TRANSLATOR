"""End-to-end dry run on CPU: a tiny random Gemma3 (built locally, no download), mocked MetricX and judges,
use_vllm=False. 2 GRPO steps and 2 ARPO steps prove the wiring; then a checkpoint adapter is reloaded, merged
into the base, blended, and resolved by the eval hook's RL id.

Skipped with a message if peft is not installed (``uv run --with pytest --with 'peft>=0.17' ...``)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("trl")
pytest.importorskip("peft", reason="peft not installed: run with `uv run --with 'peft>=0.17' pytest ...`")

from src.rl import config as C
from src.rl.judges import JudgeResult

CHAT_TEMPLATE = (
    "{% for m in messages %}<start_of_turn>{{ m['role'] }} "
    "{% if m['content'] is string %}{{ m['content'] }}{% else %}{{ m['content'][0]['text'] }}{% endif %}"
    "<end_of_turn>{% endfor %}{% if add_generation_prompt %}<start_of_turn>model{% endif %}"
)
SPECIALS = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>", "<img>", "<boi>", "<eoi>"]
WORDS_MK = ["закон", "влегува", "во", "сила", "денот", "член", "одлука", "владата", "ден", "осмиот"]
WORDS_SQ = ["ligji", "hyn", "në", "fuqi", "ditën", "neni", "vendimi", "qeveria", "dita", "tetë"]


def make_tiny(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(SPECIALS + ["user", "model", *WORDS_MK, *WORDS_SQ, "5", "."])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>",
                                 unk_token="<unk>", additional_special_tokens=SPECIALS[4:])
    hf.chat_template = CHAT_TEMPLATE
    cfg = Gemma3Config(
        text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                     "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                     "max_position_embeddings": 512, "sliding_window": 64, "pad_token_id": 0, "eos_token_id": [1, 5],
                     "bos_token_id": 2},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
                       "image_size": 28, "patch_size": 14},
        mm_tokens_per_image=4, image_token_index=6, boi_token_index=7, eoi_token_index=8)
    torch.manual_seed(0)
    Gemma3ForConditionalGeneration(cfg).save_pretrained(path)
    hf.save_pretrained(path)


class MockPanel:
    names = ["gemma", "qwen"]

    def __init__(self):
        self.calls = 0

    def run(self, items):
        self.calls += len(items)
        res = [JudgeResult(True, [{"span": it.translation.split()[0], "category": "grammar", "severity": "minor"}]
                           if len(it.translation.split()) > 3 else []) for it in items]
        return {"gemma": res, "qwen": list(res)}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    p = tmp_path_factory.mktemp("tiny-gemma3")
    make_tiny(p)
    return p


def make_cfg(tiny: Path, out: Path) -> dict:
    cfg = C.load(overrides={"out_dir": str(out), "policy.model": str(tiny), "policy.processor": str(tiny),
                            "policy.processor_revision": None, "policy.attn_implementation": "eager"})
    cfg = copy.deepcopy(cfg)
    g = cfg["grpo"]
    g.update(num_generations=4, prompts_per_step=2, per_device_batch=4, max_completion_length=12, save_steps=1,
             use_vllm=False, bf16=False, gradient_checkpointing=False, report_to=[], warmup_steps=1)
    g["lora"]["r"], g["lora"]["alpha"] = 4, 8
    a = cfg["arpo"]
    a.update(per_device_batch=2, grad_accum=1, max_length=64, max_completion_length=24)
    a["lora"]["r"], a["lora"]["alpha"] = 4, 8
    cfg["judges"]["enabled"] = True
    return cfg


ROWS = [{"src": "закон влегува во сила", "ref": "ligji hyn në fuqi", "direction": "mk-sq", "domain": "legal"},
        {"src": "ligji hyn në fuqi ditën", "ref": "закон влегува во сила денот", "direction": "sq-mk",
         "domain": "general"},
        {"src": "член 5 одлука", "ref": "neni 5 vendimi", "direction": "mk-sq", "domain": "legal"},
        {"src": "qeveria vendimi", "ref": "владата одлука", "direction": "sq-mk", "domain": "general"}]


def test_grpo_two_steps_checkpoint_merge_blend_and_eval_hook(tiny, tmp_path, monkeypatch):
    from transformers import AutoModelForImageTextToText

    from src.rl import grpo
    from src.rl.blend import blend_dirs, merge_adapter
    from src.rl.common import load_policy, load_processor, stop_ids
    from src.rl.registry import model_dir
    from src.rl.reward import CombinedReward

    cfg = make_cfg(tiny, tmp_path / "rl")
    proc = load_processor(cfg)
    panel = MockPanel()
    reward = CombinedReward(cfg["reward"], cfg["judges"], num_generations=4, stop_ids=stop_ids(proc),
                            metricx=lambda s, h: [float(len(x) % 7) for x in h], panel=panel)
    out = tmp_path / "rl" / "RL-GRPO"
    trainer, report = grpo.train(cfg, model=load_policy(cfg, dtype="float32"), processor=proc, rows=ROWS * 2,
                                 reward=reward, max_steps=2, output_dir=str(out), alarm=False)
    assert trainer.state.global_step == 2
    assert trainer.args.mask_truncated_completions is False and trainer.args.beta == pytest.approx(1e-3)
    assert trainer.args.num_generations == 4 and trainer.args.lr_scheduler_type == "constant_with_warmup"
    logs = {k for rec in trainer.state.log_history for k in rec}
    assert {"reward/gate_pass_rate", "reward/combined_mean", "kl"} <= logs
    assert any(k.startswith("judge/") for k in logs) or panel.calls == 0
    assert (out / "adapter" / "adapter_config.json").exists()
    assert json.loads((out / "train_report.json").read_text())["steps"] == 2
    ck = out / "checkpoint-2"
    assert (ck / "adapter_config.json").exists() and (ck / "trainer_state.json").exists()
    assert len((out / "step_stats.jsonl").read_text().splitlines()) == 2

    # checkpoint reload + merge into the base + blend + the eval hook's RL id
    merged = merge_adapter(cfg, ck, tmp_path / "rl" / "RL-GRPO" / "model")
    m = AutoModelForImageTextToText.from_pretrained(merged)
    assert m.config.model_type == "gemma3"
    blend_dirs(tiny, merged, 0.7, tmp_path / "rl" / "RL-GRPO-b0.7" / "model")
    monkeypatch.setenv("RL_OUT_DIR", str(tmp_path / "rl"))
    assert model_dir("RL-GRPO-b0.7") == tmp_path / "rl" / "RL-GRPO-b0.7" / "model"
    AutoModelForImageTextToText.from_pretrained(model_dir("RL-GRPO-b0.7"))


def test_grpo_smoke_report(tiny, tmp_path):
    from src.rl import grpo
    from src.rl.common import load_policy, load_processor, stop_ids
    from src.rl.reward import CombinedReward

    cfg = make_cfg(tiny, tmp_path / "rl")
    cfg["judges"]["enabled"] = False
    proc = load_processor(cfg)
    reward = CombinedReward(cfg["reward"], cfg["judges"], num_generations=4, stop_ids=stop_ids(proc),
                            metricx=lambda s, h: [1.0] * len(h))
    _, rep = grpo.train(cfg, model=load_policy(cfg, dtype="float32"), processor=proc, rows=ROWS, reward=reward,
                        max_steps=2, smoke=True, output_dir=str(tmp_path / "smoke"))
    assert rep["steps"] == 2 and rep["PASS"] is True and "kl_last" in rep and "phases_last_s" in rep
    assert (tmp_path / "smoke" / "smoke_report.json").exists()


def test_arpo_two_steps_and_reload(tiny, tmp_path):
    from peft import PeftModel

    from src.rl import arpo
    from src.rl.common import load_policy, load_processor

    cfg = make_cfg(tiny, tmp_path / "rl")
    proc = load_processor(cfg)
    pairs = [{"src": r["src"], "direction": r["direction"], "chosen": r["ref"], "rejected": r["src"]}
             for r in ROWS] * 2
    tr = arpo.train(cfg, model=load_policy(cfg, dtype="float32"), processor=proc, rows=pairs, max_steps=2,
                    output_dir=str(tmp_path / "arpo"), bf16=False, gradient_checkpointing=False, report_to=[])
    assert tr.state.global_step == 2
    assert type(tr).__name__ == "ARPOTrainer" and tr.arpo_mode == "arpo"
    logs = {k for rec in tr.state.log_history for k in rec}
    assert "arpo/tau_mean" in logs and "nll_loss" in logs
    taus = [rec["arpo/tau_mean"] for rec in tr.state.log_history if "arpo/tau_mean" in rec]
    assert all(0.0 <= t <= 1.0 for t in taus)
    PeftModel.from_pretrained(load_policy(cfg, dtype="float32"), str(tmp_path / "arpo" / "adapter"))

    cfg["arpo"]["loss"] = "cpo"
    tr = arpo.train(cfg, model=load_policy(cfg, dtype="float32"), processor=proc, rows=pairs, max_steps=1,
                    output_dir=str(tmp_path / "cpo"), bf16=False, gradient_checkpointing=False, report_to=[])
    assert [rec["arpo/tau_mean"] for rec in tr.state.log_history if "arpo/tau_mean" in rec] == [1.0]


def gemma3_processor(tiny: Path):
    """A real ``Gemma3Processor`` (TranslateGemma's processor class) around the tiny tokenizer: its __call__ treats a
    positional string as an image, which is what broke ARPO before processing_class got the tokenizer."""
    from transformers import AutoTokenizer, Gemma3ImageProcessorPil, Gemma3Processor

    tok = AutoTokenizer.from_pretrained(tiny, extra_special_tokens={"image_token": "<img>", "boi_token": "<boi>",
                                                                    "eoi_token": "<eoi>"})
    return Gemma3Processor(image_processor=Gemma3ImageProcessorPil(), tokenizer=tok, chat_template=CHAT_TEMPLATE)


def test_arpo_with_the_translategemma_processor_class(tiny, tmp_path):
    from src.rl import arpo
    from src.rl.common import load_policy, tokenizer_of

    cfg = make_cfg(tiny, tmp_path / "rl")
    proc = gemma3_processor(tiny)
    assert type(proc).__name__ == "Gemma3Processor"
    with pytest.raises(Exception):  # noqa: B017 (the processor itself cannot tokenize plain text positionally)
        proc("закон влегува")
    pairs = [{"src": r["src"], "direction": r["direction"], "chosen": r["ref"], "rejected": r["src"]} for r in ROWS]
    tr = arpo.train(cfg, model=load_policy(cfg, dtype="float32"), processor=proc, rows=pairs, max_steps=1,
                    output_dir=str(tmp_path / "arpo"), bf16=False, gradient_checkpointing=False, report_to=[])
    assert tr.state.global_step == 1
    assert tr.processing_class is tokenizer_of(proc)  # the tokenizer, not the multimodal processor
    prompt = tr.train_dataset[0]
    assert "prompt_input_ids" in prompt or "prompt" in prompt


def test_hf_generation_uses_the_active_adapter_with_kv_cache_and_ref_disables_it(tiny, tmp_path, monkeypatch):
    """use_vllm: false: completions are sampled from the LoRA policy (adapter on, use_cache on, gradient checkpointing
    off around generate), and the KL reference log-probs are computed with the adapter disabled (= TG-20)."""
    import peft
    import trl.trainer.grpo_trainer as gt

    from src.rl import grpo
    from src.rl.common import load_policy, load_processor, stop_ids
    from src.rl.reward import CombinedReward

    def lora_disabled(model) -> bool:
        flags = [m.disable_adapters for m in model.modules() if hasattr(m, "disable_adapters") and hasattr(m, "lora_A")]
        assert flags, "no LoRA layers found"
        return all(flags)

    seen = {"gen": [], "logps": []}
    cls = peft.PeftModelForCausalLM  # what get_peft_model(task_type="CAUSAL_LM") returns; it overrides generate
    real_generate = cls.generate

    def spy_generate(self, *a, **k):
        gc = k.get("generation_config")
        seen["gen"].append({"adapter_off": lora_disabled(self), "use_cache": getattr(gc, "use_cache", None),
                            "ckpt": getattr(self, "is_activation_checkpointing", getattr(self, "is_gradient_checkpointing", None))})
        return real_generate(self, *a, **k)

    real_logps = gt.GRPOTrainer._get_per_token_logps_and_entropies

    def spy_logps(self, model, *a, **k):
        seen["logps"].append(lora_disabled(self.accelerator.unwrap_model(self.model)))
        return real_logps(self, model, *a, **k)

    monkeypatch.setattr(cls, "generate", spy_generate)
    monkeypatch.setattr(gt.GRPOTrainer, "_get_per_token_logps_and_entropies", spy_logps)
    cfg = make_cfg(tiny, tmp_path / "rl")
    cfg["grpo"]["gradient_checkpointing"] = False
    cfg["judges"]["enabled"] = False
    proc = load_processor(cfg)
    reward = CombinedReward(cfg["reward"], cfg["judges"], num_generations=4, stop_ids=stop_ids(proc),
                            metricx=lambda s, h: [1.0] * len(h))
    tr, _ = grpo.train(cfg, model=load_policy(cfg, dtype="float32"), processor=proc, rows=ROWS, reward=reward,
                       max_steps=1, output_dir=str(tmp_path / "hf"), alarm=False)
    assert tr.args.use_vllm is False and tr.args.beta > 0
    assert seen["gen"] and all(g["adapter_off"] is False for g in seen["gen"])  # sampled from the LoRA policy
    assert all(g["use_cache"] is True for g in seen["gen"])  # KV cache on
    assert all(not g["ckpt"] for g in seen["gen"])  # checkpointing off while generating
    assert True in seen["logps"] and False in seen["logps"]  # a reference pass with the adapter off, a policy pass on
