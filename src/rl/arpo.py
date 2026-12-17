"""ARPO baseline (X-ALMA, arXiv 2410.03115) as a small subclass of TRL 1.19's ``trl.experimental`` CPOTrainer.

    python -m src.rl.arpo [--config ...] [--max-steps N]

Loss (paper form, Eq. 3/6), per pair (chosen y_w, rejected y_l), with sequence log-probs logp(y|x):

    z   = | logp(y_w|x)/|y_w| - logp(y_l|x)/|y_l| |          (length-normalised; computed on detached log-probs)
    tau = clamp(exp(eta * z) - 1, 0, 1)                      (eta = 1.5; detached)
    L   = -log sigmoid(beta * (logp(y_w|x) - tau * logp(y_l|x)))  +  cpo_alpha * NLL(y_w)

NLL is CPOTrainer's mean token cross-entropy on the chosen translation. ``loss: cpo`` sets tau = 1 (plain CPO).

Note: X-ALMA's released code (fe1ixxu/ALMA utils/cpo_trainer.py) differs from the paper: it uses
``tau = min(0.9 * exp(0.4 * z) - 1, 1)`` with no lower clamp (tau = -0.1 at z = 0) and does not detach tau.
We follow the paper (team decision 2026-12-16).
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import torch
import torch.nn.functional as F

from src.rl import config as C


def arpo_tau(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor, chosen_len: torch.Tensor,
             rejected_len: torch.Tensor, eta: float = 1.5) -> torch.Tensor:
    """tau = clamp(exp(eta * |lp_w/|w| - lp_l/|l||) - 1, 0, 1), detached."""
    z = (chosen_logps.detach() / chosen_len.clamp(min=1) - rejected_logps.detach() / rejected_len.clamp(min=1)).abs()
    return torch.clamp(torch.exp(eta * z) - 1.0, 0.0, 1.0).detach()


def arpo_losses(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor, tau: torch.Tensor,
                beta: float) -> torch.Tensor:
    """-log sigmoid(beta * (lp_w - tau * lp_l)), per pair."""
    return -F.logsigmoid(beta * (chosen_logps - tau * rejected_logps))


def _trainer_class():
    from trl.experimental.cpo import CPOTrainer

    class ARPOTrainer(CPOTrainer):
        """CPOTrainer with the adaptive rejection weight tau (``arpo_mode='arpo'``) or tau = 1 (``'cpo'``)."""

        def __init__(self, *args: Any, arpo_mode: str = "arpo", eta: float = 1.5, **kw: Any) -> None:
            if arpo_mode not in ("arpo", "cpo"):
                raise ValueError(f"arpo_mode {arpo_mode!r} not in ('arpo', 'cpo')")
            super().__init__(*args, **kw)
            self.arpo_mode, self.eta = arpo_mode, eta
            self._token_counts: torch.Tensor | None = None
            self._tau_log: list[float] = []

        def concatenated_forward(self, model, batch):
            cb = self.concatenated_inputs(batch, is_encoder_decoder=self.is_encoder_decoder,
                                          padding_value=self.pad_token_id, device=self.accelerator.device)
            labels = cb["concatenated_labels"]
            lab = labels if self.is_encoder_decoder else labels[:, 1:]  # get_batch_logps shifts the same way
            self._token_counts = (lab != -100).sum(-1).float()
            return super().concatenated_forward(model, batch)

        def cpo_loss(self, policy_chosen_logps, policy_rejected_logps):
            n = len(policy_chosen_logps)
            if self.arpo_mode == "cpo" or self._token_counts is None:
                tau = torch.ones_like(policy_chosen_logps)
            else:
                cnt = self._token_counts.to(policy_chosen_logps.device)
                tau = arpo_tau(policy_chosen_logps, policy_rejected_logps, cnt[:n], cnt[n:], self.eta)
            self._tau_log.append(float(tau.mean()))
            losses = arpo_losses(policy_chosen_logps, policy_rejected_logps, tau, self.beta)
            return losses, self.beta * policy_chosen_logps.detach(), self.beta * policy_rejected_logps.detach()

        def log(self, logs: dict[str, float], *args: Any, **kw: Any) -> None:
            if self._tau_log:
                logs["arpo/tau_mean"] = sum(self._tau_log) / len(self._tau_log)
                self._tau_log = []
            super().log(logs, *args, **kw)

    return ARPOTrainer


def pairs_dataset(processor, rows: list[dict[str, Any]]):
    """prompt (TranslateGemma's native prompt) / chosen / rejected (+ <end_of_turn>, as the SFT targets)."""
    import datasets
    from src.rl.common import render_prompts
    from src.train_tasks.translation import END_OF_TURN

    prompts = render_prompts(processor, rows)
    return datasets.Dataset.from_dict({
        "prompt": prompts,
        "chosen": [r["chosen"] + END_OF_TURN for r in rows],
        "rejected": [r["rejected"] + END_OF_TURN for r in rows],
    })


def lora_config(lcfg: dict[str, Any]):
    from peft import LoraConfig

    return LoraConfig(r=int(lcfg["r"]), lora_alpha=int(lcfg["alpha"]), lora_dropout=float(lcfg["dropout"]),
                      target_modules=lcfg["target_modules"], task_type="CAUSAL_LM", bias="none")


def train(cfg: dict[str, Any], model=None, processor=None, rows: list[dict[str, Any]] | None = None,
          max_steps: int | None = None, output_dir: str | None = None, **cfg_kw: Any):
    """Train ARPO; returns the trainer (adapter saved to ``<out>/<run_id>/adapter``)."""
    from trl.experimental.cpo import CPOConfig

    from src.rl.common import load_policy, load_processor
    from src.rl.data import read_jsonl

    a = cfg["arpo"]
    out = output_dir or str(C.out_dir(cfg) / a["run_id"])
    processor = processor or load_processor(cfg)
    rows = rows if rows is not None else read_jsonl(C.out_dir(cfg) / "data" / "arpo_pairs.jsonl")
    ds = pairs_dataset(processor, rows)
    model = model or load_policy(cfg)
    steps_per_epoch = math.ceil(len(ds) / (int(a["per_device_batch"]) * int(a["grad_accum"])))
    args = CPOConfig(
        output_dir=out, learning_rate=float(a["learning_rate"]), num_train_epochs=float(a["epochs"]),
        max_steps=max_steps if max_steps else -1, per_device_train_batch_size=int(a["per_device_batch"]),
        gradient_accumulation_steps=int(a["grad_accum"]), beta=float(a["beta"]), cpo_alpha=float(a["cpo_alpha"]),
        loss_type="sigmoid", max_length=int(a["max_length"]),
        max_completion_length=int(a.get("max_completion_length", 320)), lr_scheduler_type="constant_with_warmup",
        warmup_steps=min(20, max(1, steps_per_epoch // 10)), logging_steps=1,
        save_steps=int(cfg_kw.pop("save_steps", 50)), bf16=bool(cfg_kw.pop("bf16", torch.cuda.is_available())),
        gradient_checkpointing=bool(cfg_kw.pop("gradient_checkpointing", torch.cuda.is_available())),
        report_to=cfg_kw.pop("report_to", cfg["grpo"].get("report_to", [])), seed=int(cfg["seed"]),
        remove_unused_columns=False, **cfg_kw)
    from src.rl.common import tokenizer_of

    # CPOTrainer tokenizes text with processing_class: give it the tokenizer, not TranslateGemma's multimodal
    # processor (its __call__ expects images/text kwargs). The chat template was already applied by render_prompts.
    trainer = _trainer_class()(model=model, args=args, train_dataset=ds, processing_class=tokenizer_of(processor),
                               peft_config=lora_config(a["lora"]), arpo_mode=a["loss"], eta=float(a["eta"]))
    trainer.train()
    trainer.save_model(f"{out}/adapter")
    return trainer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ARPO baseline (LoRA r32, one epoch)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = C.load(args.config)
    tr = train(cfg, max_steps=args.max_steps)
    print(json.dumps({"adapter": f"{tr.args.output_dir}/adapter", "steps": tr.state.global_step}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
