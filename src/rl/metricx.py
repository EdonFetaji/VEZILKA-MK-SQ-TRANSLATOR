"""MetricX-24 (QE mode, source + candidate, no reference) on the training GPU. Lower is better (0-25).

MetricX-24 checkpoints are mT5 encoder-decoders whose score is read from one logit of the first decoding step
(google-research/metricx, ``models.MT5ForRegression``): ``lm_logits[:, 0, 250089]``, clamped to [0, 25].
The input is ``"source: {src} candidate: {hyp}"`` with the trailing EOS removed, as in metricx24's predict.py.
``src/rl/scripts/preflight.py --metricx`` checks the wiring on the Spark (a correct translation must score
lower than a garbled one).
"""

from __future__ import annotations

from collections.abc import Sequence

SCORE_TOKEN = 250089


class MetricXScorer:
    def __init__(self, model: str = "google/metricx-24-hybrid-xl-v2p6", tokenizer: str = "google/mt5-xl",
                 batch_size: int = 16, max_input_tokens: int = 1536, device: str | None = None) -> None:
        import torch
        from transformers import AutoTokenizer, MT5ForConditionalGeneration

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = MT5ForConditionalGeneration.from_pretrained(model, dtype=dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.max_input_tokens = max_input_tokens

    def score(self, sources: Sequence[str], hyps: Sequence[str]) -> list[float]:
        import torch

        out: list[float] = []
        for b in range(0, len(hyps), self.batch_size):
            texts = [f"source: {s} candidate: {h}" for s, h in zip(sources[b:b + self.batch_size],
                                                                   hyps[b:b + self.batch_size], strict=True)]
            enc = self.tok(texts, max_length=self.max_input_tokens, truncation=True, padding=False)
            ids = [x[:-1] if x and x[-1] == self.tok.eos_token_id else x for x in enc["input_ids"]]
            width = max(len(x) for x in ids)
            pad = self.tok.pad_token_id
            input_ids = torch.tensor([x + [pad] * (width - len(x)) for x in ids], device=self.device)
            mask = (torch.arange(width, device=self.device)[None, :]
                    < torch.tensor([len(x) for x in ids], device=self.device)[:, None]).long()
            dec = torch.zeros((len(ids), 1), dtype=torch.long, device=self.device)
            with torch.inference_mode():
                logits = self.model(input_ids=input_ids, attention_mask=mask, decoder_input_ids=dec).logits
            out.extend(torch.clamp(logits[:, 0, SCORE_TOKEN].float(), 0, 25).tolist())
        return out
