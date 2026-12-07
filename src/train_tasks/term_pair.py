"""Bare term pairs (V_TERM, TG-32; also W_GEN in TG-36)."""

from __future__ import annotations

from typing import Any

from src.datasets.base import RecordKind
from src.pipeline.registry import register_task
from src.train_tasks.base import LANG_CODE, Direction, split_direction
from src.train_tasks.translation import END_OF_TURN, TranslationTask

#: The TG-32 instruction, a ``str.format`` template with ``{term}`` and optionally ``{src_lang}``,
#: ``{tgt_lang}`` (English language names) and ``{src_code}``, ``{tgt_code}`` (``mk`` / ``sq``).
#: TG-33's ``term_definition.INSTRUCTION`` must be this text plus ``{definition}``, nothing else.
INSTRUCTION: str | None = (  # approved by the user 2026-12-07
    "Translate the following {src_lang} term into {tgt_lang}. Produce only the {tgt_lang} term, "
    "without any additional explanations or commentary.\n\n{src_lang} term: {term}"
)

#: The user turn + generation prompt exactly as TranslateGemma's template renders them (after its <bos>).
TURN = "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n"

#: Values of ``{src_lang}`` / ``{tgt_lang}``.
LANG_NAME = {"mk": "Macedonian", "sq": "Albanian"}


@register_task("term_pair")
class TermPairTask(TranslationTask):
    """Input: source term inside the user's instruction (``INSTRUCTION``), as one user turn rendered by
    the processor's chat template. Output: target term + ``<end_of_turn>`` (loss on it only).

    Example (mk-sq): ``застареност`` → ``parashkrim``.
    Each entry is shown ``repeats`` times per direction (3 in the plan), set in the config.
    """

    accepts = RecordKind.LEXICAL
    required_fields: tuple[str, ...] = ("term",)

    def template(self) -> str | None:
        return INSTRUCTION

    def fields(self, record: dict[str, Any], direction: Direction) -> dict[str, str]:
        src, tgt = split_direction(direction)
        return {"term": record[f"{src}_term"], "src_lang": LANG_NAME[src], "tgt_lang": LANG_NAME[tgt],
                "src_code": LANG_CODE[src], "tgt_code": LANG_CODE[tgt]}

    def instruction(self, record: dict[str, Any], direction: Direction) -> str:
        text = self.template()
        if text is None:
            raise ValueError(f"{type(self).__module__}.INSTRUCTION is not set: the user writes the exact "
                             "instruction text for this task")
        missing = [f for f in self.required_fields if "{" + f + "}" not in text]
        if missing:
            raise ValueError(f"{type(self).__module__}.INSTRUCTION lacks {missing}")
        return text.format(**self.fields(record, direction))

    def format(self, record: dict[str, Any], direction: Direction) -> dict[str, Any]:
        """TranslateGemma's chat template only takes its structured translation turn (a plain-string user
        turn raises), and the model card says custom prompts are built by hand. So the instruction is
        wrapped in exactly the turn markup the native template renders (``TURN``), BOS left to the tokenizer."""
        tgt = split_direction(direction)[1]
        return {"prompt": TURN.format(self.instruction(record, direction)),
                "completion": record[f"{tgt}_term"] + END_OF_TURN}
