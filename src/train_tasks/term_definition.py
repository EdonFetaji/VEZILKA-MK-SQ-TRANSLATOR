"""Term + source-language definition → target term (V_DEF_CTX, TG-33, the central test)."""

from __future__ import annotations

from typing import Any

from src.pipeline.registry import register_task
from src.train_tasks.base import Direction
from src.train_tasks.term_pair import TermPairTask

#: The TG-33 instruction: ``term_pair.INSTRUCTION`` with ``{definition}`` added and nothing else changed
#: (same fields otherwise: ``{term}``, ``{src_lang}``, ``{tgt_lang}``, ``{src_code}``, ``{tgt_code}``).
INSTRUCTION: str | None = (  # approved by the user 2026-12-07: TG-32's text + one definition line
    "Translate the following {src_lang} term into {tgt_lang}. Produce only the {tgt_lang} term, "
    "without any additional explanations or commentary.\n\n{src_lang} term: {term}"
    "\n{src_lang} definition: {definition}"
)


@register_task("term_definition")
class TermDefinitionTask(TermPairTask):
    """Input: source term plus its definition in the *source* language. Output: the target term only.

    Everything except the definition must match ``term_pair``: same instruction wording, entries
    and repeats. That is the fairness condition the TG-33 vs TG-32 comparison rests on. Every entry
    has a definition; an empty one is a data error and stops the build.
    """

    required_fields = ("term", "definition")

    def template(self) -> str | None:
        return INSTRUCTION

    def definition_for(self, record: dict[str, Any], direction: Direction) -> str:
        """The definition shown in the prompt. ``shuffled_definition`` overrides this."""
        src = direction.split("-")[0]
        return record[f"{src}_def"]

    def fields(self, record: dict[str, Any], direction: Direction) -> dict[str, str]:
        definition = self.definition_for(record, direction)
        if not str(definition).strip():
            raise ValueError(f"{record.get('entry_id', '?')}: empty {direction.split('-')[0]} definition")
        return {**super().fields(record, direction), "definition": definition}
