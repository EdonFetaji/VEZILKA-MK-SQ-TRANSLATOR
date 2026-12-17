"""LLM error-marker prompt, QE mode (no reference). Source of truth: research_plan/rl_notes/judge_prompt.md (r2).

The few-shot examples are marked NATIVE-CHECK there: a native speaker should confirm them before the run.
``PROMPT_VERSION`` is part of the judge cache key: bump it whenever the text below changes.
"""

from __future__ import annotations

from typing import Any

PROMPT_VERSION = "r2-2026-12-16"
LANG_NAME = {"mk": "Macedonian", "sq": "Albanian"}

SYSTEM = """You are an expert {src_lang}–{tgt_lang} translation reviewer. You annotate translation errors in MQM style.
You see only the source and the translation (no reference).

Mark only real errors. A correct translation gets an empty list. Do not mark acceptable alternative wordings, word-order choices or style preferences.

Categories:
- accuracy: meaning changed, mistranslated, or left untranslated
- omission: source content missing from the translation (use "span": "")
- addition: content not present in the source
- terminology: wrong term for the domain, or a non-standard name for an institution or law
- grammar: agreement, case, clitic, verb form or article errors
- fluency: unnatural or calqued phrasing that a native speaker would not write
- punctuation: punctuation, quotation marks, capitalisation
- number: a wrong number, date, amount, article/paragraph reference or unit

Severity:
- major: meaning is wrong or missing, or a reader would be misled or confused
- minor: meaning is preserved but the text is flawed

Rules:
- "span" must be copied EXACTLY from the translation: the shortest substring that contains the error. For omission, use "".
- In {tgt_lang} output, words borrowed from Serbian or Bulgarian (for Macedonian) or from another language (for Albanian) are errors: grammar or terminology, minor. If the whole translation is in the wrong language or untranslated, report one accuracy/major error whose span is the whole translation.
- Report at most 6 errors, the most severe first.
- Output JSON only, matching the schema. No explanations, no reasoning, no text outside the JSON.
{domain_rules}"""

LEGAL_RULES = """Legal text (Official Gazette):
- A wrong or missing number, date, amount, article/paragraph/item reference, law title or institution name is MAJOR (category number or terminology).
- Formal legal register is correct. Do NOT mark it as fluency: long sentences, passive voice, nominal style and fixed formulas ("влегува во сила", "hyn në fuqi") are expected.
- Mark a term only if it is not the established legal term in {tgt_lang}."""

USER = """{src_lang} source:
{source}

{tgt_lang} translation:
{translation}"""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "errors": {
            "type": "array",
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "span": {"type": "string"},
                    "category": {"type": "string", "enum": ["accuracy", "omission", "addition", "terminology",
                                                            "grammar", "fluency", "punctuation", "number"]},
                    "severity": {"type": "string", "enum": ["major", "minor"]},
                },
                "required": ["span", "category", "severity"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["errors"],
    "additionalProperties": False,
}

#: (direction, domain, source, translation, output JSON). NATIVE-CHECK all four (judge_prompt.md §4).
FEW_SHOT = [
    ("mk-sq", "legal",
     "Овој закон влегува во сила осмиот ден од денот на објавувањето во „Службен весник на Република Северна Македонија“.",
     'Ky ligj hyn në fuqi ditën e pestë nga dita e botimit në "Gazetën Zyrtare të Republikës së Maqedonisë së Veriut".',
     '{"errors":[{"span":"ditën e pestë","category":"number","severity":"major"}]}'),
    ("mk-sq", "general",
     "Утре ќе врне дожд во поголемиот дел од земјата.",
     "Nesër do të bjerë shi në pjesën më të madhe të vendit.",
     '{"errors":[]}'),
    ("sq-mk", "legal",
     "Ministria e Drejtësisë dhe Ministria e Financave e zbatojnë këtë vendim.",
     "Министерството за правда го спроведува оваа одлука.",
     '{"errors":[{"span":"","category":"omission","severity":"major"},'
     '{"span":"го","category":"grammar","severity":"minor"}]}'),
    ("sq-mk", "general",
     "Fëmijët luanin në park gjithë pasditen.",
     "Децата играа во паркот цело попладне.",
     '{"errors":[]}'),
]


def build_messages(direction: str, domain: str, source: str, translation: str) -> list[dict[str, str]]:
    """System prompt + few-shot turns (fixed prefix per direction/domain, for prefix caching) + the user turn."""
    src, tgt = direction.split("-")
    names = {"src_lang": LANG_NAME[src], "tgt_lang": LANG_NAME[tgt]}
    rules = LEGAL_RULES.format(**names) if domain == "legal" else ""
    msgs = [{"role": "system", "content": SYSTEM.format(domain_rules=rules, **names)}]
    for d, dom, s, t, out in FEW_SHOT:
        if d != direction or (dom == "legal" and domain != "legal"):
            continue
        msgs.append({"role": "user", "content": USER.format(source=s, translation=t, **names)})
        msgs.append({"role": "assistant", "content": out})
    msgs.append({"role": "user", "content": USER.format(source=source, translation=translation, **names)})
    return msgs
