# LLM error-marker prompt (AutoMQM-style, QE mode) for the RL run

r2, 2026-12-16. Judges: Gemma 4 27B and Qwen 27B, both remote. No reference is shown to the judge.
Basis: GEMBA-MQM (arXiv 2310.13988), TranslateGemma's AutoMQM reward, and Ramos et al. 2024 (arXiv 2411.05986, milder severity maps).
**The few-shot examples are marked ⚠NATIVE-CHECK:** a native speaker should confirm them before the run.

---

## 1. Prompt template

Placeholders: `{src_lang}` / `{tgt_lang}` ∈ {Macedonian, Albanian}; `{domain}` ∈ {legal, general}; `{source}`; `{translation}`.

### System
```
You are an expert {src_lang}–{tgt_lang} translation reviewer. You annotate translation errors in MQM style.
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
{domain_rules}
```

`{domain_rules}` when domain = legal:
```
Legal text (Official Gazette):
- A wrong or missing number, date, amount, article/paragraph/item reference, law title or institution name is MAJOR (category number or terminology).
- Formal legal register is correct. Do NOT mark it as fluency: long sentences, passive voice, nominal style and fixed formulas ("влегува во сила", "hyn në fuqi") are expected.
- Mark a term only if it is not the established legal term in {tgt_lang}.
```
When domain = general: an empty string.

### User
```
{src_lang} source:
{source}

{tgt_lang} translation:
{translation}
```

Few-shot examples (§4) go in as prior user/assistant turns, using the same user template, with the JSON as the assistant turn.

## 2. Output schema (strict)

```json
{
  "type": "object",
  "properties": {
    "errors": {
      "type": "array",
      "maxItems": 6,
      "items": {
        "type": "object",
        "properties": {
          "span":     {"type": "string"},
          "category": {"type": "string", "enum": ["accuracy","omission","addition","terminology","grammar","fluency","punctuation","number"]},
          "severity": {"type": "string", "enum": ["major","minor"]}
        },
        "required": ["span","category","severity"],
        "additionalProperties": false
      }
    }
  },
  "required": ["errors"],
  "additionalProperties": false
}
```
A perfect translation gives `{"errors": []}`. Pass the schema as guided/structured decoding (vLLM `guided_json`, or `response_format: {"type":"json_schema",...}`) so parsing cannot fail.

## 3. Severity → penalty map, and how the two judges are combined

| Error | Penalty |
|---|---|
| major (any category) | **4** |
| minor (any category, except punctuation) | **1** |
| minor punctuation | **0.25** |
| omission (span "") | same as its severity, applied **sentence-level** to every token |

- Rationale: a 4 : 1 : 0.25 ratio is milder than MQM's 25/5/1/0.1. In zero-shot mk/sq, the judges' severity calls are noisy, and a mislabelled "major" shouldn't swamp the chrF and MetricX signal. Ramos et al. found milder custom maps more effective than raw MQM.
- **Token-level application:** split each error's penalty evenly over the policy tokens that overlap its span (span → char offsets → tokens), so long spans don't weigh more than short ones. Omissions are spread over all tokens.
- **Cap:** the total penalty per sentence is ≤ 12, the same cap the sentence-level variant uses.
- **Span validation:** first try an exact substring match, then a whitespace- and case-normalised match. If both fail, drop the error and count a span-miss; log the span-miss rate per judge. If a span occurs more than once, use its first occurrence.
- **Two-judge agreement** (from the plan):
  - Keep an error only if both judges mark spans whose characters overlap by ≥ 50%. Use the milder of the two severities, and the overlapping region as the span.
  - Omission counts only if both judges report one.
  - Whole-translation accuracy/major errors count only if both report them. Normally the gates have already caught these.
- **Failed calls** (timeout or invalid JSON despite guided decoding): use the group-mean penalty, as in the plan.

## 4. Few-shot examples (⚠NATIVE-CHECK all four)

Use 2 per direction: one with errors and one clean. The clean example teaches the judge to return `[]` and limits over-flagging.

**mk→sq, legal (error)**
- src: `Овој закон влегува во сила осмиот ден од денот на објавувањето во „Службен весник на Република Северна Македонија“.`
- mt: `Ky ligj hyn në fuqi ditën e pestë nga dita e botimit në "Gazetën Zyrtare të Republikës së Maqedonisë së Veriut".`
- out: `{"errors":[{"span":"ditën e pestë","category":"number","severity":"major"}]}`

**mk→sq, general (clean)**
- src: `Утре ќе врне дожд во поголемиот дел од земјата.`
- mt: `Nesër do të bjerë shi në pjesën më të madhe të vendit.`
- out: `{"errors":[]}`

**sq→mk, legal (omission + grammar)**
- src: `Ministria e Drejtësisë dhe Ministria e Financave e zbatojnë këtë vendim.`
- mt: `Министерството за правда го спроведува оваа одлука.`
- out: `{"errors":[{"span":"","category":"omission","severity":"major"},{"span":"го","category":"grammar","severity":"minor"}]}`
  - The omission is "Ministry of Finance". "го" should be "ја", the feminine clitic for одлука.

**sq→mk, general (clean)**
- src: `Fëmijët luanin në park gjithë pasditen.`
- mt: `Децата играа во паркот цело попладне.`
- out: `{"errors":[]}`

Use the legal example only when `{domain}` = legal. The token cost is about 450–550 prompt tokens with 2 examples [U].

## 5. Decoding and cost rules

- Temperature 0 (greedy), `max_tokens` 200: 6 errors in compact JSON fit in about 150 tokens.
- **Reasoning OFF.** Qwen3-family: set `enable_thinking=False` in the chat template, or add `/no_think`. Gemma: no thinking mode, or disable it if the served version has one [U].
- Guided JSON decoding using the schema in §2. Don't add stop strings that could cut the JSON short.
- Serve the system prompt and few-shot turns as a fixed prefix so prefix caching is used (vLLM `--enable-prefix-caching`); only the user turn changes.
- Send the 8 samples of a group as concurrent requests; deduplicate identical samples before calling.
- Skip the judge call for samples that already failed a gate (they get the minimum reward).

## 6. Before the run (fast check, ≈1 hour)

- Run both judges on the damaged-reference set (plan §4.3), at least the number, omission, wrong-language and sr/bg-word cases, plus 50 clean human references per direction.
- Measure per judge: the false-positive rate on clean references (target: most return `[]`), the hit rate on damaged spans, and the span-miss rate.
- If a judge flags most clean Gazette references as fluency errors, tighten the legal register rule or drop the fluency category for legal text.
