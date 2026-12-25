"""Validate the LLM judge on planted errors before trusting it in the reward (r2's spec).

    uv run --no-sync python -m src.rl.scripts.judge_validate            # 100 hold-out rows per direction, ~1,000 calls
    uv run --no-sync python -m src.rl.scripts.judge_validate --n 10     # quick run

Rows: the held-out L_FRESH issues (``<out_dir>/data/holdout.jsonl``, never in the RL training data; build it with
``python -m src.rl.data``). Per row and direction the judge sees the clean human reference plus perturbed copies:

* ``number``      a number changed (``12`` -> ``13``; article / paragraph numbers included);
* ``drop_clause`` the longest non-first clause removed (omission);
* ``negation``    a negation added or removed (``не`` / ``nuk``);
* ``slavic``      (-> mk only) 1-3 words swapped for their Serbian / Bulgarian form;
* ``truncate``    (-> sq only) the last 40% of the words cut.

A perturbation that does not apply to a row (no number, nothing to swap) is skipped for that row.
Report: false-flag rate on the clean references (any MAJOR error), catch rate per perturbation (any MAJOR error),
span-hit rate (a located error overlaps the changed words; number / negation / slavic). Calls are sequential (one
request in flight), no cache (fresh verdicts). PASS = clean false-flag <= 20% AND catch >= 80% on drop_clause AND on
negation. Writes ``runs/rl/judge_validate.json`` (summary + every verdict).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from src.rl import config as C

KINDS = ("clean", "number", "drop_clause", "negation", "slavic", "truncate")
MAX_FALSE_FLAG, MIN_CATCH = 0.20, 0.80

# mk word -> Serbian / Bulgarian form (Cyrillic); every pair differs from the Macedonian
SLAVIC = {"во": "у", "со": "са", "од": "от", "кој": "който", "која": "която", "што": "шта", "ќе": "ще",
          "сите": "сви", "член": "члан", "членот": "членът", "согласно": "сагласно", "министерство": "министарство",
          "денот": "дана", "законот": "законът", "оваа": "тази", "овој": "този", "ова": "това", "работа": "рад",
          "услови": "услове", "треба": "трябва", "постапка": "поступак", "решение": "решење", "барање": "захтев"}

MK_NEG_CUES = ("ќе", "се", "е", "може", "треба", "мора", "има", "го", "ја", "ги", "му", "им")
SQ_NEG_CUES = ("do", "është", "janë", "mund", "duhet", "ka", "kanë", "u")
# fallback: a word with a typical verb ending (posedon, shlyhet, zbatohen, menува, гласи-less: утврдува, ...)
VERB_END = {"sq": re.compile(r"(?!\w*ion$)\w{2,}(ohet|ohen|ojnë|on|en|het|hen|jnë)$"),  # not -ion nouns
            "mk": re.compile(r"\w+(ува|уваат|ира|ираат|ат|ет|ит)$")}


def _word_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def perturb_number(text: str) -> tuple[str, list[tuple[int, int]]] | None:
    m = re.search(r"\d+", text)
    if not m:
        return None
    new = str(int(m.group()) + 1)
    return text[:m.start()] + new + text[m.end():], [(m.start(), m.start() + len(new))]


def perturb_drop_clause(text: str) -> tuple[str, list[tuple[int, int]]] | None:
    """Remove the longest clause after the first (split at , ; :), or the middle third of the words."""
    cuts = [m.end() for m in re.finditer(r"[,;:]\s*", text)]
    parts, start = [], 0
    for c in cuts + [len(text)]:
        parts.append((start, c))
        start = c
    cand = [(e - s, s, e) for s, e in parts[1:] if len(text[s:e].split()) >= 3]
    if cand:
        _, s, e = max(cand)
        out = (text[:s] + text[e:]).rstrip(" ,;:")
        if len(out.split()) >= 3 and len(out) <= 0.85 * len(text):
            return out, []
    w = text.split()
    if len(w) < 6:
        return None
    k = len(w) // 3
    return " ".join(w[:k] + w[2 * k:]), []


def perturb_negation(text: str, lang: str) -> tuple[str, list[tuple[int, int]]] | None:
    """Flip the polarity: remove an existing negation, else add one before a verb cue (or after the first word)."""
    neg, cues = ("не", MK_NEG_CUES) if lang == "mk" else ("nuk", SQ_NEG_CUES)
    m = re.search(rf"(?<!\w){neg}\s+", text, flags=re.IGNORECASE)
    if m:  # remove: the span is the word that now follows (the place the judge should point at)
        out = text[:m.start()] + text[m.end():]
        nxt = re.match(r"\S+", out[m.start():])
        return out, [(m.start(), m.start() + (nxt.end() if nxt else 0))]
    if lang == "mk":
        m = re.search(r"(?<!\w)ќе\s+", text)
        if m:  # "ќе дојде" -> "нема да дојде"
            out = text[:m.start()] + "нема да " + text[m.end():]
            return out, [(m.start(), m.start() + len("нема да"))]
    spans = _word_spans(text)
    at = None
    for c in cues:
        for s, e in spans[1:]:
            if text[s:e].strip(",.;:()\"„“”").casefold() == c:
                at = s
                break
        if at is not None:
            break
    if at is None:
        verb = VERB_END["mk" if lang == "mk" else "sq"]
        at = next((s for s, e in spans[1:] if verb.match(text[s:e].strip(",.;:()\"„“”").casefold())), None)
    if at is None:
        if len(spans) < 2:
            return None
        at = spans[1][0]
    return text[:at] + neg + " " + text[at:], [(at, at + len(neg))]


def perturb_slavic(text: str, rng: random.Random) -> tuple[str, list[tuple[int, int]]] | None:
    hits = [(s, e) for s, e in _word_spans(text) if re.sub(r"\W", "", text[s:e]).casefold() in SLAVIC]
    if not hits:
        return None
    chosen = sorted(rng.sample(hits, min(len(hits), rng.randint(1, 3))), reverse=True)
    spans, out = [], text
    for s, e in chosen:  # right to left, so earlier offsets stay valid
        tok = out[s:e]
        core = re.sub(r"\W", "", tok)
        rep = SLAVIC[core.casefold()]
        rep = rep.capitalize() if core[:1].isupper() else rep
        new = tok.replace(core, rep, 1)
        out = out[:s] + new + out[e:]
        spans = [(a + len(new) - (e - s), b + len(new) - (e - s)) for a, b in spans] + [(s, s + len(new))]
    return out, sorted(spans)


def perturb_truncate(text: str) -> tuple[str, list[tuple[int, int]]] | None:
    w = text.split()
    if len(w) < 6:
        return None
    return " ".join(w[:max(3, round(len(w) * 0.6))]), []


def perturbations(text: str, tgt: str, rng: random.Random) -> dict[str, tuple[str, list[tuple[int, int]]]]:
    """Every applicable perturbation of the reference ``text`` (target language ``tgt``)."""
    out = {"number": perturb_number(text), "drop_clause": perturb_drop_clause(text),
           "negation": perturb_negation(text, tgt)}
    out["slavic" if tgt == "mk" else "truncate"] = perturb_slavic(text, rng) if tgt == "mk" else perturb_truncate(text)
    return {k: v for k, v in out.items() if v is not None and v[0] != text}


def build_cases(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cases = []
    for direction in ("mk-sq", "sq-mk"):
        src_l, tgt_l = direction.split("-")
        pick = rng.sample(rows, min(n, len(rows)))
        for r in pick:
            src, ref = r[src_l], r[tgt_l]
            cases.append({"id": r["id"], "direction": direction, "kind": "clean", "source": src, "translation": ref,
                          "spans": []})
            for kind, (text, spans) in perturbations(ref, tgt_l, rng).items():
                cases.append({"id": r["id"], "direction": direction, "kind": kind, "source": src,
                              "translation": text, "spans": spans})
    return cases


def _overlaps(errs, spans) -> bool:
    return any(e.start < b and a < e.end for e in errs if not e.omission for a, b in spans)


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    from src.rl.spans import locate_all

    out: dict[str, Any] = {"by_kind": {}, "by_direction": {}}
    for key, groups in (("by_kind", {k: [c for c in cases if c["kind"] == k] for k in KINDS}),
                        ("by_direction", {f"{d}/{k}": [c for c in cases if c["direction"] == d and c["kind"] == k]
                                          for d in ("mk-sq", "sq-mk") for k in KINDS})):
        for name, cs in groups.items():
            done = [c for c in cs if c.get("ok")]
            if not cs:
                continue
            major = [any(e["severity"] == "major" for e in c["errors"]) for c in done]
            row = {"n": len(cs), "failed_calls": len(cs) - len(done),
                   "major_rate": round(sum(major) / len(done), 3) if done else None,
                   "any_error_rate": round(sum(bool(c["errors"]) for c in done) / len(done), 3) if done else None}
            with_spans = [c for c, m in zip(done, major, strict=True) if m and c["spans"]]
            if with_spans:
                hit = sum(_overlaps(locate_all(c["errors"], c["translation"])[0], c["spans"]) for c in with_spans)
                row["span_hit_rate"] = round(hit / len(with_spans), 3)
            out[key][name] = row
    k = out["by_kind"]

    def rate(name):
        return (k.get(name) or {}).get("major_rate")

    out["clean_false_flag_rate"] = rate("clean")
    out["catch_rate"] = {name: rate(name) for name in KINDS[1:] if name in k}
    checks = {"clean_false_flag<=0.20": rate("clean") is not None and rate("clean") <= MAX_FALSE_FLAG,
              "catch_drop_clause>=0.80": (rate("drop_clause") or 0) >= MIN_CATCH,
              "catch_negation>=0.80": (rate("negation") or 0) >= MIN_CATCH}
    out["checks"], out["PASS"] = checks, all(checks.values())
    return out


async def judge_all(client, cases: list[dict[str, Any]], log=print) -> None:
    """Sequential: one request in flight (the shared server's rule)."""
    from src.rl.judges import JudgeItem

    t0 = time.monotonic()
    try:
        for i, c in enumerate(cases, 1):
            res = await client.judge(JudgeItem(c["direction"], "legal", c["source"], c["translation"]))
            c["ok"], c["errors"], c["failure"] = res.ok, res.errors or [], res.failure
            if i % 50 == 0 or i == len(cases):
                log(f"  {i}/{len(cases)} judged ({time.monotonic() - t0:.0f} s)")
    finally:
        await client.transport.aclose()


def main(argv: list[str] | None = None, transport=None, env: dict[str, str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="qwen", help="judge name under judges.models (default qwen)")
    ap.add_argument("--n", type=int, default=100, help="hold-out rows per direction (default 100)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=None, help="default <out_dir>/judge_validate.json")
    args = ap.parse_args(argv)
    from src.rl.judges import build_panel, load_dotenv

    load_dotenv(C.REPO_ROOT / ".env")
    cfg = C.load(args.config)
    hold = C.out_dir(cfg) / "data" / "holdout.jsonl"
    if not hold.exists():
        raise SystemExit(f"{hold} not found: build it first with `python -m src.rl.data`")
    rows = [json.loads(line) for line in hold.read_text(encoding="utf-8").splitlines() if line.strip()]
    jcfg = {**cfg["judges"], "use": [args.model]}
    client = build_panel(jcfg, None, env=env, transport=transport).clients[args.model]
    cases = build_cases(rows, args.n, args.seed)
    counts = {k: sum(c["kind"] == k for c in cases) for k in KINDS}
    print(f"judge {args.model} ({client.model}): {len(cases)} calls {counts}, sequential")
    asyncio.run(judge_all(client, cases))
    summary = summarize(cases)
    out = Path(args.out) if args.out else C.out_dir(cfg) / "judge_validate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": client.model, "judge": args.model, "n_per_direction": args.n,
                               "seed": args.seed, "summary": summary, "cases": cases}, indent=2,
                              ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("clean_false_flag_rate", "catch_rate", "checks")}, indent=2))
    for name, row in summary["by_kind"].items():
        print(f"  {name:<12} n={row['n']:<4} major={row['major_rate']}  span-hit={row.get('span_hit_rate', '-')}"
              f"  failed={row['failed_calls']}")
    print(f"JUDGE VALIDATE {'PASS' if summary['PASS'] else 'FAIL'} -> {out}")
    return 0 if summary["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
