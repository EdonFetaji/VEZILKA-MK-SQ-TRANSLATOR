"""RL data builder (plan §5): the GRPO training sources (``grpo_train.jsonl``), plus the held-out L_FRESH issues.

    python -m src.rl.data [--config src/rl/configs/grpo.yaml]

* Legal: L_ARMS + L_FRESH (TG-20 has seen neither), high-quality rows, no titles, >= ``min_src_words`` words.
  First, whole L_FRESH issues (``holdout_issues``, seeded) are set aside and never trained on.
* General: human-translated OPUS sources (``general_sources``); QED only with ``include_qed: true``.
* Both sides at most ``max_src_tokens`` tokens (either can be the source); optional reference-quality filter.
* Decontamination: a row is dropped if either side equals an eval sentence (normalised) or shares any word
  ``decontam_ngram``-gram with one (FLORES dev/devtest, NTREX test, Gazette validation/test).
* One direction per row (legal 65/35 mk->sq/sq->mk, general 50/50), seeded.

* Pre-filter (deadline path, no offline 8-sample variance filter): < ``min_src_words`` words, titles, number-/
  formula-only rows, PDF-extraction debris on either side (``garble_filter``; also applied to the hold-out), exact duplicates, and rows matching or sharing an n-gram with the held-out issues.

Writes ``<out_dir>/data/grpo_train.jsonl`` (= ``candidates.jsonl``), ``holdout.jsonl`` and ``data_stats.json``.
Optional: ``python -m src.rl.sample --stage greedy`` drops rows TG-20 already translates at chrF >= 95.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.rl import config as C

_WORD = re.compile(r"\w+", re.UNICODE)
EVAL_SETS = (("flores", "dev"), ("flores", "devtest"), ("ntrex", "test"), ("gazette", "validation"),
             ("gazette", "test"))


def words(text: str) -> list[str]:
    return _WORD.findall(str(text).casefold())


def norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


class Decontaminator:
    """Exact (normalised) and word n-gram overlap with the eval sentences."""

    def __init__(self, eval_texts: Iterable[str], n: int = 8) -> None:
        self.n = n
        self.exact: set[str] = set()
        self.grams: set[tuple[str, ...]] = set()
        for t in eval_texts:
            self.exact.add(norm(t))
            self.grams |= ngrams(t, n)

    def hit(self, text: str) -> bool:
        return norm(text) in self.exact or not ngrams(text, self.n).isdisjoint(self.grams)


def letter_share(text: str) -> float:
    """Letters over non-space characters (0 for an empty string)."""
    chars = [c for c in str(text) if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


# Real one- and two-letter words (sq, mk): they never count as PDF-extraction debris on their own
SHORT_WORDS = frozenset("""
e i në ne të te u a që qe me se si po jo ka do ta na ju ai ky ti un ia ua ma sh nr dt ri ni ty ja së më as kë
и а во на за од со не се ќе да по ги го ја ми ти му ни ви им е ко до ли си ме те би ве ке нѐ ѝ ке бр ст чл
km kg kw kv mw kwh mm cm ha mg ml dl hl gj eu ue br st cl el
""".split())
_ROMAN = re.compile(r"^(?=[ivxlcdm]+$)m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$")
_LIST_MARK = re.compile(r"^\(?\w{1,2}[).]$")  # a) б) 1) (i) 2. - list markers / abbreviations ending in "." or ")"


def junk_token(tok: str) -> bool | None:
    """True: a 1-2 character fragment that is not a word (``ë``, ``hj``, ``q``); False: a normal token;
    None: neutral (digits, punctuation, list markers): neither counts nor breaks a run."""
    core = "".join(c for c in tok if c.isalnum())
    if not core or any(c.isdigit() for c in core) or _LIST_MARK.match(tok):  # 9-а, 5-b, m2: references, units
        return None
    if len(core) > 2:
        return False
    low = core.casefold()
    if low in SHORT_WORDS or (core.isupper() and (_ROMAN.match(low) or len(core) == 2)):  # II, IV; RM, ЕУ: acronyms
        return False
    return True


def garbled(text: str, min_run: int = 4, window: int = 6, min_share: float = 0.25, min_junk: int = 3) -> bool:
    """PDF-extraction debris: letters dropped, leaving runs of 1-3 character fragments
    ("Kë hilli i ë i dhë ë ë bëh", "të i i i l it të j tit j tik"). Flags a text with
    * ``min_run`` junk fragments in a row (real short words and digits are skipped inside a run), or
    * ``window`` tokens in a row that are all <= 3 characters, ``min_junk`` of them junk, or
    * ``min_junk`` junk fragments among the first or last ``window - 1`` tokens (a debris head or tail), or
    * >= ``min_junk`` fragments making up >= ``min_share`` of its tokens."""
    run = junk = 0
    toks: list[tuple[bool, int]] = []  # (junk, core length) of the non-neutral tokens
    for tok in str(text).split():
        j = junk_token(tok)
        if j is None:
            continue
        size = sum(c.isalnum() for c in tok)
        toks.append((j, size))
        if j:
            junk += 1
            run += 1
            if run >= min_run:
                return True
        elif size > 2:
            run = 0  # a real word ends the run; a real SHORT word (i, të, на) does not
        w = toks[-window:]
        if len(w) == window and all(n <= 3 for _, n in w) and sum(x for x, _ in w) >= min_junk:
            return True
    edges = (toks[:window - 1], toks[-(window - 1):])  # a debris head or tail: "... Tanja Malçev. j l f hih"
    if len(toks) >= window and any(sum(x for x, _ in e) >= min_junk for e in edges):
        return True
    return junk >= min_junk and junk / len(toks) >= min_share


def _truthy(v: Any) -> bool:
    return v is True or (isinstance(v, str) and v.strip().lower() in ("true", "1", "yes")) or v == 1


def _meta(row: dict[str, Any]) -> dict[str, Any]:
    m = row.get("meta")
    if isinstance(m, dict):
        return m
    try:
        return json.loads(m) if m else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def pick_holdout_issues(issues: Sequence[str], k: int, seed: int) -> set[str]:
    uniq = sorted(set(issues))
    if k >= len(uniq):
        return set(uniq)
    rng = np.random.default_rng(seed)
    return {uniq[i] for i in rng.choice(len(uniq), size=k, replace=False)}


def assign_directions(n: int, mk_sq_share: float, rng: np.random.Generator) -> list[str]:
    k = int(round(n * mk_sq_share))
    flags = np.zeros(n, dtype=bool)
    flags[rng.permutation(n)[:k]] = True
    return ["mk-sq" if f else "sq-mk" for f in flags]


def build(dcfg: dict[str, Any], legal: Sequence[dict[str, Any]], general: Sequence[dict[str, Any]],
          eval_texts: Iterable[str], n_tokens: Callable[[str], int], seed: int = 1,
          log: Callable[[str], None] = print) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """Pure builder (unit-tested). ``legal`` rows: ``mk, sq, doc_id, meta, slice``; ``general`` rows:
    ``mk, sq, doc_id, source_id``. Returns (candidates, holdout, stats)."""
    rng = np.random.default_rng(seed)
    stats: dict[str, Any] = {}
    fresh_issues = [r["doc_id"] for r in legal if r.get("slice") == "L_FRESH"]
    hold = pick_holdout_issues(fresh_issues, int(dcfg["holdout_issues"]), seed)
    deco = Decontaminator(eval_texts, int(dcfg["decontam_ngram"]))
    min_words, max_tok = int(dcfg["min_src_words"]), int(dcfg["max_src_tokens"])

    def keep_len(r: dict[str, Any]) -> bool:
        return (min(len(words(r["mk"])), len(words(r["sq"]))) >= min_words
                and max(n_tokens(r["mk"]), n_tokens(r["sq"])) <= max_tok)

    def text_ok(r: dict[str, Any]) -> bool:  # number-/formula-only rows carry no translation signal
        return min(letter_share(r["mk"]), letter_share(r["sq"])) >= float(dcfg.get("min_letter_share", 0.5))

    gf = dcfg.get("garble_filter") or {}

    def is_garbled(r: dict[str, Any]) -> bool:  # PDF-extraction debris on either side poisons chrF / selection
        if not gf.get("enabled", False):
            return False
        kw = {k: gf[k] for k in ("min_run", "window", "min_share", "min_junk") if k in gf}
        return garbled(r["mk"], **kw) or garbled(r["sq"], **kw)

    # pass 1: the held-out L_FRESH issues (same quality filters), so training rows can be checked against them
    holdout, holdout_garbled = [], 0
    for r in legal:
        if r.get("slice") != "L_FRESH" or r["doc_id"] not in hold:
            continue
        m = _meta(r)
        if (_truthy(m.get("is_high_quality")) and m.get("segment_type") != "title" and keep_len(r) and text_ok(r)
                and not (deco.hit(r["mk"]) or deco.hit(r["sq"]))):
            if is_garbled(r):
                holdout_garbled += 1
            else:
                holdout.append(r)
    stats["holdout_drops"] = {"garbled": holdout_garbled}
    hdeco = Decontaminator([t for r in holdout for t in (r["mk"], r["sq"])], int(dcfg["decontam_ngram"]))

    seen: set[tuple[str, str]] = set()

    def duplicate(r: dict[str, Any]) -> bool:
        k = (norm(r["mk"]), norm(r["sq"]))
        if k in seen:
            return True
        seen.add(k)
        return False

    legal_ok = []
    drops = {"holdout": len(holdout), "not_hq": 0, "title": 0, "length": 0, "numbers_only": 0, "garbled": 0,
             "contaminated": 0, "holdout_overlap": 0, "duplicate": 0, "ref_filter": 0}
    for r in legal:
        if r.get("slice") == "L_FRESH" and r["doc_id"] in hold:
            continue
        m = _meta(r)
        if not _truthy(m.get("is_high_quality")):
            drops["not_hq"] += 1
        elif m.get("segment_type") == "title":
            drops["title"] += 1
        elif not keep_len(r):
            drops["length"] += 1
        elif not text_ok(r):
            drops["numbers_only"] += 1
        elif is_garbled(r):
            drops["garbled"] += 1
        elif deco.hit(r["mk"]) or deco.hit(r["sq"]):
            drops["contaminated"] += 1
        elif hdeco.hit(r["mk"]) or hdeco.hit(r["sq"]):
            drops["holdout_overlap"] += 1
        elif duplicate(r):
            drops["duplicate"] += 1
        else:
            legal_ok.append(r)
    rf = dcfg.get("ref_filter")
    if rf:
        col, frac = rf["column"], float(rf["drop_worst_frac"])
        scored = [(r, _meta(r).get(col)) for r in legal_ok]
        vals = np.array([float(v) for _, v in scored if v is not None])
        if len(vals):
            q = np.quantile(vals, frac if rf.get("higher_is_better", True) else 1 - frac)
            keep = []
            for r, v in scored:
                bad = v is None or (float(v) < q if rf.get("higher_is_better", True) else float(v) > q)
                drops["ref_filter"] += int(bad)
                if not bad:
                    keep.append(r)
            legal_ok = keep
    stats["legal_drops"] = drops
    stats["holdout_issues"] = len(hold)

    srcs = set(dcfg["general_sources"]) | ({"QED"} if dcfg.get("include_qed") else set())
    gdrops = {"source": 0, "length": 0, "numbers_only": 0, "garbled": 0, "contaminated": 0, "holdout_overlap": 0,
              "duplicate": 0}
    general_ok = []
    for r in general:
        if r.get("source_id") not in srcs:
            gdrops["source"] += 1
        elif not keep_len(r):
            gdrops["length"] += 1
        elif not text_ok(r):
            gdrops["numbers_only"] += 1
        elif is_garbled(r):
            gdrops["garbled"] += 1
        elif deco.hit(r["mk"]) or deco.hit(r["sq"]):
            gdrops["contaminated"] += 1
        elif hdeco.hit(r["mk"]) or hdeco.hit(r["sq"]):
            gdrops["holdout_overlap"] += 1
        elif duplicate(r):
            gdrops["duplicate"] += 1
        else:
            general_ok.append(r)
    stats["general_drops"] = gdrops

    out: list[dict[str, Any]] = []
    for name, pool, k, share in (("legal", legal_ok, int(dcfg["legal_rows"]), float(dcfg["legal_mk_sq_share"])),
                                 ("general", general_ok, int(dcfg["general_rows"]),
                                  float(dcfg["general_mk_sq_share"]))):
        pick = [pool[i] for i in rng.permutation(len(pool))[:k]]
        dirs = assign_directions(len(pick), share, rng)
        for r, d in zip(pick, dirs, strict=True):
            s, t = d.split("-")
            out.append({"id": f"{name}-{len(out)}", "domain": name, "direction": d, "src": r[s], "ref": r[t],
                        "doc_id": r.get("doc_id"), "source_id": r.get("source_id", "gazette")})
        stats[name] = {"eligible": len(pool), "selected": len(pick),
                       "mk-sq": sum(d == "mk-sq" for d in dirs), "sq-mk": sum(d == "sq-mk" for d in dirs)}
        if len(pick) < k:
            log(f"note: {name} pool has {len(pick)} eligible rows (< {k} asked)")
    hold_out = [{"id": f"holdout-{i}", "domain": "legal", "mk": r["mk"], "sq": r["sq"], "doc_id": r["doc_id"]}
                for i, r in enumerate(holdout)]
    return out, hold_out, stats


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _load_real(dcfg: dict[str, Any], log=print) -> tuple[list[dict], list[dict], list[str]]:
    """Legal (L_ARMS, L_FRESH frozen files), general (OPUS repo, chosen sources), eval texts. CPU only."""
    from src.pipeline.registry import get_loader

    gaz = get_loader("gazette")()
    legal = []
    for sl in ("L_ARMS", "L_FRESH"):
        ds = gaz.select(None, slice=sl)
        for r in ds:
            legal.append({"mk": r["mk"], "sq": r["sq"], "doc_id": r["doc_id"], "meta": r["meta"], "slice": sl})
        log(f"{sl}: {len(ds):,} rows")
    opus = get_loader("opus")()
    ds = opus.load("train")
    keep = set(dcfg["general_sources"]) | ({"QED"} if dcfg.get("include_qed") else set())
    ds = ds.filter(lambda b: [s in keep for s in b["source_id"]], batched=True, batch_size=65_536)
    general = [{"mk": r["mk"], "sq": r["sq"], "doc_id": r["doc_id"], "source_id": r["source_id"]} for r in ds]
    log(f"OPUS {sorted(keep)}: {len(general):,} rows")
    eval_texts: list[str] = []
    for name, split in EVAL_SETS:
        e = get_loader(name)().load(split)
        eval_texts += list(e["mk"]) + list(e["sq"])
        log(f"eval {name}/{split}: {len(e):,} rows")
    return legal, general, eval_texts


def token_counter(cfg: dict[str, Any], log=print) -> Callable[[str], int]:
    """Token length with the policy tokenizer; falls back to 2.2 tokens per word (Gazette average) if missing."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["policy"]["processor"],
                                            revision=cfg["policy"].get("processor_revision"))
        return lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
    except Exception as e:  # noqa: BLE001
        log(f"WARNING tokenizer unavailable ({type(e).__name__}); using 2.2 tokens/word")
        return lambda t: int(round(2.2 * len(words(t))))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="build RL candidate sources + held-out L_FRESH issues (CPU)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = C.load(args.config)
    dcfg = cfg["data"]
    legal, general, eval_texts = _load_real(dcfg)
    cands, hold, stats = build(dcfg, legal, general, eval_texts, token_counter(cfg), int(cfg["seed"]))
    d = C.out_dir(cfg) / "data"
    write_jsonl(d / "candidates.jsonl", cands)
    write_jsonl(d / "grpo_train.jsonl", [{k: r[k] for k in ("id", "domain", "direction", "src", "ref", "doc_id")}
                                         for r in cands])  # deadline path: no offline variance filter
    write_jsonl(d / "holdout.jsonl", hold)
    stats.update(candidates=len(cands), holdout_rows=len(hold), config=dcfg)
    (d / "data_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "config"}, indent=2))
    print(f"wrote {d}/grpo_train.jsonl = candidates.jsonl ({len(cands):,}) and holdout.jsonl ({len(hold):,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
