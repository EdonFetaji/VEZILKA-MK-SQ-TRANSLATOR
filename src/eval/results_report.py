"""Fetch every model's ``eval/final/scores.json`` from both HF repos into ``results/`` and build an HTML report.

    uv run python -m src.eval.results_report            # fetch + report
    uv run python -m src.eval.results_report --offline  # report from results/*-scores.json only

Writes ``results/<RUN>-scores.json`` (one per model that has one on the Hub) and ``results/report.html``.
Only scores.json is read; the ranking is the mean chrF++ over FLORES_DEV + GAZ_DEV (dev only), without the
paired bootstrap of ``select-best`` (that needs the decoded outputs).
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from src.pipeline.hub import PRIVATE_REPO, PUBLIC_REPO

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
SCORES = "eval/final/scores.json"

DIRS = ("mk-sq", "sq-mk")
SETS = [("FLORES_DEV", "selection"), ("GAZ_DEV", "selection"), ("FLORES_DEVTEST", "report"),
        ("NTREX", "report"), ("GAZ_TEST", "report"), ("GAZ_TEST_NOVEL", "report")]
SELECT = ("FLORES_DEV", "GAZ_DEV")
CONTROL = "TG-31-s1"  # L_FRESH arm: the control the word arms are compared to
QUALITY = [("number_fidelity", "Number fidelity", True), ("negation_agree", "Negation agree", True),
           ("copy_rate", "Copy rate", False), ("wrong_lang_rate", "Wrong-lang rate", False),
           ("len_drift", "Length drift (hyp/ref)", None)]
#: Fixed categorical slot per model (colour follows the model, never its rank).
COLOR = {"TG-31-s1": 1, "TG-32-s1": 2, "TG-33-s1": 3, "TG-34-s1": 4, "TG-20": 5, "TG-10-CD10": 6, "TG-10": 7}


# ── fetch ─────────────────────────────────────────────────────────────────────────────────────────────

def fetch() -> dict[str, str]:
    """Download ``<run>/eval/final/scores.json`` for every run folder in both repos → ``results/<run>-scores.json``.
    Returns ``{run: repo}`` for the runs that have one; prints the runs that do not."""
    from huggingface_hub import HfApi, hf_hub_download

    api, got = HfApi(), {}
    RESULTS.mkdir(exist_ok=True)
    for repo in (PUBLIC_REPO, PRIVATE_REPO):
        paths = {f.path for f in api.list_repo_tree(repo, recursive=True, repo_type="model")}
        runs = sorted({p.split("/", 1)[0] for p in paths if "/" in p})
        for run in runs:
            if f"{run}/{SCORES}" not in paths:
                print(f"{repo}: {run} has no {SCORES}")
                continue
            src = hf_hub_download(repo, f"{run}/{SCORES}", repo_type="model")
            shutil.copyfile(src, RESULTS / f"{run}-scores.json")
            got[run] = repo
            print(f"{repo}: {run} → results/{run}-scores.json")
    return got


def load() -> dict[str, dict]:
    return {p.name.removesuffix("-scores.json"): json.loads(p.read_text())
            for p in sorted(RESULTS.glob("*-scores.json"))}


# ── helpers ───────────────────────────────────────────────────────────────────────────────────────────

def metric(s: dict, key: str, m: str) -> float | None:
    v = s.get("sets", {}).get(key, {}).get(m)
    return v.get("score") if isinstance(v, dict) else None


def ci(s: dict, key: str, m: str) -> list[float] | None:
    v = s.get("sets", {}).get(key, {}).get(m)
    return v.get("ci95") if isinstance(v, dict) else None


def fmt(v: float | None, m: str) -> str:
    if v is None:
        return "—"
    return f"{v:.4f}" if m in ("comet22",) or m in {q for q, *_ in QUALITY} else f"{v:.2f}"


def order(runs: list[str]) -> list[str]:
    rank = ["TG-00", "TG-10", "TG-10-CD10", "TG-20"]
    return sorted(runs, key=lambda r: (rank.index(r) if r in rank else len(rank), r))


def esc(x) -> str:
    return html.escape(str(x))


def swatch(run: str) -> str:
    return f'<span class="sw" style="background:var(--s{COLOR.get(run, 8)})"></span>' if run in COLOR else ""


# ── sections ──────────────────────────────────────────────────────────────────────────────────────────

def ranking(scores: dict[str, dict]) -> tuple[str, list[dict]]:
    keys = [f"{s}.{d}" for s in SELECT for d in DIRS]
    base = scores.get("TG-20")
    rows = []
    for run, s in scores.items():
        chrf = [metric(s, k, "chrf++") for k in keys]
        comet = [metric(s, k, "comet22") for k in keys]
        full = all(v is not None for v in chrf)
        r = {"run": run, "chrf": sum(chrf) / 4 if full else None,
             "comet": sum(comet) / 4 if all(v is not None for v in comet) else None,
             "missing": [k for k, v in zip(keys, chrf, strict=True) if v is None], "retention": None}
        if run.startswith("TG-3") and base:
            r["retention"] = all((metric(s, f"FLORES_DEV.{d}", "chrf++") or -1)
                                 >= metric(base, f"FLORES_DEV.{d}", "chrf++") - 1.0 for d in DIRS)
        rows.append(r)
    rows.sort(key=lambda r: (r["chrf"] is not None, r["chrf"] or 0), reverse=True)
    best = next((r for r in rows if r["chrf"] is not None and r["retention"] is not False), None)
    out = [('<table><thead><tr><th>#</th><th>Model</th><th class="n">Mean chrF++</th><th class="n">Δ vs leader</th>'
           '<th class="n">Mean COMET-22</th><th>Retention (FLORES_DEV ≥ TG-20 − 1.0)</th><th>Note</th></tr></thead><tbody>')]
    lead = rows[0]["chrf"] if rows and rows[0]["chrf"] is not None else None
    for i, r in enumerate(rows, 1):
        ret = "—" if r["retention"] is None else ("ok" if r["retention"] else "fails")
        note = ("missing " + ", ".join(r["missing"])) if r["missing"] else ""
        if r["comet"] is None and not r["missing"]:
            note = "COMET missing"
        cls = ' class="best"' if best and r is best else ""
        d = "" if r["chrf"] is None or lead is None else f"{r['chrf'] - lead:+.2f}"
        out.append(f'<tr{cls}><td>{i}</td><td>{swatch(r["run"])}{esc(r["run"])}</td><td class="n">{fmt(r["chrf"], "chrf++")}</td>'
                   f'<td class="n">{d}</td><td class="n">{fmt(r["comet"], "comet22")}</td><td>{ret}</td><td>{esc(note)}</td></tr>')
    out.append("</tbody></table>")
    return "".join(out), rows


def set_table(scores: dict[str, dict], set_name: str) -> str:
    runs = [r for r in order(list(scores)) if any(f"{set_name}.{d}" in scores[r].get("sets", {}) for d in DIRS)]
    if not runs:
        return ""
    cols = [(d, m) for d in DIRS for m in ("chrf++", "bleu", "comet22")]
    best = {}
    for c in cols:
        vals = [metric(scores[r], f"{set_name}.{c[0]}", c[1]) for r in runs]
        vals = [v for v in vals if v is not None]
        best[c] = max(vals) if vals else None
    n = {d: next((scores[r]["sets"][f"{set_name}.{d}"]["n"] for r in runs
                  if f"{set_name}.{d}" in scores[r]["sets"]), "?") for d in DIRS}
    head = "".join(f'<th colspan="3" class="grp">{d} <span class="mut">(n={n[d]})</span></th>' for d in DIRS)
    sub = "".join('<th class="n">chrF++ [95% CI]</th><th class="n">BLEU</th><th class="n">COMET-22</th>' for _ in DIRS)
    out = [f'<table><thead><tr><th rowspan="2">Model</th>{head}</tr><tr>{sub}</tr></thead><tbody>']
    for r in runs:
        cells = []
        for d, m in cols:
            v = metric(scores[r], f"{set_name}.{d}", m)
            txt = fmt(v, m)
            if m == "chrf++" and (c := ci(scores[r], f"{set_name}.{d}", m)):
                txt += f' <span class="mut">[{c[0]:.2f}, {c[1]:.2f}]</span>'
            b = ' class="n top"' if v is not None and v == best[(d, m)] and len(runs) > 1 else ' class="n"'
            cells.append(f"<td{b}>{txt}</td>")
        out.append(f'<tr><td>{swatch(r)}{esc(r)}</td>{"".join(cells)}</tr>')
    out.append("</tbody></table>")
    return "".join(out)


def delta_chart(scores: dict[str, dict], m: str, title: str, unit: str) -> str:
    """Dot plot: Δ of each word arm vs the L_FRESH control (TG-31), per set and direction. One axis."""
    if CONTROL not in scores:
        return ""
    arms = [r for r in ("TG-32-s1", "TG-33-s1", "TG-34-s1") if r in scores]
    keys = [f"{s}.{d}" for s, _ in SETS if s != "GAZ_TEST_NOVEL" for d in DIRS]
    pts = []
    for i, k in enumerate(keys):
        c = metric(scores[CONTROL], k, m)
        for a in arms:
            v = metric(scores[a], k, m)
            if c is not None and v is not None:
                pts.append((i, a, (v - c) * (100 if m == "comet22" else 1), v, c))
    if not pts:
        return ""
    lim = max(abs(p[2]) for p in pts) * 1.15 or 1
    W, rowh, left, right, top = 760, 26, 190, 30, 30
    H = top + rowh * len(keys) + 30
    x = lambda v: left + (v + lim) / (2 * lim) * (W - left - right)
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    for t in _ticks(lim):
        g.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{H - 26}" class="{"zero" if t == 0 else "grid"}"/>'
                 f'<text x="{x(t):.1f}" y="{H - 10}" class="ax" text-anchor="middle">{t:+g}</text>')
    for i, k in enumerate(keys):
        y = top + rowh * i + rowh / 2
        g.append(f'<text x="{left - 10}" y="{y + 4:.1f}" class="lab" text-anchor="end">{esc(k)}</text>')
        if i and keys[i - 1].split(".")[0] != k.split(".")[0]:
            g.append(f'<line x1="{left}" x2="{W - right}" y1="{top + rowh * i}" y2="{top + rowh * i}" class="sep"/>')
    for i, a, dv, v, c in pts:
        y = top + rowh * i + rowh / 2 + (arms.index(a) - (len(arms) - 1) / 2) * 6
        tip = f"{a} · {keys[i]}\n{m}: {fmt(v, m)} vs {CONTROL} {fmt(c, m)}\nΔ {dv:+.2f}{unit}"
        g.append(f'<g class="pt"><circle cx="{x(dv):.1f}" cy="{y:.1f}" r="11" class="hit"><title>{esc(tip)}</title></circle>'
                 f'<circle cx="{x(dv):.1f}" cy="{y:.1f}" r="4.5" style="fill:var(--s{COLOR[a]})" class="dot">'
                 f'<title>{esc(tip)}</title></circle></g>')
    g.append("</svg>")
    legend = "".join(f'<span class="lg">{swatch(a)}{esc(a)}</span>' for a in arms)
    return (f'<figure><figcaption><b>{esc(title)}</b><span class="mut"> — Δ{unit} vs {CONTROL} (L_FRESH control); '
            f'right of 0 = better than the control</span><div class="legend">{legend}</div></figcaption>{"".join(g)}</figure>')


def _ticks(lim: float) -> list[float]:
    for step in (0.1, 0.2, 0.25, 0.5, 1, 2, 5):
        if lim / step <= 4:
            break
    n = int(lim // step)
    return [round(k * step, 4) for k in range(-n, n + 1)]


def quality_table(scores: dict[str, dict]) -> str:
    runs = [r for r in order(list(scores)) if "terms" in scores[r]]
    if not runs:
        return ""
    keys = [f"{s}.{d}" for s, _ in SETS if s != "GAZ_TEST_NOVEL" for d in DIRS]
    out = []
    for q, label, _ in QUALITY:
        out.append(f'<h3>{esc(label)}</h3><table><thead><tr><th>Model</th>'
                   + "".join(f'<th class="n">{esc(k)}</th>' for k in keys) + "</tr></thead><tbody>")
        for r in runs:
            out.append(f"<tr><td>{swatch(r)}{esc(r)}</td>"
                       + "".join(f'<td class="n">{fmt(metric(scores[r], k, q), q)}</td>' for k in keys) + "</tr>")
        out.append("</tbody></table>")
    return "".join(out)


def terms_table(scores: dict[str, dict]) -> str:
    runs = [r for r in order(list(scores)) if scores[r].get("terms")]
    if not runs:
        return ""
    keys = sorted({k for r in runs for k in scores[r]["terms"]},
                  key=lambda k: (["TERM_LEG", "TERM_NONLEG", "TERM_HOLDOUT"].index(k.split(".")[0]), k))
    out = ['<table><thead><tr><th>Term set · test set · direction</th><th class="n">occ. (ref-confirmed)</th>']
    out += [f'<th class="n">{swatch(r)}{esc(r)}<br><span class="mut">all / refconf</span></th>' for r in runs]
    out.append("</tr></thead><tbody>")
    for k in keys:
        t0 = scores[runs[0]]["terms"].get(k, {})
        vals = [scores[r]["terms"].get(k, {}) for r in runs]
        top = max((v.get("tsr_refconf") or 0 for v in vals), default=0)
        out.append(f'<tr><td>{esc(k)}</td><td class="n">{t0.get("occurrences", "—")} ({t0.get("refconf_occurrences", "—")})</td>')
        for v in vals:
            cls = ' class="n top"' if v.get("tsr_refconf") == top and len(runs) > 1 else ' class="n"'
            out.append(f'<td{cls}>{v.get("tsr_all", 0):.4f} / {v.get("tsr_refconf", 0):.4f}</td>')
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def models_table(scores: dict[str, dict], repos: dict[str, str]) -> str:
    out = [('<table><thead><tr><th>Model</th><th>Repo</th><th class="n">Step</th><th>Decoded sets</th>'
           '<th class="n">Decode h</th><th>Created</th><th>Errors</th></tr></thead><tbody>')]
    for r in order(list(scores)):
        s = scores[r]
        sets = sorted({k.split(".")[0] for k in s.get("sets", {})}, key=lambda x: [n for n, _ in SETS].index(x)
                      if x in [n for n, _ in SETS] else 99)
        errs = s.get("errors") or {}
        err = (f"{len(errs)}: " + esc(next(iter(errs.values()))[:60])) if errs else "—"
        repo = repos.get(r, "local")
        out.append(f'<tr><td>{swatch(r)}{esc(r)}</td><td>{esc(repo.split("/")[-1])}</td><td class="n">{s.get("step", "—")}</td>'
                   f'<td>{esc(", ".join(sets))}</td><td class="n">{(s.get("decode_seconds") or 0) / 3600:.1f}</td>'
                   f'<td>{esc(str(s.get("created", ""))[:16])}</td><td class="mut">{err}</td></tr>')
    out.append("</tbody></table>")
    return "".join(out)


def notes(scores: dict[str, dict], missing: list[str]) -> str:
    items = []
    if missing:
        items.append(f"No <code>{SCORES}</code> on the Hub for: <b>{esc(', '.join(missing))}</b> "
                     "(not in this report; its scores live only on the Spark under <code>runs/</code>).")
    no_comet = [r for r, s in scores.items() if any("comet22" in k for k in (s.get("errors") or {}))]
    if no_comet:
        items.append(f"COMET-22 failed for <b>{esc(', '.join(order(no_comet)))}</b> (<code>pkg_resources</code>, fixed "
                     "later with <code>setuptools&lt;81</code>); re-run <code>eval-all</code> to fill it.")
    partial = [r for r, s in scores.items() if not any(k.startswith("NTREX") for k in s.get("sets", {}))]
    if partial:
        items.append(f"Evaluated before the final-eval sets existed (no FLORES_DEVTEST / NTREX / GAZ_TEST): "
                     f"<b>{esc(', '.join(order(partial)))}</b>.")
    same = [r for r, s in scores.items() if all(s.get("sets", {}).get(f"GAZ_TEST_NOVEL.{d}", {}).get("n") is not None
            and s["sets"][f"GAZ_TEST_NOVEL.{d}"]["n"] == s["sets"].get(f"GAZ_TEST.{d}", {}).get("n") for d in DIRS)]
    if same:
        items.append("GAZ_TEST_NOVEL has the same n as GAZ_TEST for every model: the novel-only filter removed no rows "
                     "(the test set may already be free of training repeats after freeze L, or the filter is not "
                     "matching). Its numbers equal GAZ_TEST and are not shown separately.")
    items.append("Negation agree: mk «ни»/«не» are also pronouns/particles, so this check has false positives; "
                 "compare models with it, do not read it as an absolute rate.")
    items.append("Ranking here = mean chrF++ over FLORES_DEV + GAZ_DEV (both directions) from scores.json only. The "
                 "official pick (<code>select-best</code>) also runs a paired bootstrap against the leader and breaks "
                 "ties on COMET-22; differences of a few tenths are likely within noise.")
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


# ── page ──────────────────────────────────────────────────────────────────────────────────────────────

CSS = """
:root{--bg:#f9f9f7;--card:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--mut:#898781;--grid:#e1e0d9;--base:#c3c2b7;
--top:#e8f0fb;--best:#eef7f1;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;--s6:#008300;--s7:#6250d6;--s8:#898781}
@media (prefers-color-scheme:dark){:root{--bg:#0d0d0d;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--mut:#898781;
--grid:#2c2c2a;--base:#383835;--top:#16263b;--best:#15291d;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;--s6:#0ca30c;--s7:#9085e9}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 24px 64px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:40px 0 4px}
h3{font-size:14px;margin:20px 0 6px;color:var(--ink2)}p.lead{color:var(--ink2);margin:0 0 8px}.mut{color:var(--mut);font-weight:400}
section{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:16px 18px;margin-top:12px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:6px 10px;border-bottom:1px solid var(--grid);text-align:left;white-space:nowrap}
th{font-weight:600;color:var(--ink2);font-size:12px}th.grp{text-align:center;border-bottom:1px solid var(--base)}.n{text-align:right}
td.top{background:var(--top);font-weight:600}tr.best td{background:var(--best);font-weight:600}
.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:7px;vertical-align:0}
.callout{border-left:3px solid var(--s1);padding:10px 14px;background:var(--card);border-radius:0 8px 8px 0;margin-top:14px}
figure{margin:8px 0 18px}figcaption{margin-bottom:6px}.legend{margin-top:4px}.lg{margin-right:16px;color:var(--ink2);font-size:12px}
svg{width:100%;height:auto;display:block}svg text{fill:var(--ink2);font-size:11px}svg .ax{fill:var(--mut)}
svg .grid{stroke:var(--grid);stroke-width:1}svg .zero{stroke:var(--base);stroke-width:1.5}svg .sep{stroke:var(--grid);stroke-dasharray:2 3}
svg .hit{fill:transparent}svg .dot{stroke:var(--card);stroke-width:2}svg .pt:hover .dot{r:6}
code{font-size:12px;background:var(--grid);padding:1px 4px;border-radius:4px}ul{margin:6px 0;padding-left:20px}li{margin:4px 0}
"""


def build(scores: dict[str, dict], repos: dict[str, str], missing: list[str]) -> str:
    rank_html, rows = ranking(scores)
    best = next((r for r in rows if r["chrf"] is not None and r["retention"] is not False), None)
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    parts = [(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>MK↔SQ TranslateGemma — results</title><style>{CSS}</style></head><body><main>"),
             "<h1>MK↔SQ TranslateGemma — evaluation results</h1>",
             (f"<p class='lead'>{len(scores)} models with <code>{SCORES}</code> on the Hub · generated {when} · "
             "greedy decoding, native TranslateGemma prompt · 95% bootstrap CIs (FLORES/NTREX by sentence, Gazette by document)</p>")]
    if best:
        parts.append(f"<div class='callout'>Leader on dev (mean chrF++ over FLORES_DEV + GAZ_DEV): <b>{esc(best['run'])}</b> "
                     f"at {best['chrf']:.2f} chrF++"
                     + (f", COMET-22 {best['comet']:.4f}" if best["comet"] is not None else "")
                     + ". Test sets below are report-only.</div>")
    parts += ["<h2>Dev ranking (RL-base candidates)</h2><section>", rank_html, "</section>",
              "<h2>Word arms vs L_FRESH control</h2><section>",
              delta_chart(scores, "chrf++", "chrF++", " chrF++"),
              delta_chart(scores, "comet22", "COMET-22", " COMET×100"), "</section>"]
    for name, role in SETS:
        if name == "GAZ_TEST_NOVEL":
            continue
        t = set_table(scores, name)
        if t:
            parts += [f"<h2>{esc(name)} <span class='mut'>· {role}</span></h2><section>", t, "</section>"]
    t = terms_table(scores)
    if t:
        parts += ["<h2>Term success rate <span class='mut'>· all / ref-confirmed</span></h2><section>", t,
                  ("<p class='mut'>tsr_all: target term found in the output for every source-side term occurrence; "
                  "refconf: only occurrences whose reference also has the target term.</p></section>")]
    t = quality_table(scores)
    if t:
        parts += ["<h2>Output checks</h2><section>", t, "</section>"]
    parts += ["<h2>Models</h2><section>", models_table(scores, repos), "</section>",
              "<h2>Notes</h2><section>", notes(scores, missing), "</section></main></body></html>"]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true", help="skip the Hub; use results/*-scores.json as they are")
    a = ap.parse_args()
    repos, missing = {}, []
    if not a.offline:
        from huggingface_hub import HfApi
        repos = fetch()
        api = HfApi()
        for repo in (PUBLIC_REPO, PRIVATE_REPO):
            runs = {f.path.split("/", 1)[0] for f in api.list_repo_tree(repo, repo_type="model")
                    if "/" not in f.path and "." not in f.path}
            missing += sorted(r for r in runs if r not in repos)
    scores = load()
    if not scores:
        raise SystemExit("no results/*-scores.json")
    out = RESULTS / "report.html"
    out.write_text(build(scores, repos, missing), encoding="utf-8")
    print(f"{len(scores)} models → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
