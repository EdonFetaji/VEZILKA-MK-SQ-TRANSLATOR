"""Pull every model's eval results from the Hub into ``results/`` and rebuild ``results/report.html`` + ``RESULTS.md``.

    uv run python -m src.eval.results_report            # fetch (read-only) + rebuild
    uv run python -m src.eval.results_report --offline  # rebuild from results/ as it is

Fetch (read-only, never uploads): ``<RUN>/eval/final/scores.json`` and ``decode.json`` from the public or private
repo for every model in ``RUNS`` -> ``results/<RUN>-scores.json`` / ``results/<RUN>-decode.json``, and the root
``final_selection.json`` -> ``results/final_selection.json``. A model the token cannot read keeps its existing local
copy (marked as such) or is listed as missing. The dev hyps of TG-20 and TG-31-s1 are read from the HF cache only to
compute TG-31's paired comparison against TG-20 (``select-best`` skips it because it fails retention).

External baselines: ``runs/QWEN-*/eval/final`` (rescored here, chrF++/BLEU only, on the hyps files that cover a full
set: the stored scores.json is a 20-row smoke run) and Google Translate (``GT-*``) if a scores.json exists locally.

The page: plain-language summary first, then one question per chart (stated as a sentence in the title), dot plots
with 95% CIs, one metric per chart, mk->sq and sq->mk in side-by-side panels, consistent model order and colours,
then every number in one table and the caveats. Self-contained (inline SVG + CSS, no scripts, no CDNs), light/dark.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DIRS = ("mk-sq", "sq-mk")
ARROW = {"mk-sq": "mk → sq", "sq-mk": "sq → mk"}
RUNS = ["TG-00", "TG-10", "TG-10-CD10", "TG-20", "TG-31-s1", "TG-32-s1", "TG-33-s1", "TG-34-s1"]
ARMS = ["TG-31-s1", "TG-32-s1", "TG-33-s1", "TG-34-s1"]
BASE = "TG-20"
SELECT = ("FLORES_DEV", "GAZ_DEV")
FULL_N = {"FLORES_DEV": 997, "FLORES_DEVTEST": 1012, "NTREX": 1997}  # rows per direction (baseline completeness)
LABEL = {"TG-00": "TG-00 (base)", "TG-10": "TG-10 (OPUS)", "TG-10-CD10": "TG-10-CD10", "TG-20": "TG-20 (legal)",
         "TG-31-s1": "TG-31 (L_FRESH)", "TG-32-s1": "TG-32 (arm)", "TG-33-s1": "TG-33 (arm)", "TG-34-s1": "TG-34 (arm)"}
DESC = {"TG-00": "TranslateGemma-12B, untouched", "TG-10": "TG-00 + one pass over the OPUS mix G",
        "TG-10-CD10": "TG-10 branch cooled down at ~1.0M examples", "TG-20": "TG-10 + Gazette L_MAIN + G replay",
        "TG-31-s1": "TG-20 + L_FRESH (control arm)", "TG-32-s1": "TG-20 + L_ARMS + definitions arm",
        "TG-33-s1": "TG-20 + L_ARMS + term-pair arm", "TG-34-s1": "TG-20 + L_ARMS + shuffled-definition arm"}


def esc(x: Any) -> str:
    return html.escape(str(x))


# ── fetch (read-only) ─────────────────────────────────────────────────────────────────────────────────────────────

def fetch() -> tuple[dict[str, str], list[str], dict[str, Path]]:
    """``(sources, missing, dev_hyps_dirs)``. Never uploads anything."""
    from huggingface_hub import hf_hub_download

    from src.pipeline.hub import PRIVATE_REPO, PUBLIC_REPO

    from huggingface_hub import HfApi

    RESULTS.mkdir(exist_ok=True)
    readable = {}
    for repo in (PUBLIC_REPO, PRIVATE_REPO):
        try:
            HfApi().repo_info(repo, repo_type="model")
            readable[repo] = True
        except Exception as e:  # noqa: BLE001
            readable[repo] = False
            print(f"{repo}: not readable with this machine's HF token ({type(e).__name__}); only its local HF cache is used")
    sources: dict[str, str] = {}
    missing: list[str] = []
    for run in RUNS:
        got, why = False, []
        for repo in (PUBLIC_REPO, PRIVATE_REPO):
            try:  # an unreadable repo: its locally cached copy only (marked as such), never a guess
                src = hf_hub_download(repo, f"{run}/eval/final/scores.json", repo_type="model",
                                      local_files_only=not readable[repo])
            except Exception as e:  # noqa: BLE001 (not in this repo / repo not readable with this token)
                why.append(f"{repo.split('/')[-1]}: {type(e).__name__}")
                continue
            shutil.copyfile(src, RESULTS / f"{run}-scores.json")
            try:
                shutil.copyfile(hf_hub_download(repo, f"{run}/eval/final/decode.json", repo_type="model",
                                                local_files_only=not readable[repo]), RESULTS / f"{run}-decode.json")
            except Exception:  # noqa: BLE001
                pass
            created = json.loads(Path(src).read_text()).get("created", "")[:10]
            sources[run] = (f"HF {repo} (scored {created})" if readable[repo]
                            else f"local HF cache of {repo} (scored {created}; repo not readable here, not refreshed)")
            got = True
            print(f"{run}: {repo} -> results/{run}-scores.json")
            break
        lr = ROOT / "runs" / run / "eval" / "final" / "scores.json"  # on the Spark: a newer local eval wins
        if lr.exists():
            newer = json.loads(lr.read_text()).get("created", "")
            have = json.loads((RESULTS / f"{run}-scores.json").read_text()).get("created", "") if got else ""
            if newer > have:
                shutil.copyfile(lr, RESULTS / f"{run}-scores.json")
                if (lr.parent / "decode.json").exists():
                    shutil.copyfile(lr.parent / "decode.json", RESULTS / f"{run}-decode.json")
                sources[run] = f"local runs/{run}/eval/final (scored {newer[:10]}; newer than the Hub copy)"
                got = True
                print(f"{run}: local runs/ scores are newer ({newer[:10]}) -> results/{run}-scores.json")
        if not got:
            local = RESULTS / f"{run}-scores.json"
            if local.exists():
                sources[run] = f"local copy, not refreshed ({'; '.join(why)})"
                print(f"{run}: not readable on the Hub ({'; '.join(why)}); keeping {local.relative_to(ROOT)}")
            else:
                missing.append(run)
                print(f"{run}: MISSING ({'; '.join(why)})")
    try:
        shutil.copyfile(hf_hub_download(PUBLIC_REPO, "final_selection.json", repo_type="model"),
                        RESULTS / "final_selection.json")
        print(f"final_selection.json: {PUBLIC_REPO} -> results/final_selection.json")
    except Exception as e:  # noqa: BLE001
        print(f"final_selection.json not fetched ({type(e).__name__})")
    dev: dict[str, Path] = {}
    for run in (BASE, "TG-31-s1"):
        try:
            p = None
            for s in SELECT:
                for d in DIRS:
                    for suf in ("jsonl", "comet.json"):
                        p = hf_hub_download(PUBLIC_REPO, f"{run}/eval/final/hyps.{s}.{d}.{suf}", repo_type="model")
            dev[run] = Path(p).parent
        except Exception as e:  # noqa: BLE001
            print(f"{run}: dev hyps not readable ({type(e).__name__}); its paired comparison is skipped")
    return sources, missing, dev


def baselines() -> dict[str, str]:
    """Qwen: rescore the hyps files that cover a full set (chrF++/BLEU, no COMET); Google: copy if present."""
    from src.eval import report
    from src.eval.metrics import N_BOOT_REPORT, read_jsonl

    out: dict[str, str] = {}
    for d in sorted((ROOT / "runs").glob("QWEN-*/eval/final")):
        run = d.parent.parent.name
        full = []
        for f in sorted(d.glob("hyps.*.jsonl")):
            key = f.name.removeprefix("hyps.").removesuffix(".jsonl")
            if FULL_N.get(key.split(".")[0]) == len(read_jsonl(f)):
                full.append(f)
        if not full:
            print(f"{run}: no complete hyps file; skipped")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            for f in full:  # without the .comet.json files: they belong to the 20-row smoke run
                shutil.copyfile(f, Path(tmp) / f.name)
            sc = report.score_dir(Path(tmp), None, n_boot=N_BOOT_REPORT)
        meta = json.loads((d / "decode.json").read_text()) if (d / "decode.json").exists() else {}
        sc.update(run_id=run, model=meta.get("system"), decoding=meta.get("decoding"),
                  note="rescored by results_report on the complete hyps files only; chrF++/BLEU, no COMET")
        (RESULTS / f"{run}-scores.json").write_text(json.dumps(sc, indent=2, ensure_ascii=False) + "\n")
        out[run] = f"rescored locally from runs/{run} ({', '.join(f.name.split('.')[1] + '.' + f.name.split('.')[2] for f in full)})"
        print(f"{run}: rescored {len(full)} complete set/directions -> results/{run}-scores.json")
    for f in sorted((ROOT / "runs").glob("GT-*/eval/final/scores.json")):
        run = f.parent.parent.parent.name
        shutil.copyfile(f, RESULTS / f"{run}-scores.json")
        out[run] = f"local runs/{run}"
    return out


def paired_tg31(dev: dict[str, Path]) -> dict[str, Any] | None:
    """TG-31 vs TG-20, mean dev chrF++, paired bootstrap exactly as select-best does it."""
    if BASE not in dev or "TG-31-s1" not in dev:
        return None
    from src.eval import report
    from src.eval.metrics import N_BOOT_REPORT, read_jsonl

    keys = [f"{s}.{d}" for s in SELECT for d in DIRS]
    corp = {}
    for run in (BASE, "TG-31-s1"):
        corp[run] = {}
        for k in keys:
            c = report.corpus(dev[run], k)
            c.groups = [str(r.get("id")) for r in read_jsonl(dev[run] / f"hyps.{k}.jsonl")]
            corp[run][k] = c
    return report._mean_chrf_delta(corp["TG-31-s1"], corp[BASE], keys, N_BOOT_REPORT)


# ── data access ───────────────────────────────────────────────────────────────────────────────────────────────────

def load() -> dict[str, dict]:
    return {p.name.removesuffix("-scores.json"): json.loads(p.read_text())
            for p in sorted(RESULTS.glob("*-scores.json"))}


def val(s: dict | None, key: str, m: str) -> tuple[float | None, float | None, float | None]:
    v = (s or {}).get("sets", {}).get(key, {}).get(m)
    if not isinstance(v, dict):
        return None, None, None
    lo, hi = (v.get("ci95") or [None, None])
    return v.get("score"), lo, hi


def order(runs: list[str]) -> list[str]:
    return [r for r in RUNS if r in runs] + sorted(r for r in runs if r not in RUNS)


def is_baseline(run: str) -> bool:
    return run not in RUNS


def label(run: str) -> str:
    if run.startswith("QWEN-"):
        return run.replace("QWEN-", "Qwen ") + " (ext.)"
    if run.startswith("GT-"):
        return "Google " + run.removeprefix("GT-") + " (ext.)"
    return LABEL.get(run, run)


def color(run: str) -> str:
    if run in RUNS:
        return f"var(--{RUNS.index(run)})"
    return "var(--ext1)" if run.startswith("QWEN") else "var(--ext2)"


# ── SVG dot plots ─────────────────────────────────────────────────────────────────────────────────────────────────

def _nice(lo: float, hi: float, n: int = 5) -> list[float]:
    import math

    span = max(hi - lo, 1e-9)
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    t = math.floor(lo / step) * step
    ticks = [round(t, 10)]
    while ticks[-1] < hi - step * 1e-6:  # the last tick is at or beyond the data maximum
        t += step
        ticks.append(round(t, 10))
    return ticks


def dotplot(title: str, panels: list[tuple[str, list[tuple[str, float | None, float | None, float | None]]]],
            axis: str, fmt: str = "{:.1f}", zero: bool = False, note: str = "", groups: list[int] | None = None) -> str:
    """Horizontal dot plot, one row per model, panels side by side; CIs as whiskers; value labelled at each dot.
    A row with no value reads "not measured". ``groups``: row indices after which a separator line is drawn."""
    rows = [name for name, *_ in panels[0][1]]
    vals = [v for _, pr in panels for _, v, lo, hi in pr for v in (v, lo, hi) if v is not None]
    if not vals:
        return ""

    def scale(prow, shared=zero):
        """Per-panel axis (each direction has its own range), shared across panels for Δ charts (zero line)."""
        vs = vals if shared else [v for _, v, lo, hi in prow for v in (v, lo, hi) if v is not None] or vals
        lo_, hi_ = min(vs + ([0.0] if zero else [])), max(vs + ([0.0] if zero else []))
        pad = (hi_ - lo_) * 0.08 or 1.0
        return _nice(lo_ - pad, hi_ + pad)

    lw, gap, rh, top = 210, 56, 30, 34
    pw = 820 if len(panels) == 1 else 400
    width = lw + len(panels) * pw + (len(panels) - 1) * gap + 20
    height = top + rh * len(rows) + 46
    out = [f'<figure><figcaption><b>{esc(title)}</b>'
           + (f'<br><span class="mut">{note}</span>' if note else "") + "</figcaption>"
           f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    for i, name in enumerate(rows):
        y = top + rh * i + rh / 2
        run, _, block = name.partition("|")
        text = f"{block} · {label(run).split(' (')[0]}" if block else label(run)
        out.append(f'<text x="{lw - 10}" y="{y + 5}" text-anchor="end" class="lab">{esc(text)}</text>')
    for pi, (ptitle, prow) in enumerate(panels):
        px = lw + pi * (pw + gap)
        ticks = scale(prow)
        x0v, x1v = ticks[0], ticks[-1]

        def X(v, px=px):
            return px + (v - x0v) / (x1v - x0v) * pw

        out.append(f'<text x="{px + pw / 2}" y="18" text-anchor="middle" class="pt">{esc(ptitle)}</text>')
        for t in ticks:
            out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 4}" y2="{top + rh * len(rows)}" class="grid"/>'
                       f'<text x="{X(t):.1f}" y="{top + rh * len(rows) + 16}" text-anchor="middle" class="ax">'
                       f'{fmt.format(t) if abs(t) >= 1 or t == 0 else f"{t:g}"}</text>')
        if zero and x0v <= 0 <= x1v:
            out.append(f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{top - 4}" y2="{top + rh * len(rows)}" class="zero"/>')
        for g in groups or []:
            yy = top + rh * (g + 1)
            out.append(f'<line x1="{px}" x2="{px + pw}" y1="{yy}" y2="{yy}" class="sep"/>')
        for i, (name, v, lo, hi) in enumerate(prow):
            y = top + rh * i + rh / 2
            name = name.partition("|")[0]
            c = color(name)
            if v is None:
                out.append(f'<text x="{px + 6}" y="{y + 5}" class="na">not measured</text>')
                continue
            if lo is not None and hi is not None:
                dash = ' stroke-dasharray="4 3"' if is_baseline(name) else ""
                out.append(f'<line x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="2.5"{dash}/>'
                           f'<line x1="{X(lo):.1f}" x2="{X(lo):.1f}" y1="{y - 5}" y2="{y + 5}" stroke="{c}" stroke-width="2"/>'
                           f'<line x1="{X(hi):.1f}" x2="{X(hi):.1f}" y1="{y - 5}" y2="{y + 5}" stroke="{c}" stroke-width="2"/>')
            if is_baseline(name):
                out.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="6" fill="var(--card)" stroke="{c}" stroke-width="2.5"/>')
            else:
                out.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="6" fill="{c}" class="dot"/>')
            tx = X(hi if hi is not None else v) + 9
            anchor = "start"
            if tx > px + pw - 40:
                tx, anchor = X(lo if lo is not None else v) - 9, "end"
            out.append(f'<text x="{tx:.1f}" y="{y + 5}" text-anchor="{anchor}" class="val">{fmt.format(v)}</text>')
        out.append(f'<text x="{px + pw / 2}" y="{height - 6}" text-anchor="middle" class="ax">{esc(axis)}</text>')
    out.append("</svg></figure>")
    return "".join(out)


def panels_for(scores: dict[str, dict], runs: list[str], set_name: str, m: str, scale: float = 1.0):
    out = []
    for d in DIRS:
        rows = []
        for r in runs:
            v, lo, hi = val(scores.get(r), f"{set_name}.{d}", m)
            rows.append((r, None if v is None else v * scale, None if lo is None else lo * scale,
                         None if hi is None else hi * scale))
        out.append((ARROW[d], rows))
    return out


# ── analysis ──────────────────────────────────────────────────────────────────────────────────────────────────────

def ci_overlap(a: tuple, b: tuple) -> bool:
    return a[1] is not None and b[1] is not None and a[1] <= b[2] and b[1] <= a[2]


def arm_test_deltas(scores: dict[str, dict], sets: list[str]):
    """Arm - TG-20 per test set and direction, with an APPROXIMATE unpaired 95% CI (half-widths added in
    quadrature; conservative: the paired interval would be narrower)."""
    out = []
    for d in DIRS:
        rows = []
        for s in sets:
            b = val(scores.get(BASE), f"{s}.{d}", "chrf++")
            for a in ARMS:
                v = val(scores.get(a), f"{s}.{d}", "chrf++")
                if v[0] is None or b[0] is None:
                    rows.append((f"{a}|{s}", None, None, None))
                    continue
                hw = (((v[2] - v[1]) / 2) ** 2 + ((b[2] - b[1]) / 2) ** 2) ** 0.5
                dlt = v[0] - b[0]
                rows.append((f"{a}|{s}", dlt, dlt - hw, dlt + hw))
        out.append((ARROW[d], rows))
    return out


def arm_gap(scores: dict[str, dict], set_name: str, m: str = "chrf++") -> tuple[float, float]:
    """(smallest, largest) arm - TG-20 difference on ``set_name`` over both directions."""
    ds = []
    for d in DIRS:
        b = val(scores.get(BASE), f"{set_name}.{d}", m)[0]
        for a in ARMS:
            v = val(scores.get(a), f"{set_name}.{d}", m)[0]
            if v is not None and b is not None:
                ds.append(v - b)
    return (min(ds), max(ds)) if ds else (0.0, 0.0)


def spread(scores: dict[str, dict], runs: list[str], set_name: str, m: str = "chrf++") -> float:
    """Largest max-min gap among ``runs`` in either direction."""
    gaps = []
    for d in DIRS:
        vs = [val(scores.get(r), f"{set_name}.{d}", m)[0] for r in runs]
        vs = [v for v in vs if v is not None]
        if vs:
            gaps.append(max(vs) - min(vs))
    return max(gaps) if gaps else 0.0


def test_title(scores: dict[str, dict], set_name: str, what: str) -> str:
    lo, hi = arm_gap(scores, set_name)
    if hi < 0 and lo < -0.5:
        return f"{what}: TG-20 is best; the four arms score {abs(hi):.1f}–{abs(lo):.1f} chrF++ lower"
    if max(abs(lo), abs(hi)) < 0.6:
        return f"{what}: TG-20 and the four arms are all within {max(abs(lo), abs(hi)):.1f} chrF++ of TG-20 (a tie)"
    return f"{what}: the arms differ from TG-20 by {lo:+.1f} to {hi:+.1f} chrF++"


FAST = "fast_eval-GAZ_DEV-GAZ_TEST_SUB.json"  # results/ copy of the merged Hub reports


FAST_KEY = "GAZ_DEV-GAZ_TEST_SUB"


def fetch_fast(download=None) -> dict[str, Any] | None:
    """Pull the fast-eval Gazette reports from the Hub (``<folder>/eval/fast/GAZ_DEV-GAZ_TEST_SUB/report.json`` in each
    model's repo, same routing as the uploads) and merge them; each model's entry comes from its own repo's copy when
    there is one. Falls back to the Spark's local ``runs/rl/fast_eval`` report. Writes ``results/`` + FAST."""
    import training_pipeline as tp

    if download is None:
        from huggingface_hub import hf_hub_download

        download = hf_hub_download
    merged: dict[str, Any] = {}
    for m in ["TG-00", "TG-10", "TG-10-CD10", BASE, *ARMS]:
        target = tp.eval_target(m)
        if target is None:
            continue
        repo, folder = target
        try:
            rep = json.loads(Path(download(repo, f"{folder}/eval/fast/{FAST_KEY}/report.json",
                                           repo_type="model")).read_text())
        except Exception:  # noqa: BLE001 (not evaluated / repo not readable here)
            continue
        print(f"fast eval: {repo}:{folder}/eval/fast/{FAST_KEY}/report.json")
        if m in rep:
            merged[m] = rep[m]  # the model's own copy wins
        for k, v in rep.items():
            merged.setdefault(k, v)
    if not merged:
        src = ROOT / "runs" / "rl" / "fast_eval" / f"report-{FAST_KEY}.json"
        if src.exists():
            print(f"fast eval: not on the Hub; using local {src.relative_to(ROOT)}")
            merged = json.loads(src.read_text())
    if merged:
        (RESULTS / FAST).write_text(json.dumps(merged, indent=2) + "\n")
        return merged
    return None


def load_fast() -> dict[str, Any] | None:
    f = RESULTS / FAST
    return json.loads(f.read_text()) if f.exists() else None


def fast_section(fast: dict[str, Any]) -> str:
    """Gazette numbers for the SFT stages on the fixed GAZ_TEST subset + GAZ_DEV, all decoded the same way."""
    models = [m for m in ["TG-00", "TG-10", "TG-10-CD10", BASE, *ARMS] if m in fast]
    if not models:
        return ""
    n = fast.get("_sets", {})
    charts = []
    for set_name, what in (("GAZ_TEST_SUB", f"GAZ_TEST subset ({n.get('GAZ_TEST_SUB', '?')} sentences/direction, whole documents)"),
                           ("GAZ_DEV", f"GAZ_DEV ({n.get('GAZ_DEV', '?')} sentences/direction)")):
        for m, axis, fmt in (("chrf++", "chrF++ (points, higher is better)", "{:.1f}"),
                             ("comet22", "COMET-22 (0–1, higher is better)", "{:.3f}")):
            panels = []
            for d in DIRS:
                rows = []
                for r in models:
                    e = fast.get(r, {}).get(f"{set_name}.{d}", {})
                    ci = e.get(f"{m}_ci95") or [None, None]
                    rows.append((r, e.get(m), ci[0], ci[1]))
                panels.append((ARROW[d], rows))
            if not any(v is not None for _, rs in panels for _, v, *_ in rs):
                continue
            title = f"{what}: {'chrF++' if m == 'chrf++' else 'COMET-22'} by training stage"
            if m == "chrf++" and "TG-00" in fast and BASE in fast:
                g = [fast[BASE].get(f"{set_name}.{d}", {}).get(m, 0) - fast["TG-00"].get(f"{set_name}.{d}", {}).get(m, 0)
                     for d in DIRS]
                title = (f"Legal text, {what}: TG-20 is {g[0]:+.1f} / {g[1]:+.1f} chrF++ (mk→sq / sq→mk) above the "
                         "original TranslateGemma (TG-00)")
            charts.append(dotplot(title, panels, f"{axis.split(' (')[0]} on {set_name} {axis[axis.index('('):]}",
                                  fmt=fmt, note="All models decoded with the same fast path (greedy, eval settings) on "
                                                "the same rows; whiskers = 95% CI by document."))
    rows = ["<table><thead><tr><th>Set</th><th>Dir.</th><th>Model</th><th class='n'>chrF++ [95% CI]</th>"
            "<th class='n'>BLEU</th><th class='n'>COMET-22 [95% CI]</th><th class='n'>Δ chrF++ vs TG-20 (paired)</th></tr></thead><tbody>"]
    for set_name in ("GAZ_TEST_SUB", "GAZ_DEV"):
        for d in DIRS:
            for r in models:
                e = fast.get(r, {}).get(f"{set_name}.{d}")
                if not e:
                    continue
                c1, c2 = e.get("chrf++_ci95"), e.get("comet22_ci95")
                vs = (e.get("vs_TG-20") or {}).get("chrf++")
                rows.append(f"<tr><td>{set_name}</td><td>{ARROW[d]}</td><td>{esc(label(r))}</td>"
                            f"<td class='n'>{e['chrf++']:.2f}" + (f" [{c1[0]:.2f}, {c1[1]:.2f}]" if c1 else "") + "</td>"
                            f"<td class='n'>{e.get('bleu', float('nan')):.2f}</td><td class='n'>"
                            + (f"{e['comet22']:.4f}" + (f" [{c2[0]:.4f}, {c2[1]:.4f}]" if c2 else "") if "comet22" in e else "—")
                            + "</td><td class='n'>" + (f"{vs['delta']:+.2f} [{vs['ci95'][0]:+.2f}, {vs['ci95'][1]:+.2f}]"
                                                      if vs else "—") + "</td></tr>")
    rows.append("</tbody></table>")
    return ("<h2>Legal text by training stage (fast eval on a fixed Gazette subset)</h2><section>"
            "<p>TG-00 / TG-10 / TG-10-CD10 were never scored on the full Gazette sets. These numbers come from "
            "<code>src.rl.fast_eval</code> (pulled from each model's HF repo, <code>eval/fast/GAZ_DEV-GAZ_TEST_SUB/</code>): every model, TG-20 included, decoded the same way on the same fixed, seeded "
            "subset of whole GAZ_TEST documents plus GAZ_DEV. Compare models <b>within this section</b>; the GAZ_TEST "
            "subset numbers are not the full-GAZ_TEST numbers above.</p>"
            + "".join(c for c in charts if c) + "".join(rows) + "</section>")


def build_summary(scores, sel, tg31) -> list[str]:
    b = []
    if sel:
        tied = [t for t in sel.get("tied", []) if t != sel["selected"]]
        b.append(f"<b>Best model: {esc(sel['selected'])}</b> (official <code>select-best</code>, dev sets only). "
                 f"It has the highest mean dev chrF++ ({sel['models'][sel['selected']]['chrf++']:.2f})"
                 + (f"; {', '.join(map(esc, tied))} are statistically tied with it (paired bootstrap), and the tie goes to "
                    f"the highest COMET-22 ({sel['models'][sel['selected']]['comet22']:.4f}), which is TG-20's."
                    if tied else "."))
    t = scores.get(BASE)
    if t:
        g = [val(t, f"GAZ_TEST.{d}", "chrf++")[0] for d in DIRS]
        gc = [val(t, f"GAZ_TEST.{d}", "comet22")[0] for d in DIRS]
        f = [val(t, f"FLORES_DEVTEST.{d}", "chrf++")[0] for d in DIRS]
        n = [val(t, f"NTREX.{d}", "chrf++")[0] for d in DIRS]
        if None not in g + f + n:
            b.append(f"<b>TG-20 on the test sets</b> (now complete, with COMET): Gazette legal text {g[0]:.1f} chrF++ "
                     f"mk→sq / {g[1]:.1f} sq→mk (COMET {gc[0]:.3f} / {gc[1]:.3f}); general text FLORES_DEVTEST "
                     f"{f[0]:.1f} / {f[1]:.1f}, NTREX {n[0]:.1f} / {n[1]:.1f}.")
    if sel:
        d = {a: sel["models"].get(a, {}).get("vs_leader") for a in ARMS}
        if tg31:
            d["TG-31-s1"] = tg31
        parts = [f"{LABEL[a].split(' ')[0]} {v['delta']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]"
                 for a, v in d.items() if v]
        better = [a for a, v in d.items() if v and v["ci95"][0] > 0]
        b.append("<b>The arms did not help.</b> Mean dev chrF++ minus TG-20 (paired 95% CI): " + "; ".join(parts)
                 + (". None is significantly better; " if not better else ". ")
                 + "TG-31 also fails the general-text retention rule (FLORES_DEV sq→mk more than 1.0 below TG-20). "
                 + "On the test sets the arms are level with TG-20 on legal text and about one chrF++ below it on "
                 + "general text.")
    s0, s1, s2 = scores.get("TG-00"), scores.get("TG-10"), scores.get(BASE)
    if s0 and s1:
        g01 = [val(s1, f"FLORES_DEV.{d}", "chrf++")[0] - val(s0, f"FLORES_DEV.{d}", "chrf++")[0] for d in DIRS]
        txt = (f"<b>Training stages on general text (FLORES_DEV):</b> OPUS fine-tuning (TG-00 → TG-10) gains "
               f"{round(g01[0], 1) + 0:+.1f} / {round(g01[1], 1) + 0:+.1f} chrF++ (mk→sq / sq→mk)")
        if s2:
            g12 = [val(s2, f"FLORES_DEV.{d}", "chrf++")[0] - val(s1, f"FLORES_DEV.{d}", "chrf++")[0] for d in DIRS]
            txt += (f"; legal adaptation (TG-10 → TG-20) changes it by {round(g12[0], 1) + 0:+.1f} / "
                    f"{round(g12[1], 1) + 0:+.1f}, i.e. it costs nothing")
        b.append(txt + ". TG-00 and TG-10 have no Gazette scores yet, so the legal-text gain of TG-20 over them is not measured.")
    qs = [r for r in scores if r.startswith("QWEN-")]
    for q in qs:
        cmp_ = []
        for k in ("FLORES_DEV.mk-sq", "FLORES_DEV.sq-mk", "FLORES_DEVTEST.mk-sq"):
            a, bb = val(scores[q], k, "chrf++"), val(scores.get(BASE), k, "chrf++")
            if a[0] is not None and bb[0] is not None:
                cmp_.append(f"{k.replace('.', ' ').replace('mk-sq', 'mk→sq').replace('sq-mk', 'sq→mk')}: "
                            f"{a[0]:.1f} vs TG-20 {bb[0]:.1f}")
        if cmp_:
            b.append(f"<b>External baseline {esc(label(q))}:</b> " + "; ".join(cmp_)
                     + " (chrF++; only the sets it fully translated; no COMET).")
    if not any(r.startswith("GT-") for r in scores):
        b.append("<b>Google Translate:</b> no scores yet (the benchmark script exists but has not been run).")
    b.append("<b>Noise level:</b> on Gazette the 95% intervals are about ±1–2 chrF++ (resampled by document), on "
             "FLORES/NTREX about ±0.6; differences smaller than that between our models should be read as ties.")
    return b[:7]


# ── page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

CSS = """
:root{--bg:#f7f7f5;--card:#ffffff;--ink:#141414;--ink2:#3d3d3a;--mut:#6b6a65;--grid:#e3e2dc;--base:#9b9a93;
--0:#8a8983;--1:#2f6fc8;--2:#6aa0e6;--3:#138a4e;--4:#c4570f;--5:#e0892a;--6:#b8422e;--7:#8a5a2b;--ext1:#7b4fd0;--ext2:#c03f8f}
@media (prefers-color-scheme:dark){:root{--bg:#111110;--card:#1b1b1a;--ink:#f0efec;--ink2:#d2d1cb;--mut:#a3a29b;
--grid:#30302d;--base:#77766f;--0:#a8a7a0;--1:#5b93e8;--2:#93bdf2;--3:#2fb56c;--4:#f07a32;--5:#f4ad55;--6:#e86a55;--7:#c08b57;
--ext1:#a888f0;--ext2:#ea72bb}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:0 auto;padding:32px 22px 72px}h1{font-size:28px;margin:0 0 6px}h2{font-size:21px;margin:42px 0 8px}
p.lead{color:var(--ink2);margin:0 0 10px}.mut{color:var(--mut)}
section{background:var(--card);border:1px solid var(--grid);border-radius:12px;padding:18px 20px;margin-top:12px;overflow-x:auto}
ul.sum li{margin:8px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:6px 9px;border-bottom:1px solid var(--grid);text-align:left;white-space:nowrap}th{color:var(--ink2);font-weight:600}
.n{text-align:right}tr.best td{font-weight:700}.sw{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:7px;vertical-align:-1px}
.sw.ext{background:transparent!important;border:2.5px solid}
figure{margin:6px 0 26px}figcaption{font-size:17px;margin-bottom:6px}svg{width:100%;height:auto;display:block}
svg text{fill:var(--ink2);font-size:14px}svg .ax{fill:var(--mut);font-size:13px}svg .pt{font-weight:700;fill:var(--ink)}
svg .lab{fill:var(--ink)}svg .val{fill:var(--ink);font-weight:600;font-size:13px}svg .na{fill:var(--mut);font-style:italic;font-size:13px}
svg .grid{stroke:var(--grid);stroke-width:1}svg .zero{stroke:var(--ink2);stroke-width:1.5}svg .sep{stroke:var(--base);stroke-dasharray:3 4}
svg .dot{stroke:var(--card);stroke-width:1.5}.legend span{margin-right:18px;white-space:nowrap}
code{font-size:13px;background:var(--grid);padding:1px 5px;border-radius:4px}ol.fn li{margin:6px 0}
"""


def legend(runs: list[str]) -> str:
    items = []
    for r in runs:
        if is_baseline(r):
            items.append(f'<span><i class="sw ext" style="border-color:{color(r)}"></i>{esc(label(r))}</span>')
        else:
            items.append(f'<span><i class="sw" style="background:{color(r)}"></i>{esc(label(r))}</span>')
    return '<p class="legend">' + "".join(items) + "</p>"


def full_table(scores: dict[str, dict], runs: list[str]) -> str:
    sets = ["FLORES_DEV", "GAZ_DEV", "FLORES_DEVTEST", "NTREX", "GAZ_TEST"]
    cols = [("chrf++", "chrF++ [95% CI]", "{:.2f}"), ("bleu", "BLEU", "{:.2f}"), ("comet22", "COMET-22 [95% CI]", "{:.4f}"),
            ("wrong_lang_rate", "wrong-lang", "{:.3f}"), ("copy_rate", "copy", "{:.3f}"), ("len_drift", "len drift", "{:.3f}"),
            ("number_fidelity", "numbers ok", "{:.3f}")]
    out = ["<table><thead><tr><th>Set</th><th>Dir.</th><th>Model</th><th class='n'>n</th>"
           + "".join(f"<th class='n'>{c[1]}</th>" for c in cols) + "</tr></thead><tbody>"]
    for s in sets:
        for d in DIRS:
            for r in runs:
                st = scores[r].get("sets", {}).get(f"{s}.{d}")
                if not st:
                    continue
                cells = []
                for m, _, f in cols:
                    v, lo, hi = val(scores[r], f"{s}.{d}", m)
                    if v is None:
                        cells.append("<td class='n'>—</td>")
                    elif m in ("chrf++", "comet22") and lo is not None:
                        cells.append(f"<td class='n'>{f.format(v)} [{f.format(lo)}, {f.format(hi)}]</td>")
                    else:
                        cells.append(f"<td class='n'>{f.format(v)}</td>")
                out.append(f"<tr><td>{s}</td><td>{ARROW[d]}</td><td>{esc(label(r))}</td><td class='n'>{st.get('n', '')}</td>"
                           + "".join(cells) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def selection_table(sel: dict, tg31: dict | None) -> str:
    out = ["<table><thead><tr><th>Rank</th><th>Model</th><th class='n'>Mean dev chrF++</th><th class='n'>Mean dev COMET-22</th>"
           "<th class='n'>Δ vs TG-20 (paired 95% CI)</th><th>Tied?</th><th>Retention</th></tr></thead><tbody>"]
    for i, r in enumerate(sel["ranking"], 1):
        m = sel["models"][r]
        vs = m.get("vs_leader") or (tg31 if r == "TG-31-s1" else None)
        vs_t = (f"{vs['delta']:+.2f} [{vs['ci95'][0]:+.2f}, {vs['ci95'][1]:+.2f}]" + ("¹" if r == "TG-31-s1" and tg31 else "")
                if vs else ("—" if r == sel["leader_chrf++"] else "not computed"))
        ret = m.get("retention")
        ret_t = "— (baseline)" if ret is None else (
            "passes" if ret["ok"] else "<b>fails</b> (" + ", ".join(
                f"{ARROW[d]} {ret[d]['chrf++']:.2f} &lt; {ret[d]['floor']:.2f}" for d in DIRS if not ret[d]["ok"]) + ")")
        tied = "leader" if r == sel["leader_chrf++"] else ("yes" if r in sel.get("tied", []) else "no")
        cls = " class='best'" if r == sel["selected"] else ""
        out.append(f"<tr{cls}><td>{i}</td><td><i class='sw' style='background:{color(r)}'></i>{esc(label(r))}"
                   + (" ← selected" if r == sel["selected"] else "") + f"</td><td class='n'>{m['chrf++']:.2f}</td>"
                   f"<td class='n'>{m['comet22'] if m['comet22'] is not None else '—'}</td><td class='n'>{vs_t}</td>"
                   f"<td>{tied}</td><td>{ret_t}</td></tr>")
    out.append("</tbody></table>")
    miss = sel.get("missing") or {}
    if miss:
        out.append("<p class='mut'>Not ranked (dev outputs incomplete): "
                   + "; ".join(f"{esc(r)} lacks {', '.join(v)}" for r, v in miss.items()) + ".</p>")
    if tg31:
        out.append("<p class='mut'>¹ TG-31 is not eligible (fails retention), so <code>select-best</code> does not compare it; "
                   "this paired interval is computed here the same way (FLORES_DEV + GAZ_DEV, both directions, Gazette "
                   "resampled by document, 10,000 resamples).</p>")
    return "".join(out)


def sources_table(scores: dict[str, dict], sources: dict[str, str], missing: list[str]) -> str:
    out = ["<table><thead><tr><th>Model</th><th>What it is</th><th>Scores from</th><th>Sets</th><th class='n'>Decode batch</th>"
           "<th>Scored</th></tr></thead><tbody>"]
    for r in order(list(scores)):
        dec = RESULTS / f"{r}-decode.json"
        bs = json.loads(dec.read_text()).get("batch_size") if dec.exists() else None
        nsets = len({k.split(".")[0] for k in scores[r].get("sets", {})})
        what = DESC.get(r) or (scores[r].get("model") or "external system")
        out.append(f"<tr><td>{esc(label(r))}</td><td>{esc(what)}</td><td>{esc(sources.get(r, 'results/ (local)'))}</td>"
                   f"<td class='n'>{nsets}</td><td class='n'>{bs or '—'}</td><td>{esc((scores[r].get('created') or '')[:10])}</td></tr>")
    for r in missing:
        out.append(f"<tr><td>{esc(label(r))}</td><td>{esc(DESC.get(r, ''))}</td><td><b>missing</b></td><td></td><td></td><td></td></tr>")
    out.append("</tbody></table>")
    return "".join(out)


def build(scores: dict[str, dict], sel: dict | None, tg31: dict | None, sources: dict[str, str],
          missing: list[str], fast: dict[str, Any] | None = None) -> tuple[str, str]:
    runs = order(list(scores))
    ours = [r for r in runs if not is_baseline(r)]
    stage = [r for r in ["TG-00", "TG-10", "TG-10-CD10", BASE] if r in scores]
    legal = [r for r in RUNS if r in scores]
    summary = build_summary(scores, sel, tg31)
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    charts = []

    # 1 progress on general text
    p = panels_for(scores, stage, "FLORES_DEV", "chrf++")
    g01 = [(p[i][1][1][1] or 0) - (p[i][1][0][1] or 0) for i in range(2)] if len(stage) > 1 else [0, 0]
    charts.append(dotplot(f"Training stages: OPUS fine-tuning (TG-10) lifts general text by about {min(g01):.0f}–{max(g01):.0f} "
                          "chrF++, and legal adaptation (TG-20) keeps that gain",
                          p, "chrF++ on FLORES_DEV (points, higher is better)",
                          note="General-domain dev set, 997 sentences per direction; whiskers = 95% CI (by sentence)."))
    # 2 progress on legal text
    p = panels_for(scores, stage, "GAZ_DEV", "chrf++")
    charts.append(dotplot("Training stages on legal text: only TG-20 has Gazette scores so far, so the legal gain over "
                          "TG-00/TG-10 is not yet measured",
                          p, "chrF++ on GAZ_DEV (points, higher is better)",
                          note="Gazette dev subset, 1,000 sentences per direction; whiskers = 95% CI (by document). "
                               "Run <code>eval TG-00</code> / <code>eval TG-10</code> on the Spark to fill the empty rows."))
    # 3 arms: paired dev delta (official)
    if sel:
        rows = []
        for a in ARMS:
            v = sel["models"].get(a, {}).get("vs_leader") or (tg31 if a == "TG-31-s1" else None)
            rows.append((a, v["delta"], v["ci95"][0], v["ci95"][1]) if v else (a, None, None, None))
        no_win = all(r[2] is None or r[2] <= 0 for r in rows)
        charts.append(dotplot(("Did the arms help? No: every arm's paired 95% interval for the change vs TG-20 includes "
                               "zero or lies below it") if no_win else "Did the arms help? Change in dev chrF++ vs TG-20",
                              [("mean of FLORES_DEV + GAZ_DEV, both directions", rows)],
                              "Δ chrF++ vs TG-20 (points; right of 0 = better than TG-20)", fmt="{:+.2f}", zero=True,
                              note="Paired bootstrap on the same sentences (the select-best rule); Gazette resampled by document."))
    # 4 arms per test set (approx)
    sets = ["GAZ_TEST", "FLORES_DEVTEST", "NTREX"]
    p = arm_test_deltas(scores, sets)
    p = [(t, [(a, v, lo, hi) for (a, v, lo, hi) in rows]) for t, rows in p]
    # relabel rows with the set name for readability
    named = []
    for t, rows in p:
        named.append((t, rows))
    gz, fl = arm_gap(scores, "GAZ_TEST"), arm_gap(scores, "FLORES_DEVTEST")
    nt = arm_gap(scores, "NTREX")
    charts.append(dotplot(f"Per test set: the arms are level with TG-20 on legal text ({gz[0]:+.1f} to {gz[1]:+.1f}) but "
                          f"about one chrF++ below it on general text (FLORES_DEVTEST {fl[0]:+.1f} to {fl[1]:+.1f}, NTREX "
                          f"{nt[0]:+.1f} to {nt[1]:+.1f})",
                          named, "Δ chrF++ vs TG-20 (points; right of 0 = better)", fmt="{:+.2f}", zero=True,
                          groups=[3, 7],
                          note="Whiskers are an <b>approximate, conservative</b> 95% interval (the two models' intervals "
                               "combined as if independent); a paired test would be narrower."))
    # 5/6 legal test
    p = panels_for(scores, legal, "GAZ_TEST", "chrf++")
    charts.append(dotplot(test_title(scores, "GAZ_TEST", "Legal test text (GAZ_TEST)"),
                          p, "chrF++ on GAZ_TEST (points, higher is better)",
                          note="10,166 sentences per direction; whiskers = 95% CI by document. TG-00/TG-10 not evaluated on it."))
    p = panels_for(scores, legal, "GAZ_TEST", "comet22")
    charts.append(dotplot(f"Legal test text by COMET-22: all five models within {spread(scores, legal[3:], 'GAZ_TEST', 'comet22'):.3f}; "
                          "their intervals overlap, so no model is clearly ahead",
                          p, "COMET-22 on GAZ_TEST (0–1, higher is better)", fmt="{:.3f}",
                          note="Same rows as above; a learned metric, so it complements chrF++ (character overlap)."))
    # 7/8 general test with baselines
    gen_runs = [r for r in runs if r not in ("TG-00", "TG-10", "TG-10-CD10")]
    p = panels_for(scores, gen_runs, "FLORES_DEVTEST", "chrf++")
    charts.append(dotplot(test_title(scores, "FLORES_DEVTEST", "General test text (FLORES_DEVTEST)"),
                          p, "chrF++ on FLORES_DEVTEST (points, higher is better)",
                          note="1,012 sentences per direction; 95% CI by sentence. Hollow markers = external systems."))
    p = panels_for(scores, gen_runs, "NTREX", "chrf++")
    charts.append(dotplot(test_title(scores, "NTREX", "General news text (NTREX)"),
                          p, "chrF++ on NTREX (points, higher is better)",
                          note="1,997 sentences per direction; 95% CI by sentence."))
    p = panels_for(scores, [r for r in gen_runs if not is_baseline(r)], "FLORES_DEVTEST", "comet22")
    cg = arm_gap(scores, "FLORES_DEVTEST", "comet22")
    charts.append(dotplot(f"General test text by COMET-22: TG-20 is ahead of the arms by {abs(cg[1]):.3f}–{abs(cg[0]):.3f}, "
                          "a small gap (intervals overlap)" if cg[1] < 0 else "General test text by COMET-22",
                          p, "COMET-22 on FLORES_DEVTEST (0–1, higher is better)", fmt="{:.3f}"))
    # 9 baselines on FLORES_DEV
    bl = [r for r in runs if is_baseline(r)]
    if bl:
        p = panels_for(scores, [r for r in ["TG-00", "TG-10", BASE] if r in scores] + bl, "FLORES_DEV", "chrf++")
        charts.append(dotplot("External baseline: how Qwen compares with our models on the general dev set",
                              p, "chrF++ on FLORES_DEV (points, higher is better)",
                              note="Qwen was run through the team's LiteLLM server with thinking on; only the sets it "
                                   "translated completely are scored, chrF++ only. 'not measured' = no complete run."))

    fn = [
        "<b>Batch size.</b> TG-20's FLORES_DEVTEST, NTREX and GAZ_TEST outputs were decoded at batch 64 (eval-all on "
        "12-16); every other output, including TG-20's dev sets and all arms, at batch 32. Greedy decoding can differ "
        "very slightly between batch sizes (padding, bf16 rounding), so a few hundredths of a point between TG-20 and "
        "the arms on those test sets are not meaningful.",
        "<b>Bootstrap unit.</b> Gazette sets are resampled by document (whole Gazette issues), FLORES and NTREX by "
        "sentence. Document resampling gives wider, more honest intervals for Gazette, whose sentences within an issue "
        "are correlated; compare interval widths only within a set.",
        "<b>Wrong-language rate.</b> On Gazette it is ~14% for every model, including TG-20; this is largely an artifact "
        "of the language detector on legal text (titles, names, numbers, abbreviations), not real wrong-language "
        "output. It is computed on the model output only, never on the reference; use it to compare models, not as an "
        "absolute rate.",
        "<b>GAZ_TEST_NOVEL</b> equals GAZ_TEST for every model (the novel-only filter removes no rows), so it is not shown.",
        "<b>Missing models.</b> TG-00, TG-10 and TG-10-CD10 have only FLORES_DEV scores (from 12-01): eval-all did not "
        "finish them, so they have no Gazette, FLORES_DEVTEST or NTREX numbers and are not in the official ranking."
        + (f" Not available at all: {', '.join(missing)}." if missing else ""),
        "<b>Arms' scores</b> (TG-32…34) are the local copies from 12-11: the private HF repo is not readable without a "
        "token on this machine. Their outputs were not re-decoded by eval-all (already complete), so the numbers are the same.",
        "<b>Qwen</b> numbers are chrF++/BLEU on complete sets only (its stored scores.json covered a 20-sentence smoke run; "
        "COMET was not recomputed). Google Translate has not been run.",
    ]
    sel_html = selection_table(sel, tg31) if sel else "<p>final_selection.json not available.</p>"
    page = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
            f"initial-scale=1'><title>MK↔SQ TranslateGemma: evaluation results</title><style>{CSS}</style></head><body><main>",
            "<h1>MK↔SQ TranslateGemma: evaluation results</h1>",
            f"<p class='lead'>Generated {when}. Greedy decoding, native TranslateGemma prompt. chrF++ is the main metric "
            "(character overlap with the human reference, 0–100, higher is better); COMET-22 is a learned quality score "
            "(0–1, higher is better). Every whisker is a 95% bootstrap interval.</p>",
            "<h2>Summary</h2><section><ul class='sum'>" + "".join(f"<li>{x}</li>" for x in summary) + "</ul></section>",
            "<h2>Which model is best? (official select-best verdict)</h2><section>"
            "<p>Rule: highest mean chrF++ over the dev sets (FLORES_DEV + GAZ_DEV, both directions); models whose paired "
            "bootstrap interval against the leader includes zero are tied, and ties go to the highest mean COMET-22. "
            "Arms must keep FLORES_DEV within 1.0 chrF++ of TG-20 in both directions (retention). Test sets are report-only.</p>"
            + sel_html + "</section>",
            "<h2>Charts</h2><section>" + legend(runs) + "".join(c for c in charts if c) + "</section>",
            fast_section(fast) if fast else "",
            "<h2>Every number</h2><section>" + full_table(scores, runs) + "</section>",
            "<h2>Models and sources</h2><section>" + sources_table(scores, sources, missing) + "</section>",
            "<h2>Caveats</h2><section><ol class='fn'>" + "".join(f"<li>{x}</li>" for x in fn) + "</ol></section>",
            "</main></body></html>"]
    md = build_md(scores, sel, tg31, summary, fn, runs, sources, missing, when, fast)
    return "\n".join(page), md


def _strip(htmltext: str) -> str:
    import re

    t = re.sub(r"</?b>", "**", htmltext)
    t = re.sub(r"</?code>", "`", t)
    t = re.sub(r"<[^>]+>", "", t)
    return html.unescape(t)


def build_md(scores, sel, tg31, summary, fn, runs, sources, missing, when, fast=None) -> str:
    L = ["# MK↔SQ TranslateGemma: evaluation results", "",
         f"*Generated {when} by `python -m src.eval.results_report`. Charts: `results/report.html`. "
         "chrF++ (0–100) and COMET-22 (0–1): higher is better; brackets are 95% bootstrap intervals.*", "",
         "## Summary", ""]
    L += [f"- {_strip(x)}" for x in summary]
    if sel:
        L += ["", "## Which model is best? (official `select-best`)", "",
              f"**Selected: {sel['selected']}** ({sel['rule']}).", "",
              "| Rank | Model | Mean dev chrF++ | Mean dev COMET-22 | Δ vs TG-20 (paired 95% CI) | Tied | Retention |",
              "|---|---|---|---|---|---|---|"]
        for i, r in enumerate(sel["ranking"], 1):
            m = sel["models"][r]
            vs = m.get("vs_leader") or (tg31 if r == "TG-31-s1" else None)
            vs_t = f"{vs['delta']:+.2f} [{vs['ci95'][0]:+.2f}, {vs['ci95'][1]:+.2f}]" if vs else "—"
            ret = m.get("retention")
            ret_t = "—" if ret is None else ("passes" if ret["ok"] else "**fails**")
            tied = "leader" if r == sel["leader_chrf++"] else ("yes" if r in sel.get("tied", []) else "no")
            L.append(f"| {i} | {r}{' ← selected' if r == sel['selected'] else ''} | {m['chrf++']:.2f} | "
                     f"{m['comet22'] if m['comet22'] is not None else '—'} | {vs_t} | {tied} | {ret_t} |")
        if sel.get("missing"):
            L.append("")
            L.append("Not ranked (dev outputs incomplete): " + "; ".join(f"{r} lacks {', '.join(v)}"
                                                                        for r, v in sel["missing"].items()) + ".")
        if tg31:
            L.append("TG-31's paired interval is computed by results_report (select-best skips it: it fails retention).")
    for s, title in (("GAZ_TEST", "Legal test (GAZ_TEST, 10,166 sentences/direction, CI by document)"),
                     ("FLORES_DEVTEST", "General test (FLORES_DEVTEST, 1,012/direction)"),
                     ("NTREX", "General news test (NTREX, 1,997/direction)"),
                     ("FLORES_DEV", "General dev (FLORES_DEV, 997/direction)"),
                     ("GAZ_DEV", "Legal dev (GAZ_DEV, 1,000/direction, CI by document)")):
        rs = [r for r in runs if any(f"{s}.{d}" in scores[r].get("sets", {}) for d in DIRS)]
        if not rs:
            continue
        L += ["", f"## {title}", "", "| Model | mk→sq chrF++ | mk→sq COMET | sq→mk chrF++ | sq→mk COMET |", "|---|---|---|---|---|"]
        for r in rs:
            cells = []
            for d in DIRS:
                for m, f in (("chrf++", "{:.2f}"), ("comet22", "{:.4f}")):
                    v, lo, hi = val(scores[r], f"{s}.{d}", m)
                    cells.append("—" if v is None else (f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]" if lo is not None
                                                        else f.format(v)))
            L.append(f"| {label(r)} | " + " | ".join(cells) + " |")
    if fast:
        L += ["", "## Legal text by training stage (fast eval, fixed Gazette subset; compare only within this table)", "",
              "| Set | Dir. | Model | chrF++ [95% CI] | COMET-22 | Δ chrF++ vs TG-20 (paired) |", "|---|---|---|---|---|---|"]
        for set_name in ("GAZ_TEST_SUB", "GAZ_DEV"):
            for d in DIRS:
                for r in [m for m in ["TG-00", "TG-10", "TG-10-CD10", BASE, *ARMS] if m in fast]:
                    e = fast[r].get(f"{set_name}.{d}")
                    if not e:
                        continue
                    c1 = e.get("chrf++_ci95")
                    vs = (e.get("vs_TG-20") or {}).get("chrf++")
                    L.append(f"| {set_name} | {ARROW[d]} | {label(r)} | {e['chrf++']:.2f}"
                             + (f" [{c1[0]:.2f}, {c1[1]:.2f}]" if c1 else "") + f" | {e.get('comet22', '—')} | "
                             + (f"{vs['delta']:+.2f} [{vs['ci95'][0]:+.2f}, {vs['ci95'][1]:+.2f}]" if vs else "—") + " |")
    L += ["", "## Models and sources", "", "| Model | Scores from |", "|---|---|"]
    L += [f"| {label(r)} | {sources.get(r, 'results/ (local)')} |" for r in runs]
    L += [f"| {r} | **missing** |" for r in missing]
    L += ["", "## Caveats", ""] + [f"{i}. {_strip(x)}" for i, x in enumerate(fn, 1)] + [""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true", help="skip the Hub; rebuild from results/ as it is")
    a = ap.parse_args()
    sources, missing, dev = ({}, [], {}) if a.offline else fetch()
    if not a.offline:
        sources.update(baselines())
    scores = load()
    if not scores:
        raise SystemExit("no results/*-scores.json")
    sel_f = RESULTS / "final_selection.json"
    sel = json.loads(sel_f.read_text()) if sel_f.exists() else None
    tg31 = paired_tg31(dev) if dev else None
    cache = RESULTS / ".tg31_vs_tg20.json"  # keeps --offline rebuilds identical without the hyps
    if tg31:
        cache.write_text(json.dumps(tg31) + "\n")
    elif cache.exists():
        tg31 = json.loads(cache.read_text())
    fast = (fetch_fast() if not a.offline else None) or load_fast()
    page, md = build(scores, sel, tg31, sources, missing, fast)
    (RESULTS / "report.html").write_text(page, encoding="utf-8")
    (RESULTS / "RESULTS.md").write_text(md, encoding="utf-8")
    print(f"{len(scores)} models -> results/report.html, results/RESULTS.md")


if __name__ == "__main__":
    main()
