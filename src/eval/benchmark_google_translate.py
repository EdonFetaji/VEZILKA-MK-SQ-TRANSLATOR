"""Benchmark Google Translate on FLORES / NTREX, scored exactly like our models (``scores.json``).

    export GOOGLE_TRANSLATE_API_KEY=...                       # v2 (Basic, NMT): API key
    uv run python -m src.eval.benchmark_google_translate --dry-run     # characters + cost estimate, no calls
    uv run python -m src.eval.benchmark_google_translate               # FLORES_DEV, FLORES_DEVTEST, NTREX

    # v3 (Advanced): gcloud auth (or $GOOGLE_ACCESS_TOKEN), model nmt or llm
    uv run python -m src.eval.benchmark_google_translate --api v3 --project <gcp-project> --model nmt
    uv run python -m src.eval.benchmark_google_translate --api v3 --project <gcp-project> --model llm --location us-central1

Same rows as ``src.eval.decode`` (same loaders, splits, order), both directions. Writes
``runs/<RUN>/eval/final/hyps.<SET>.<dir>.jsonl`` in the decode schema, then the same pipeline as
``training_pipeline.evaluate_model``: COMET-22 (isolated env), OpenLID, ``report.score_dir`` with
``N_BOOT_REPORT`` resamples, then ``scores.json`` (also copied to ``results/<RUN>-scores.json``). ``<RUN>`` defaults to ``GT-v2`` / ``GT-v3-nmt`` / ``GT-v3-llm``.

Translations are cached per file: an existing complete ``hyps`` file is not re-translated (re-runs
don't pay twice); ``--force`` redoes them. Plain-text mode (no HTML escaping), one segment per entry.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from src.eval.decode import DERIVED, DIRECTIONS, SETS, load_rows

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETS = ["FLORES_DEV", "FLORES_DEVTEST", "NTREX"]
V2_URL = "https://translation.googleapis.com/language/translate/v2"
V3_URL = "https://translation.googleapis.com/v3/projects/{project}/locations/{location}:translateText"
V3_MODELS = {"nmt": "general/nmt", "llm": "general/translation-llm"}
#: per request: segments, characters (v2 recommends <= 5k chars/request; v3 allows 30k codepoints).
LIMITS = {"v2": (128, 5000), "v3": (1024, 30000)}
USD_PER_M_CHARS = 20.0  # list price for NMT (v2 and v3); the LLM model is priced differently


class Google:
    def __init__(self, api: str, model: str, project: str | None, location: str) -> None:
        self.api, self.model, self.project, self.location = api, model, project, location
        self.http = httpx.Client(timeout=120)
        if api == "v2":
            key = os.environ.get("GOOGLE_TRANSLATE_API_KEY")
            if not key:
                raise SystemExit("set GOOGLE_TRANSLATE_API_KEY (v2), or use --api v3")
            self.http.headers["X-goog-api-key"] = key
        else:
            if not project:
                raise SystemExit("--project is required for --api v3")
            self._auth()

    def _auth(self) -> None:
        token = os.environ.get("GOOGLE_ACCESS_TOKEN")
        if not token:
            if not shutil.which("gcloud"):
                raise SystemExit("v3 needs $GOOGLE_ACCESS_TOKEN or gcloud (gcloud auth login)")
            token = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True,
                                   check=True).stdout.strip()
        self.http.headers["Authorization"] = f"Bearer {token}"
        self.http.headers["x-goog-user-project"] = self.project

    def _request(self, texts: list[str], src: str, tgt: str) -> list[str]:
        if self.api == "v2":
            r = self.http.post(V2_URL, json={"q": texts, "source": src, "target": tgt, "format": "text"})
            r.raise_for_status()
            return [t["translatedText"] for t in r.json()["data"]["translations"]]
        model = f"projects/{self.project}/locations/{self.location}/models/{V3_MODELS[self.model]}"
        r = self.http.post(V3_URL.format(project=self.project, location=self.location),
                           json={"contents": texts, "mimeType": "text/plain", "sourceLanguageCode": src,
                                 "targetLanguageCode": tgt, "model": model})
        r.raise_for_status()
        return [t["translatedText"] for t in r.json()["translations"]]

    def translate(self, texts: list[str], src: str, tgt: str, tries: int = 6) -> list[str]:
        for k in range(tries):
            try:
                out = self._request(texts, src, tgt)
                if len(out) != len(texts):
                    raise ValueError(f"got {len(out)} translations for {len(texts)} segments")
                return out
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                if code == 401 and self.api == "v3" and not os.environ.get("GOOGLE_ACCESS_TOKEN"):
                    self._auth()  # token expired
                elif code not in (429, 500, 502, 503, 504) or k == tries - 1:
                    raise SystemExit(f"Google API error {code}: {e.response.text[:500]}") from None
            except httpx.TransportError:
                if k == tries - 1:
                    raise
            time.sleep(2**k)
        raise RuntimeError("unreachable")


def batches(texts: list[str], max_n: int, max_chars: int) -> list[list[int]]:
    out, cur, chars = [], [], 0
    for i, t in enumerate(texts):
        if cur and (len(cur) >= max_n or chars + len(t) > max_chars):
            out.append(cur)
            cur, chars = [], 0
        cur.append(i)
        chars += len(t)
    return out + [cur] if cur else out


def complete(path: Path, n: int) -> bool:
    if not path.exists():
        return False
    rows = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return len(rows) == n


def translate_set(g: Google, rows: list[dict[str, Any]], direction: str, path: Path) -> dict[str, Any]:
    src, tgt = direction.split("-")
    texts = [r[src] for r in rows]
    hyps = [""] * len(rows)
    todo = [i for i, t in enumerate(texts) if t.strip()]  # empty source -> empty hyp, not sent
    max_n, max_chars = LIMITS[g.api]
    for b in batches([texts[i] for i in todo], max_n, max_chars):
        idx = [todo[j] for j in b]
        for i, h in zip(idx, g.translate([texts[i] for i in idx], src, tgt), strict=True):
            hyps[i] = h.strip()
    with path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"i": i, "id": r["id"], "src": r[src], "ref": r[tgt], "hyp": hyps[i],
                                "src_tokens": None, "hyp_tokens": None, "hit_limit": False},
                               ensure_ascii=False) + "\n")
    return {"file": path.name, "n": len(rows), "chars": sum(len(texts[i]) for i in todo)}


def score(run_id: str, out: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """COMET → OpenLID → metrics → ``scores.json``, as ``training_pipeline.evaluate_model`` does."""
    from src.eval import report
    from src.eval.metrics import N_BOOT_REPORT, load_lid
    from training_pipeline import COMET_PKG, _git_sha

    hyps = sorted(str(p) for p in out.glob("hyps.*.jsonl"))
    if shutil.which("uv"):
        cmd = ["uv", "run", "--isolated", "--no-project", "--python", "3.12", "--with", COMET_PKG,
               "--with", "setuptools<81", "python", str(ROOT / "src" / "eval" / "comet_score.py"), *hyps]
        if subprocess.run(cmd, cwd=ROOT, check=False).returncode != 0:
            print("WARNING: COMET failed (see *.comet.json); other metrics still written")
    else:
        print("WARNING uv not found: COMET skipped")
    try:
        lid = load_lid()
    except Exception as e:  # noqa: BLE001 (wrong-language rate then reported as unavailable)
        print(f"WARNING OpenLID unavailable ({type(e).__name__}: {e})")
        lid = None
    try:
        from src.eval.terms import load_lexicon

        lexicon = load_lexicon()
    except Exception as e:  # noqa: BLE001 (term success then reported as unavailable)
        print(f"WARNING lexicon unavailable ({type(e).__name__}); term success skipped")
        lexicon = None
    scores = report.score_dir(out, lid, n_boot=N_BOOT_REPORT, lexicon=lexicon)
    scores = {"run_id": run_id, "point": out.name, "model": meta["system"], "revision": None, "step": None,
              "decoding": meta["decoding"], "decode_seconds": meta["seconds"], "git": _git_sha(),
              "created": datetime.now(UTC).isoformat(timespec="seconds"), **scores}
    text = json.dumps(scores, indent=2, ensure_ascii=False) + "\n"
    (out / "scores.json").write_text(text, encoding="utf-8")
    copy = ROOT / "results" / f"{run_id}-scores.json"  # next to the TG-* scores
    copy.parent.mkdir(exist_ok=True)
    copy.write_text(text, encoding="utf-8")
    print(f"{run_id}: wrote {out / 'scores.json'} and {copy}")
    for key, m in report.flat(scores).items():
        print(f"  {key:<20} " + "  ".join(f"{k} {m[k]:.4g}" for k in report.HEADLINE if k in m))
    return scores


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", choices=["v2", "v3"], default="v2")
    ap.add_argument("--model", choices=sorted(V3_MODELS), default="nmt", help="v3 only")
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"), help="v3: GCP project id")
    ap.add_argument("--location", default="global", help="v3 (the llm model needs a region, e.g. us-central1)")
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS, choices=sorted(set(SETS) - set(DERIVED)))
    ap.add_argument("--run", default=None, help="run id (default GT-v2 / GT-v3-nmt / GT-v3-llm)")
    ap.add_argument("--out", type=Path, default=None, help="default runs/<RUN>/eval/final")
    ap.add_argument("--limit", type=int, default=None, help="first N rows per set (smoke test)")
    ap.add_argument("--force", action="store_true", help="re-translate even if hyps files exist")
    ap.add_argument("--no-score", action="store_true", help="translate only")
    ap.add_argument("--dry-run", action="store_true", help="count characters and estimate cost; no API calls")
    a = ap.parse_args(argv)

    run_id = a.run or ("GT-v2" if a.api == "v2" else f"GT-v3-{a.model}")
    out = a.out or ROOT / "runs" / run_id / "eval" / "final"
    data = {name: load_rows(name, a.limit) for name in a.sets}
    chars = sum(len(r[d.split("-")[0]]) for rows in data.values() for r in rows for d in DIRECTIONS)
    print(f"{run_id}: {sum(map(len, data.values())) * 2} segments, {chars:,} characters "
          f"(~${chars / 1e6 * USD_PER_M_CHARS:.2f} at ${USD_PER_M_CHARS:.0f}/M chars before the free tier)")
    if a.dry_run:
        return 0

    g = Google(a.api, a.model, a.project, a.location)
    out.mkdir(parents=True, exist_ok=True)
    t0, files = time.monotonic(), {}
    for name, rows in data.items():
        for d in DIRECTIONS:
            path = out / f"hyps.{name}.{d}.jsonl"
            if complete(path, len(rows)) and not a.force:
                print(f"{name}.{d}: cached ({path.name})")
                files[f"{name}.{d}"] = {"file": path.name, "n": len(rows), "cached": True}
                continue
            files[f"{name}.{d}"] = translate_set(g, rows, d, path)
            print(f"{name}.{d}: {len(rows)} segments translated")
    system = ("Google Cloud Translation v2 (Basic, NMT)" if a.api == "v2"
              else f"Google Cloud Translation v3 ({V3_MODELS[a.model]}, {a.location})")
    meta = {"system": system, "decoding": {"engine": system, "format": "text/plain",
                                           "segments": "one per entry, sentence-level"},
            "files": files, "seconds": round(time.monotonic() - t0, 1),
            "created": datetime.now(UTC).isoformat(timespec="seconds")}
    (out / "decode.json").write_text(json.dumps(meta, indent=2) + "\n")
    if not a.no_score:
        score(run_id, out, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
