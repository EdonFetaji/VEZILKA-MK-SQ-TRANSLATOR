"""COMET-22 segment scores for decoded outputs, run in an isolated environment.

unbabel-comet needs numpy<2 and transformers<5, which the training environment cannot have, so the
orchestrator runs this file on its own (it imports nothing from ``src``)::

    uv run --isolated --no-project --python 3.12 --with unbabel-comet==2.2.7 \
        python src/eval/comet_score.py runs/TG-10/eval/final/hyps.FLORES_DEV.mk-sq.jsonl ...

For each ``hyps.*.jsonl`` it writes ``*.comet.json``: ``{"model", "system", "segments", "device"}``, or
``{"error": ...}``. GPU if this environment's torch can run on it, else CPU.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

MODEL = "Unbabel/wmt22-comet-da"


def main(paths: list[str]) -> int:
    try:
        import torch
        from comet import download_model, load_from_checkpoint

        model = load_from_checkpoint(download_model(MODEL))
    except Exception as e:  # noqa: BLE001 (reported per file; scoring goes on without COMET)
        for p in paths:
            Path(p).with_suffix(".comet.json").write_text(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        traceback.print_exc()
        return 1
    status = 0
    for p in paths:
        out = Path(p).with_suffix(".comet.json")
        try:
            with open(p, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            data = [{"src": r["src"], "mt": r["hyp"], "ref": r["ref"]} for r in rows]
            device, pred = "cpu", None
            if torch.cuda.is_available():
                try:
                    pred = model.predict(data, batch_size=32, gpus=1, progress_bar=False)
                    device = "cuda"
                except Exception:  # noqa: BLE001 (e.g. no kernels for this GPU in this torch build)
                    traceback.print_exc()
            if pred is None:
                # comet 2.2.7 sets multiprocessing_context="fork" whenever MPS exists (macOS), which torch
                # rejects with num_workers=0 (the CPU default); one worker avoids that, elsewhere keep 0.
                workers = 1 if torch.backends.mps.is_available() else None
                pred = model.predict(data, batch_size=32, gpus=0, progress_bar=False, num_workers=workers)
            out.write_text(json.dumps({"model": MODEL, "system": float(pred.system_score),
                                       "segments": [float(s) for s in pred.scores], "device": device}))
            print(f"{p}: COMET-22 {pred.system_score:.4f} ({device})")
        except Exception as e:  # noqa: BLE001
            out.write_text(json.dumps({"error": f"{type(e).__name__}: {e}"}))
            traceback.print_exc()
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
