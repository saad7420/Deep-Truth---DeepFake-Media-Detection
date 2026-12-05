"""End-to-end model run on the sample media in TEST/ (slow: about 10 minutes on CPU).

Runs the real checkpoints through Pipeline.analyze() exactly as the worker
does, with a fresh preprocessing cache, and prints one JSON line per file
plus a summary. It reports what the models said; it does not assert a
ground truth, because the sample files are demonstration media.

    python tests/e2e_models.py [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ["DEEPTRUTH_CACHE"] = tempfile.mkdtemp(prefix="dt-e2e-cache-")
os.environ["DEEPTRUTH_LOGS"] = tempfile.mkdtemp(prefix="dt-e2e-logs-")
os.environ.setdefault("DEEPTRUTH_CHECKPOINTS", str(ROOT / "checkpoints" / "videos_checkpoints"))
os.environ.setdefault("DEEPTRUTH_IMAGE_CHECKPOINTS", str(ROOT / "checkpoints" / "images_checkpoints"))
os.environ.setdefault("DEEPTRUTH_TRAIN_PIPELINE", str(ROOT / "train_pipeline" / "deeptruth_train.py"))
sys.path.insert(0, str(HERE))
from conftest_loader import load_pipeline_package  # noqa: E402

CASES = [("TEST/image.jpeg", "image", ["image"]),
         ("TEST/audio.wav", "audio", ["audio"]),
         ("TEST/video.mp4", "video", None)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    pipeline = load_pipeline_package().Pipeline()
    results, failures = [], 0
    for rel, kind, modalities in CASES:
        started = time.time()
        entry = {"file": rel, "kind": kind}
        try:
            run = pipeline.analyze(ROOT / rel, media_kind_hint=kind, modalities=modalities)
            entry["seconds"] = round(time.time() - started, 1)
            entry["warnings"] = run.warnings
            entry["results"] = {
                name: {"score": round(r["trust_score"], 4), "verdict": r["verdict"],
                       "label": r.get("verdict_label"),
                       "per_checkpoint": {k: round(v, 4) for k, v in r["per_model"].items()}}
                for name, r in run.inferences.items()}
            if not run.inferences:
                failures += 1
        except Exception as exc:  # noqa: BLE001 — report and continue
            entry["error"] = f"{type(exc).__name__}: {exc}"
            failures += 1
        print(json.dumps(entry), flush=True)
        results.append(entry)

    print("\nSummary")
    for e in results:
        if "error" in e:
            print(f"  {e['file']:<18} ERROR  {e['error']}")
            continue
        final = e["results"].get("av") or next(iter(e["results"].values()))
        print(f"  {e['file']:<18} {e['seconds']:>6.1f} s  score={final['score']:.3f}  {final['label']}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
