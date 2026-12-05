"""Re-run media whose origin is known through the full server analysis path.

Calls app.services.analyser.run_analysis(), the same function the Celery
worker calls, so the result includes every checkpoint row, the fused verdict
and the SRM supplementary row. Used for report Functional Testing 4, where the
same three files were run at the 60% stage.

    python tests/e2e_known_media.py --out known.json image:<path> video:<path> ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TMP = Path(tempfile.mkdtemp(prefix="dt-known-"))
os.environ.update(
    DEEPTRUTH_CACHE=str(TMP / "cache"), DEEPTRUTH_LOGS=str(TMP / "logs"),
    DB_PATH=str(TMP / "unused.db"), UPLOAD_DIR=str(TMP / "uploads"),
    ARTIFACT_DIR=str(TMP / "artifacts"),
)
os.environ.setdefault("DEEPTRUTH_CHECKPOINTS", str(ROOT / "checkpoints" / "videos_checkpoints"))
os.environ.setdefault("DEEPTRUTH_IMAGE_CHECKPOINTS", str(ROOT / "checkpoints" / "images_checkpoints"))
os.environ.setdefault("DEEPTRUTH_TRAIN_PIPELINE", str(ROOT / "train_pipeline" / "deeptruth_train.py"))
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(HERE))

KEEP = ("verdict", "verdict_label", "agreement", "fallback", "audio_score",
        "video_score", "decision_score", "decision_cutoff", "p_fake", "signal")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("items", nargs="+", help="media_type:path")
    args = ap.parse_args()

    from app.services.analyser import run_analysis

    results = []
    for item in args.items:
        media_type, path = item.split(":", 1)
        if media_type not in ("image", "video", "audio") or not Path(path).is_file():
            print(f"ERROR: not a usable 'type:path' item: {item!r}", flush=True)
            return 2
        started = time.time()
        risk, _, status, rows = asyncio.run(run_analysis("known-media", media_type, path))
        entry = {"file": Path(path).name, "media_type": media_type,
                 "seconds": round(time.time() - started, 1),
                 "risk": risk, "status": status, "rows": []}
        for r in rows:
            d = json.loads(r.get("details") or "{}")
            entry["rows"].append({"model": r["model_name"], "score": r["confidence"],
                                  "label": r["label"],
                                  **{k: d[k] for k in KEEP if k in d}})
        print(json.dumps(entry), flush=True)
        results.append(entry)

    print("\nSummary")
    for e in results:
        print(f"  {e['file'][:40]:<40} {e['seconds']:>6.1f} s  risk={e['risk']:6.2f}  {e['status']}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))
    # A neutral "No usable score" fused row means the engine produced nothing.
    unusable = [e for e in results if e["status"] == "failed" or any(
        r["label"] == "No usable score" for r in e["rows"] if "fused" in r["model"])]
    return 1 if unusable else 0


if __name__ == "__main__":
    sys.exit(main())
