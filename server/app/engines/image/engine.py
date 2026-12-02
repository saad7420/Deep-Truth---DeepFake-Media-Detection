"""
M7b — Image Forensics Engine, backed by `deeptruth_pipeline`.

Before the merge this slot did not exist: the server's vendored copy of the
pipeline had only a stubbed ImageInferencer, so analyser.py returned a hard
"inconclusive / not implemented" row for every image case. The pipeline now
ships a real image path, and this engine is the adapter for it.

What runs underneath (deeptruth_pipeline/inferencers/image.py):

  * Eight ViT-B/16 + LoRA checkpoints under images_checkpoints/, discovered
    as image_<slug>_lora_best. Five are "generalist" (AI-generated image
    detection across content types), three are face-specialists.
  * image_ffpp_facecrop is fed the MTCNN crop; the other seven see the whole
    224x224 image. If no face is found, the crop branch is skipped and the
    face group is down-weighted by ensemble policy rather than dropped.
  * XGBoost scores the raw logit margins and face-present flag.

Same contract as the visual engine: `inp.artifact_path` is the original
uploaded file, and preprocessing happens inside the pipeline (with its own
on-disk cache), not in M4.
"""
from __future__ import annotations

import logging
from pathlib import Path

from app._dtp import get_pipeline
from ..artifacts import publish as publish_artifact_map
from ..base import Engine, EngineInput, EngineResult, neutral_result

log = logging.getLogger(__name__)


class ImageForensicsEngine(Engine):
    modality = "image"

    def analyze(self, inp: EngineInput) -> EngineResult:
        try:
            pipeline = get_pipeline()
            result = pipeline.analyze(Path(inp.artifact_path),
                                      media_kind_hint="image",
                                      modalities=["image"])
        except Exception as e:
            log.exception("[M7b] image analysis failed")
            return neutral_result("image", f"ImageForensicsEngine failed: {e}")

        ir = result.inferences.get("image")
        if ir is None:
            reason = "; ".join(result.warnings) or "no image inference produced"
            return neutral_result("image", reason)

        trust = ir["trust_score"]
        if trust != trust:  # NaN — no checkpoint produced a usable score
            return neutral_result("image", ir.get("rationale",
                                                  "image ensemble returned NaN"))

        return EngineResult(
            modality="image",
            fake_prob=float(trust),
            real_prob=float(1.0 - trust),
            confidence=float(ir["confidence"]),
            evidence={
                "rationale":       ir.get("rationale"),
                "per_checkpoint":  ir.get("per_model"),
                "per_model_role":  ir.get("per_model_role"),
                "policy":          ir.get("policy"),
                "verdict":         ir.get("verdict"),
                "verdict_label":   ir.get("verdict_label"),
                "generalist_avg":  ir.get("generalist_avg"),
                "face_avg":        ir.get("face_avg"),
                "face_detected":   ir.get("face_detected"),
                "face_trusted":    ir.get("face_trusted"),
                "n_generalist":    ir.get("n_generalist"),
                "n_face":          ir.get("n_face"),
                "skipped":         ir.get("skipped"),
                # Carried through so the exported report can state the
                # decision threshold; a verdict without it is unreproducible.
                "threshold":       ir.get("threshold"),
                # M7 FE-3. `artifact_map` carries the overlay URL plus the
                # region summary and, importantly, whether the evidence was
                # localised at all — see the report UI, which says so rather
                # than implying a region that does not exist.
                "artifact_map":    publish_artifact_map(ir.get("artifact_map")),
            },
            model_version="vit-b16-xgboost-v1",
        )
