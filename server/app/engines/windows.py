"""Adapter from the shared window pipeline to the case/report API."""
from pathlib import Path
import logging

from app._dtp import get_pipeline
from .artifacts import publish
from .base import Engine, EngineResult, neutral_result

log = logging.getLogger(__name__)

class WindowEngine(Engine):
    def analyze(self, inp):
        kind = "video" if self.modality == "visual" else "audio"
        try:
            run = get_pipeline().analyze(Path(inp.artifact_path), media_kind_hint=kind,
                                         modalities=None if kind=="video" else ["audio"])
            expected = "av" if kind=="video" and run.media_info["has_audio"] else kind
            ir = run.inferences.get(expected)
            if ir is None:
                return neutral_result(self.modality, "; ".join(run.warnings) or f"Missing {expected} ensemble")
            evidence = {k:ir[k] for k in ("window_starts","threshold","decision_score","decision_cutoff",
                                          "audio_score","video_score","sample_rate","rationale","verdict_label") if k in ir}
            evidence.update(per_checkpoint=ir["per_model"], policy=expected, verdict=ir["verdict"],
                            artifact_map=publish(ir.get("artifact_map")))
            version = {"av":"av-gaussian-v1","audio":"wavlm-four-checkpoint-v1","video":"vivit-six-checkpoint-v1"}
            return EngineResult(self.modality, ir["trust_score"], 1-ir["trust_score"], ir["confidence"],
                                evidence, version[expected])
        except Exception as exc:
            log.exception("%s inference failed", kind)
            return neutral_result(self.modality, str(exc))
