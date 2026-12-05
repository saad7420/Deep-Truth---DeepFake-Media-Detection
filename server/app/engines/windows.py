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
            fallback_note = None
            if ir is None and expected == "av" and "video" in run.inferences:
                # The soundtrack could not be scored (empty or undecodable
                # track, missing audio checkpoint, or a soundtrack much
                # shorter than the picture). The frames were still analysed,
                # so report the video verdict rather than discarding it.
                expected, ir = "video", run.inferences["video"]
                fallback_note = ("Audio-visual fusion was not possible ("
                                 + ("; ".join(run.warnings) or "audio branch unavailable")
                                 + "). This verdict is based on the video frames only.")
            if ir is None:
                return neutral_result(self.modality, "; ".join(run.warnings) or f"Missing {expected} ensemble")
            evidence = {k:ir[k] for k in ("window_starts","threshold","decision_score","decision_cutoff",
                                          "audio_score","video_score","sample_rate","rationale","verdict_label") if k in ir}
            if fallback_note:
                evidence["fallback"] = "video_only"
                evidence["note"] = fallback_note
                if "audio" in run.inferences:
                    evidence["audio_score"] = run.inferences["audio"]["trust_score"]
            evidence.update(per_checkpoint=ir["per_model"], policy=expected, verdict=ir["verdict"],
                            artifact_map=publish(ir.get("artifact_map")))
            version = {"av":"av-gaussian-v1","audio":"wavlm-four-checkpoint-v1","video":"vivit-six-checkpoint-v1"}
            return EngineResult(self.modality, ir["trust_score"], 1-ir["trust_score"], ir["confidence"],
                                evidence, version[expected])
        except Exception as exc:
            log.exception("%s inference failed", kind)
            return neutral_result(self.modality, str(exc))
