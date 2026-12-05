"""Top-level orchestrator.

Pipeline.analyze(path)         direct synchronous call
make_queue(pipeline)           wraps the pipeline behind a Task abstraction

For each call:
  1. ffprobe inspection -> MediaInfo (kind, duration, ...)
  2. compute media_key from file bytes
  3. for each modality wanted: preprocessor.run() then inferencer.predict()
  4. assemble AnalyzeResult
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path

from .demux import probe, MediaInfo
from .registry import Registry
from .preprocessors.windows import WindowPreprocessor
from .fitted_heads import REPORTING_THRESHOLD, av_score, score_verdict
from .storage import CacheStore, CacheRecord, media_key_from_file
from .task_queue import InMemoryQueue, Task
from .inferencers.base import InferenceResult

log = logging.getLogger(__name__)


@dataclass
class AnalyzeResult:
    media_key: str
    media_info: dict
    inferences: dict[str, dict] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class Pipeline:
    def __init__(self, registry: Registry | None = None,
                 store: CacheStore | None = None):
        self.store = store or CacheStore()
        self.registry = registry or Registry(store=self.store)

    def analyze(self, path: str | Path, *,
                media_kind_hint: str | None = None,
                modalities: list[str] | None = None,
                threshold: float | None = None,
                force: bool = False) -> AnalyzeResult:
        path = Path(path).resolve()
        if not path.exists():
            raise FileNotFoundError(path)

        info = probe(path)
        kind = media_kind_hint or info.kind
        log.info(f"analyze: {path.name}  kind={kind}  "
                 f"duration={info.duration_seconds}  "
                 f"has_audio={info.has_audio}")

        media_key = media_key_from_file(path)
        rec = self.store.load(media_key) or CacheRecord(
            media_key=media_key,
            source_path=str(path),
            media_kind=kind,
            duration_seconds=info.duration_seconds,
        )
        self.store.save(rec)

        wanted = modalities or self._default_modalities(info)
        result = AnalyzeResult(media_key=media_key,
                               media_info=_info_to_dict(info))

        windows = None
        for modality in wanted:
            pre = self.registry.preprocessor_for(modality)
            inf = self.registry.inferencer_for(modality)
            if not pre or not inf:
                result.warnings.append(f"no handler for modality '{modality}'")
                continue

            try:
                if isinstance(pre, WindowPreprocessor):
                    if windows is None:
                        shared = [m for m in wanted if self.registry.preprocessor_for(m) is pre]
                        windows = pre.run(path, media_key, rec, force=force, modalities=shared)
                    preprocessed = windows
                else:
                    preprocessed = pre.run(path, media_key, rec, force=force)
            except NotImplementedError as e:
                result.warnings.append(f"{modality} preprocessor not ready: {e}")
                continue
            except Exception as e:
                result.warnings.append(f"{modality} preprocessing failed: {e}")
                log.exception(f"{modality} preprocessing failed")
                continue

            try:
                options = {} if threshold is None else {"threshold": threshold}
                ir: InferenceResult = inf.predict(media_key, preprocessed, **options)
                result.inferences[modality] = _ir_to_dict(ir)
            except NotImplementedError as e:
                result.warnings.append(f"{modality} inferencer not ready: {e}")
            except Exception as e:
                result.warnings.append(f"{modality} inference failed: {e}")
                log.exception(f"{modality} inference failed")

        if {"audio", "video"}.issubset(result.inferences):
            audio, video = (result.inferences[k] for k in ("audio", "video"))
            if "features" in audio and "features" in video                     and audio["window_starts"] != video["window_starts"]:
                # The soundtrack and the picture cover different spans (e.g.
                # 1 s of audio on a 12 s clip). The AV head compares the same
                # seconds of both streams, so it cannot be applied; each
                # stream keeps its own score instead. This used to raise and
                # discard the whole analysis.
                result.warnings.append(
                    "audio and video durations differ; audio-visual fusion "
                    "skipped and the streams were scored separately")
            elif "features" in audio and "features" in video:
                score, evidence = av_score({**audio["features"], **video["features"]})
                verdict, label = score_verdict(score, threshold)
                result.inferences["av"] = _ir_to_dict(InferenceResult(
                    media_key, "av", score, verdict, 1.0,
                    {**video["per_model"], **audio["per_model"]},
                    "The Gaussian ensemble compared the audio and visual checkpoint scores with originals and three types of edits.",
                    {**evidence, "verdict_label": label, "threshold": REPORTING_THRESHOLD if threshold is None else threshold, "window_starts": audio["window_starts"],
                     "audio_score": audio["trust_score"], "video_score": video["trust_score"],
                     "artifact_map": video.get("artifact_map")}))
        return result

    def _default_modalities(self, info: MediaInfo) -> list[str]:
        """Which modalities to run when the caller does not say.

        A video carrying an audio track gets both branches. A face swap and a
        cloned voice are independent manipulations — a clip can be visually
        untouched but carry synthesised speech, and analysing only the frames
        would report it clean.

        The server's VisualForensicsEngine leaves `modalities` unspecified, so
        a video case with sound runs both branches and the audio-visual head.
        """
        if info.kind == "video":
            return ["video", "audio"] if info.has_audio else ["video"]
        if info.kind == "audio":
            return ["audio"]
        if info.kind == "image":
            return ["image"]
        return []


def _info_to_dict(info: MediaInfo) -> dict:
    d = asdict(info)
    d["path"] = str(d["path"])
    return d


def _ir_to_dict(ir: InferenceResult) -> dict:
    return {
        "modality":    ir.modality,
        "trust_score": ir.trust_score,
        "verdict":     ir.verdict,
        "confidence":  ir.confidence,
        "per_model":   ir.per_model,
        "rationale":   ir.rationale,
        **ir.extra,
    }


def make_queue(pipeline: Pipeline, async_workers: int = 0) -> InMemoryQueue:
    """Wrap a Pipeline behind the Task interface. async_workers=0 runs inline."""
    def runner(task: Task):
        task.stage = "analyzing"
        opts = task.options or {}
        result = pipeline.analyze(
            task.media_path,
            media_kind_hint=task.media_kind_hint,
            modalities=opts.get("modalities"),
            threshold=opts.get("threshold"),
            force=opts.get("force", False),
        )
        task.result = asdict(result)

    return InMemoryQueue(runner=runner, async_workers=async_workers)
