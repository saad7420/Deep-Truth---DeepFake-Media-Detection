"""Window sampling and audio-visual fallback (Phase 2: bugs #3 and #4).

Synthetic clips are generated with FFmpeg at test time, so no media files
need to be shipped. Model inference is replaced by small fakes: these tests
check the plumbing around the models, not the models themselves.
"""
import dataclasses
import shutil
import subprocess
from pathlib import Path

import pytest

from conftest import load_pipeline_package

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    video = ["-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=12"]
    enc = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    _ffmpeg(*video, "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            *enc, "-c:a", "aac", d / "short_audio.mp4")
    _ffmpeg(*video, "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
            *enc, "-c:a", "aac", "-shortest", d / "full_audio.mp4")
    _ffmpeg(*video, *enc, d / "silent.mp4")
    return d


def _prepare(path, wanted=None, has_audio=None):
    load_pipeline_package()
    from deeptruth_pipeline.demux import probe
    from deeptruth_pipeline.preprocessors.windows import prepare
    info = probe(Path(path))
    if has_audio is not None:
        info = dataclasses.replace(info, has_audio=has_audio)
    wanted = wanted or (["video", "audio"] if info.has_audio else ["video"])
    return prepare(Path(path), info, wanted)


def test_bug3_short_soundtrack_no_longer_truncates_the_video(clips):
    """12 s of video with 1 s of audio used to give ONE window over 0-4 s."""
    d = _prepare(clips / "short_audio.mp4")
    assert len(d["starts"]) == 4 and d["starts"][-1] == pytest.approx(8.0)
    assert list(d["audio_starts"]) == [0.0]
    assert len(d["samples"]) == 1


def test_matching_durations_share_one_timeline(clips):
    d = _prepare(clips / "full_audio.mp4")
    assert list(d["starts"]) == list(d["audio_starts"])
    assert len(d["starts"]) == 4


def test_silent_video_still_produces_video_windows(clips):
    d = _prepare(clips / "silent.mp4")
    assert len(d["starts"]) == 4 and "samples" not in d


def test_bug4_undecodable_audio_does_not_sink_the_video(clips):
    """Claim an audio track that is not there: decoding fails, video survives."""
    d = _prepare(clips / "silent.mp4", wanted=["video", "audio"], has_audio=True)
    assert "audio_error" in d and len(d["starts"]) == 4
    assert d["full"].shape[0] == 4


def test_audio_only_request_still_fails_loudly(clips):
    with pytest.raises(ValueError):
        _prepare(clips / "silent.mp4", wanted=["audio"], has_audio=True)


class _FakeInferencer:
    def __init__(self, modality, key):
        self.modality, self.key = modality, key

    def supports(self, kind):
        return True

    def predict(self, media_key, pre, **opts):
        from deeptruth_pipeline.inferencers.base import InferenceResult
        if self.modality == "audio" and "samples" not in pre:
            raise ValueError(pre.get("audio_error", "no audio"))
        starts = list(pre.get(self.key, pre["starts"]))
        return InferenceResult(media_key, self.modality, 0.3, "REAL", 1.0,
                               {f"{self.modality}_model": 0.3}, "fake",
                               {"features": {f"{self.modality}_x": 0.0},
                                "window_starts": starts})


def _pipeline():
    pkg = load_pipeline_package()
    from deeptruth_pipeline.storage import CacheStore
    p = pkg.Pipeline(store=CacheStore())
    p.registry.replace_inferencer("video", _FakeInferencer("video", "starts"))
    p.registry.replace_inferencer("audio", _FakeInferencer("audio", "audio_starts"))
    return p


def test_pipeline_skips_av_fusion_instead_of_crashing_on_mismatch(clips):
    """The pipeline used to raise 'Audio and video timelines differ'."""
    r = _pipeline().analyze(clips / "short_audio.mp4", media_kind_hint="video", force=True)
    assert {"video", "audio"} <= set(r.inferences)
    assert "av" not in r.inferences
    assert any("durations differ" in w for w in r.warnings)


def test_window_engine_falls_back_to_video_only(monkeypatch, clips):
    """BUG #4: with no 'av' result the whole video verdict was discarded."""
    import app.engines.windows as we
    from app.engines.base import EngineInput
    monkeypatch.setattr(we, "get_pipeline", _pipeline)
    monkeypatch.setattr(we, "publish", lambda rec: None)
    res = we.WindowEngine.__new__(type("V", (we.WindowEngine,), {"modality": "visual"}))
    out = res.analyze(EngineInput("k", "visual", str(clips / "short_audio.mp4")))
    assert out.confidence > 0, out.evidence
    assert out.evidence["fallback"] == "video_only"
    assert out.model_version == "vivit-six-checkpoint-v1"
    assert "video frames only" in out.evidence["note"]
