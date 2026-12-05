"""Verdict bands, fusion decision and the confidence display (bug #5, Phase 3)."""
import json
import math
import re

import numpy as np
import pytest

from conftest import ROOT, load_pipeline_package


def _client_bands(path):
    text = (ROOT / "client" / path).read_text(encoding="utf-8")
    m = re.search(r"manipulated:\s*(\d+),\s*authentic:\s*(\d+)", text)
    return int(m.group(1)), int(m.group(2))


def test_bug5_console_bands_match_the_server():
    """BUG #5: the console still used 65/35 while the server used 60/50."""
    assert _client_bands("app/lib/analysis.ts") == (60, 50)
    assert _client_bands("app/shared/schema.ts") == (60, 50)


@pytest.mark.parametrize("score", [0.0, 0.3, 0.4999, 0.5, 0.55, 0.5999, 0.6, 0.62, 0.75, 1.0])
def test_server_fallback_bands_agree_with_fitted_heads(score):
    load_pipeline_package()
    from deeptruth_pipeline.fitted_heads import score_verdict
    from app.services.analyser import _status
    expected = {"FAKE": "manipulated", "REAL": "authentic", "UNKNOWN": "inconclusive"}
    assert _status(score) == expected[score_verdict(score)[0]]


def test_score_verdict_labels():
    load_pipeline_package()
    from deeptruth_pipeline.fitted_heads import score_verdict
    assert score_verdict(0.80) == ("FAKE", "Highly likely manipulated")
    assert score_verdict(0.65) == ("FAKE", "Likely manipulated")
    assert score_verdict(0.55) == ("UNKNOWN", "Weak evidence of manipulation")
    assert score_verdict(0.20) == ("REAL", "Likely authentic")
    assert score_verdict(float("nan")) == ("UNKNOWN", "No usable score")
    assert score_verdict(0.45, threshold=0.4) == ("FAKE", "Manipulated")


def test_decision_is_centred_on_the_trained_cutoff():
    load_pipeline_package()
    from deeptruth_pipeline.fitted_heads import decision
    score, ev = decision(2.5, 2.5)
    assert score == pytest.approx(0.5) and ev["decision_cutoff"] == 2.5


def test_clip_features_reject_bad_window_counts():
    load_pipeline_package()
    from deeptruth_pipeline.fitted_heads import clip_features
    out = clip_features({"a": np.array([1.0, 3.0])}, ["a"], 2)
    assert out == {"a_mean": 2.0, "a_peak": 3.0}
    with pytest.raises(ValueError):
        clip_features({"a": np.array([1.0, 3.0])}, ["a"], 3)
    with pytest.raises(ValueError):
        clip_features({"a": np.array([1.0, math.nan])}, ["a"], 2)


def _summary(fake_prob, per_ckpt, confidence=1.0):
    from app.engines.base import EngineResult
    from app.services.analyser import _engine_result_row
    r = EngineResult("image", fake_prob, 1 - fake_prob, confidence,
                     {"per_checkpoint": per_ckpt})
    return json.loads(_engine_result_row("c", "Image Ensemble (fused)", r)["details"])


def test_agreement_replaces_the_fixed_100_percent_confidence():
    d = _summary(0.8, {"a": 0.9, "b": 0.7, "c": 0.2})
    assert d["agreement"] == {"agree": 2, "total": 3}
    assert d["confidence_calibrated"] is False


def test_no_agreement_for_a_neutral_result():
    assert "agreement" not in _summary(0.5, {"a": 0.9}, confidence=0.0)


def test_pdf_shows_agreement_not_engine_confidence():
    from app.services.report_pdf import _agreement_text
    assert _agreement_text({"agreement": {"agree": 5, "total": 6}}) == "Checkpoint agreement 5/6"
    assert _agreement_text({}) == "Checkpoint agreement —"


def test_pdf_report_renders_for_a_finished_case(client, jpeg_bytes):
    import uuid
    from conftest import upload
    from app.queue import tasks
    body = upload(client, jpeg_bytes, title="Report & <check>").json()
    rows = [{"id": str(uuid.uuid4()), "model_name": "Image Ensemble (fused)",
             "confidence": 72.0, "label": "Likely manipulated",
             "details": json.dumps({"tier": "summary", "confidence": 1.0,
                                    "verdict": "FAKE", "verdict_label": "Likely manipulated",
                                    "agreement": {"agree": 6, "total": 8}})}]
    tasks._store_success(body["id"], "manipulated", 72.0, 72.0, rows)
    pdf = client.get(f"/api/cases/{body['caseId']}/report.pdf")
    assert pdf.status_code == 200
    assert pdf.content[:4] == b"%PDF"


def test_pdf_refused_while_processing(client, jpeg_bytes):
    from conftest import upload
    body = upload(client, jpeg_bytes + b"\1").json()
    assert client.get(f"/api/cases/{body['caseId']}/report.pdf").status_code == 409
