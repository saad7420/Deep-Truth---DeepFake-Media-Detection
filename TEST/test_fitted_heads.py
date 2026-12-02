"""Regression examples from the Broad image run and the corrected AV experiment."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fitted_heads import av_score, image_score, score_verdict, modality_score

EXAMPLES = json.loads((Path(__file__).parent / "ensemble_examples.json").read_text())


class ReleasedHeadsTest(unittest.TestCase):
    def test_image_with_and_without_crop(self):
        for case in EXAMPLES["images"]:
            self.assertAlmostEqual(image_score(case["margins"], case["face"]), case["expected"], places=6)

    def test_ensemble_reporting_bands(self):
        for score, verdict, label in [
            (0.4999, "REAL", "Likely authentic"),
            (0.50, "UNKNOWN", "Weak evidence of manipulation"),
            (0.5999, "UNKNOWN", "Weak evidence of manipulation"),
            (0.60, "FAKE", "Likely manipulated"),
            (0.7499, "FAKE", "Likely manipulated"),
            (0.75, "FAKE", "Highly likely manipulated"),
        ]:
            with self.subTest(score=score):
                self.assertEqual(score_verdict(score), (verdict, label))
        self.assertEqual(score_verdict(float("nan")), ("UNKNOWN", "No usable score"))
        self.assertEqual(score_verdict(0.55, threshold=0.50), ("FAKE", "Manipulated"))

    def test_window_heads(self):
        case = EXAMPLES["av"]
        _, details = av_score(case["features"])
        self.assertAlmostEqual(details["decision_score"], case["gaussian"], places=7)
        for kind in ("audio", "video"):
            score, _ = modality_score(kind, case["features"])
            self.assertAlmostEqual(score, case[kind], places=7)
