"""Regression examples from the Broad image run and the corrected AV experiment."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fitted_heads import av_score, image_score, modality_score

EXAMPLES = json.loads((Path(__file__).parent / "ensemble_examples.json").read_text())


class ReleasedHeadsTest(unittest.TestCase):
    def test_image_with_and_without_crop(self):
        for case in EXAMPLES["images"]:
            self.assertAlmostEqual(image_score(case["margins"], case["face"]), case["expected"], places=6)

    def test_window_heads(self):
        case = EXAMPLES["av"]
        _, details = av_score(case["features"])
        self.assertAlmostEqual(details["decision_score"], case["gaussian"], places=7)
        for kind in ("audio", "video"):
            score, _ = modality_score(kind, case["features"])
            self.assertAlmostEqual(score, case[kind], places=7)
