"""Inference-only scoring for the released DeepTruth heads."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp

HEADS = Path(__file__).resolve().parent / "checkpoints" / "ensembles"
AUDIO = ("asvspoof2021df", "wavefake", "in-the-wild", "the-fake-or-real-dataset")
VIDEO = ("celebdf_v2", "ffpp", "dfdc", "wilddeepfake", "deeperforensics", "genvideo")
IMAGE = ("genimage", "mscocoai", "wildrf", "commforensics", "ntire", "dff", "ffpp", "ffpp_facecrop")

@lru_cache(maxsize=2)
def _head(name):
    return json.loads((HEADS / (name + ".json")).read_text())

@lru_cache(maxsize=1)
def _image_booster():
    import xgboost
    model = xgboost.Booster(params={"nthread": 1})
    model.load_model(str(HEADS / "image.xgb.json"))
    return model

def image_score(margins, face):
    values = [0.0 if k == "ffpp_facecrop" and not face else margins[k] for k in IMAGE]
    x = np.asarray([values + [float(face)]], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite image margin")
    return float(_image_booster().inplace_predict(x)[0])

REPORTING_THRESHOLD = 0.60


def score_verdict(score: float, threshold: float | None = None):
    """Report bands at the same two-decimal percentage precision as the case API."""
    if not np.isfinite(score):
        return "UNKNOWN", "No usable score"
    if threshold is not None:
        return ("FAKE", "Manipulated") if score >= threshold else ("REAL", "Authentic")
    percent = round(score * 100, 2)
    if percent >= 75:
        return "FAKE", "Highly likely manipulated"
    if percent >= REPORTING_THRESHOLD * 100:
        return "FAKE", "Likely manipulated"
    if percent >= 50:
        return "UNKNOWN", "Weak evidence of manipulation"
    return "REAL", "Likely authentic"


# Compatibility with callers of the original image reporting helper.
image_verdict = score_verdict


def clip_features(margins, names, windows):
    out = {}
    for name in names:
        values = np.asarray(margins[name], dtype=float)
        if windows < 1 or values.shape != (windows,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid window margins for {name}")
        out[name + "_mean"] = float(values.mean())
        out[name + "_peak"] = float(values.max())
    return out

def modality_score(kind, features):
    model = _head("modality_heads")
    branch = model[kind]
    x = np.array([features[k] for k in branch["columns"]])
    score = ((x - branch["mean"]) / branch["scale"]) @ branch["coef"] + branch["intercept"]
    return decision(score, model[kind + "_cut"])

def decision(raw, cutoff):
    # Center the report score at the trained cutoff. This index is not calibrated P(fake).
    return float(expit(raw - cutoff)), {"decision_score": float(raw), "decision_cutoff": float(cutoff)}

def av_score(features):
    model = _head("av_gaussian")
    x = np.array([features[k] for k in model["columns"]])
    density = {k: [] for k in ("00", "01", "10", "11")}
    for component in model["components"]:
        residual = (x - component["mean"]) @ component["whitener"]
        density[component["category"]].append(-0.5 * (residual @ residual + component["logdet"]))
    ll = [logsumexp(values) - np.log(len(values)) for values in density.values()]
    return decision(logsumexp(ll[1:]) - np.log(3) - ll[0], model["cutoff"])
