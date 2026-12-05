"""The four full WavLM-Large state dicts share one inference architecture."""
import os
from pathlib import Path

import numpy as np
from scipy.special import expit

from .base import InferenceResult, Inferencer
from ..fitted_heads import AUDIO, REPORTING_THRESHOLD, clip_features, modality_score, score_verdict

CONFIG = Path(__file__).resolve().parents[1] / "checkpoints" / "audios_checkpoints"


class AudioBankInferencer(Inferencer):
    modality = "audio"

    def supports(self, media_kind):
        return media_kind in ("audio", "video")

    def predict(self, media_key, preprocessed, **opts):
        import torch
        from torch import nn
        from transformers import WavLMConfig, WavLMModel, Wav2Vec2FeatureExtractor

        if "samples" not in preprocessed:
            raise ValueError(preprocessed.get("audio_error") or "No audio windows were decoded")
        root = Path(os.environ.get("DEEPTRUTH_AUDIO_CHECKPOINTS", CONFIG))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(CONFIG)
        batch = extractor(preprocessed["samples"], sampling_rate=16000, padding=True,
                          return_tensors="pt").input_values.to(device)
        cfg = WavLMConfig.from_pretrained(CONFIG)
        margins = {}
        for name in AUDIO:
            path = root / name / "model.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {name}. Run python scripts/fetch_audio.py")
            # One active model at a time, including on CPU-only machines.
            with torch.device("meta"):
                model = nn.Module()
                model.wavlm = WavLMModel(cfg)
                model.classifier = nn.Sequential(nn.Linear(1024,256), nn.GELU(), nn.Dropout(.3),
                    nn.Linear(256,64), nn.GELU(), nn.Dropout(.2), nn.Linear(64,2))
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            model.load_state_dict(state, strict=True, assign=True)
            model.eval().requires_grad_(False).to(device)
            with torch.inference_mode(), torch.autocast(device.type, enabled=device.type=="cuda", dtype=torch.float16):
                hidden = model.wavlm(input_values=batch).last_hidden_state
                logits = model.classifier(hidden.mean(dim=1)).float()
                margins[name] = (logits[:,1]-logits[:,0]).cpu().numpy()
            del model, state
        # The audio timeline can differ from the video's when the soundtrack is
        # shorter than the picture (see preprocessors/windows.prepare).
        starts = preprocessed.get("audio_starts", preprocessed["starts"])
        features = clip_features(margins, AUDIO, len(starts))
        score, evidence = modality_score("audio", features)
        threshold = opts.get("threshold")
        verdict, label = score_verdict(score, threshold)
        return InferenceResult(media_key, "audio", score, verdict, 1.0,
            {name: float(expit(max(m))) for name,m in margins.items()},
            "Four WavLM-Large checkpoints scored synchronized four-second, 16 kHz mono windows.",
            {**evidence, "features": features, "window_starts": starts, "sample_rate": 16000,
             "verdict_label": label, "threshold": REPORTING_THRESHOLD if threshold is None else threshold})
