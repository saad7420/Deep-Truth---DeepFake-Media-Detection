"""ViViT + LoRA ensemble inferencer.

Discovers all *_lora_best checkpoints under CHECKPOINT_DIR, routes each one
to its required preprocessing branch (face vs full-frame), runs inference,
and evaluates the fitted clip-level video head.

Loaded models are cached on the instance so subsequent predict() calls
across multiple videos don't pay reload cost. Call .unload() to free GPU
memory when done.
"""
from __future__ import annotations
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import artifact_map
from .base import Inferencer, InferenceResult
from ..config import (
    CHECKPOINT_DIR, FACE_CHECKPOINT_NAMES, FULL_FRAME_CHECKPOINT_NAMES,
    USE_FP16,
    ARTIFACT_MAPS_ENABLED, ARTIFACT_MAP_MIN_SCORE,
)
from ..fitted_heads import VIDEO, REPORTING_THRESHOLD, clip_features, modality_score, score_verdict
from scipy.special import expit
from .. import train_bridge

log = logging.getLogger(__name__)


def _discover_checkpoints(checkpoint_dir: Path) -> list[dict]:
    found, seen = [], set()
    if not checkpoint_dir.exists():
        return found
    for entry in sorted(checkpoint_dir.iterdir()):
        stem = entry.stem
        if not stem.endswith("_lora_best"):
            continue
        ds = stem[: -len("_lora_best")]
        if ds in seen:
            continue
        if entry.is_dir() and (entry / "adapter_config.json").exists():
            kind = "dir"
        elif entry.is_file() and entry.suffix == ".pt":
            kind = "pt"
        else:
            continue
        if ds in FACE_CHECKPOINT_NAMES:
            preprocess = "face"
        elif ds in FULL_FRAME_CHECKPOINT_NAMES:
            preprocess = "full"
        else:
            log.warning(f"unknown checkpoint {ds}; defaulting to face")
            preprocess = "face"
        found.append({"name": ds, "path": str(entry),
                      "kind": kind, "preprocess": preprocess})
        seen.add(ds)
    return found


class VideoInferencer(Inferencer):
    modality = "video"

    def __init__(self, checkpoint_dir: Path | None = None,
                 device: str | None = None,
                 threshold: float | None = None,
                 keep_models_loaded: bool = False):
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else CHECKPOINT_DIR
        self._explicit_device = device
        self.threshold = threshold
        self.keep_loaded = keep_models_loaded
        self._processor = None
        self._device = None
        self._checkpoints: list[dict] | None = None
        self._loaded_models: dict[str, Any] = {}

    def supports(self, media_kind: str) -> bool:
        return media_kind == "video"

    def _setup(self):
        if self._processor is not None:
            return
        import torch
        from transformers import VivitImageProcessor

        pipeline = train_bridge.load()
        pipeline.set_seed(pipeline.SEED)

        if self._explicit_device:
            self._device = torch.device(self._explicit_device)
        else:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._backbone = os.environ.get("DEEPTRUTH_VIDEO_BACKBONE", pipeline.MODEL_ID)
        self._revision = "8a7171a57f79b9aaa58bc8d977c002a0ea0f0d42" if self._backbone == pipeline.MODEL_ID else None
        self._processor = VivitImageProcessor.from_pretrained(self._backbone, revision=self._revision)
        self._checkpoints = _discover_checkpoints(self.checkpoint_dir)
        if not self._checkpoints:
            raise RuntimeError(f"no checkpoints found in {self.checkpoint_dir}")

        log.info(f"VideoInferencer ready: device={self._device}, "
                 f"fp16={USE_FP16 and self._device.type == 'cuda'}, "
                 f"checkpoints={[c['name'] for c in self._checkpoints]}")

    def _get_model(self, ckpt: dict, pipeline):
        name = ckpt["name"]
        if name in self._loaded_models:
            return self._loaded_models[name]
        from transformers import VivitForVideoClassification
        from peft import PeftModel
        base = VivitForVideoClassification.from_pretrained(
            self._backbone, revision=self._revision, num_labels=2,
            ignore_mismatched_sizes=True, attn_implementation="sdpa")
        pipeline._resize_temporal_pos_embed(base, 16)
        model = PeftModel.from_pretrained(base, ckpt["path"]).merge_and_unload()
        model.eval().to(self._device)
        if self.keep_loaded:
            self._loaded_models[name] = model
        return model

    def _release_model(self, name: str):
        if name in self._loaded_models:
            del self._loaded_models[name]
            self._maybe_empty_cuda()

    def _maybe_empty_cuda(self):
        if self._device is not None and self._device.type == "cuda":
            import torch
            torch.cuda.empty_cache()

    def unload(self):
        self._loaded_models.clear()
        self._maybe_empty_cuda()

    def predict(self, media_key: str, preprocessed: dict[str, Any],
                **opts) -> InferenceResult:
        self._setup()

        import torch
        if "full" in preprocessed:
            full, face = preprocessed["full"], preprocessed["face"]
            starts = preprocessed["starts"]
        else:
            # Direct callers using a single cached 16-frame sample.
            full = np.load(preprocessed["full_frames_path"])[None]
            path = preprocessed.get("face_frames_path")
            face = np.load(path)[None] if path else full
            starts = [0.]
        frames = {"full": full, "face": face}
        tensors = {k: self._to_pixel_values(v) for k,v in frames.items()}
        margins, per_model = {}, {}
        cubes = {"full": {}, "face": {}}
        checks = {c["name"]: c for c in self._checkpoints}
        for name in VIDEO:
            branch = "full" if name == "genvideo" else "face"
            model = self._get_model(checks[name], train_bridge.load())
            batch = tensors[branch]
            with torch.inference_mode(), torch.autocast(self._device.type, enabled=self._device.type=="cuda", dtype=torch.float16):
                logits = torch.cat([model(pixel_values=x, interpolate_pos_encoding=True).logits.float()
                                    for x in batch.split(2)])
                margins[name] = (logits[:,1]-logits[:,0]).cpu().numpy()
            per_model[name] = float(expit(max(margins[name])))
            # Preserve the existing localisation overlay on a common sampled window.
            if opts.get("artifact_maps", ARTIFACT_MAPS_ENABLED) and per_model[name]>=ARTIFACT_MAP_MIN_SCORE:
                try:
                    cube = artifact_map.compute_video_cam(model, batch[:1])
                    if cube is not None and cube.max()>0: cubes[branch][name] = cube
                except Exception as exc:
                    log.warning("Video evidence map failed: %s", exc)
            del model
        features = clip_features(margins, VIDEO, len(starts))
        score, evidence = modality_score("video", features)
        threshold = opts.get("threshold", self.threshold)
        verdict, label = score_verdict(score, threshold)
        anchor = preprocessed.get("full_frames_path")
        overlay = self._write_artifact_map(preprocessed, cubes, per_model,
                    {b:v[0] for b,v in frames.items()}) if anchor else None
        return InferenceResult(media_key, "video", score, verdict,
            1.0, per_model, "Six ViViT checkpoints scored the sampled video windows.",
            {**evidence, "features": features, "window_starts": starts,
             "artifact_map": overlay, "verdict_label": label, "threshold": REPORTING_THRESHOLD if threshold is None else threshold})

    def _to_pixel_values(self, frames):
        import torch
        batch = torch.as_tensor(frames, device=self._device)
        if batch.ndim == 4: batch = batch.unsqueeze(0)
        batch = batch.permute(0,1,4,2,3).float()
        mean = batch.new_tensor(self._processor.image_mean)[None,None,:,None,None] * 255
        std = batch.new_tensor(self._processor.image_std)[None,None,:,None,None] * 255
        return (batch-mean)/std

    def _write_artifact_map(self, preprocessed: dict[str, Any],
                            cubes: dict[str, dict[str, np.ndarray]],
                            per_ckpt: dict[str, float],
                            frames_by_branch: dict[str, np.ndarray]) -> dict | None:
        """Fuse the cubes, render a contact sheet, return the record.

        The face branch wins when both produced maps. Its checkpoints look at
        the crop, so their localisation is the finer of the two — the whole
        frame branch will happily point at a region that merely contains the
        face. Which branch was drawn is recorded either way, because "the
        model was looking at the whole frame" is itself worth knowing.

        Written beside the preprocessed tensors under the same media_key, so
        it is cached and evicted on the same terms as everything else derived
        from this file.
        """
        for branch in ("face", "full"):
            branch_cubes = cubes.get(branch) or {}
            frames = frames_by_branch.get(branch)
            if not branch_cubes or frames is None or frames.size == 0:
                continue

            try:
                weights = {k: per_ckpt.get(k, 0.0) for k in branch_cubes}
                total = sum(max(0.0, w) for w in weights.values())
                stack = np.stack(list(branch_cubes.values()))
                if total > 0:
                    w = np.array([max(0.0, weights[k]) / total
                                  for k in branch_cubes], dtype=np.float32)
                    combined = (stack * w[:, None, None, None]).sum(axis=0)
                else:
                    combined = stack.mean(axis=0)

                peak = float(combined.max())
                if peak <= 0:
                    continue
                combined = (combined / peak).astype(np.float32)

                anchor = (preprocessed.get("full_frames_path")
                          or preprocessed.get("face_frames_path"))
                out_path = Path(anchor).parent / "artifact_map.png"
                artifact_map.render_video_overlay(frames, combined, str(out_path))

                record = artifact_map.summarise_video(combined)
                record["path"] = str(out_path)
                record["method"] = "grad-cam/vivit-last-block-prenorm"
                record["branch"] = branch
                record["contributors"] = sorted(branch_cubes.keys())
                log.info(f"  artifact map: {branch} branch, "
                         f"{len(branch_cubes)} checkpoint(s), "
                         f"peak segment {record['peak_segment'] + 1}/"
                         f"{record['segments']}, "
                         f"temporally_localised={record['temporally_localised']}")
                return record

            except Exception as e:  # noqa: BLE001 — never fail a case over a picture
                log.warning(f"  artifact map ({branch}) failed: {e}")

        return None

    def _predict_one(self, model, frames: np.ndarray) -> float:
        import torch
        pixel_values = self._to_pixel_values(frames)

        # PEFT's TaskType.FEATURE_EXTRACTION has no vision-specific wrapper
        # class (unlike TaskType.SEQ_CLS, CAUSAL_LM, etc.), so get_peft_model()
        # falls back to the generic base PeftModel. That class's forward() has
        # a signature hardcoded for text models — it unconditionally calls
        # self.base_model(input_ids=input_ids, ...) regardless of what kwargs
        # were actually passed to it (see huggingface/peft#796, #2291 for the
        # identical failure on other vision/multimodal models). ViViT's
        # forward() has no input_ids parameter at all, so that call raises
        # "got an unexpected keyword argument 'input_ids'" on every single
        # checkpoint, every time — this is not intermittent or file-specific.
        #
        # This has been observed with peft 0.20.0; server/requirements.txt
        # pins only peft>=0.19 with no upper bound, so it was never validated
        # against 0.20.x specifically. The fix below works regardless of
        # which peft version is installed: call the model PEFT actually
        # wraps around, not the PeftModel shell. LoRA is applied by swapping
        # individual nn.Linear layers in place, not by intercepting at
        # PeftModel.forward(), so get_base_model() still runs with the LoRA
        # weights active — this bypasses only the broken signature, not the
        # adapter itself.
        call_target = model.get_base_model() if hasattr(model, "get_base_model") else model

        with torch.no_grad():
            if self._device.type == "cuda" and USE_FP16:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    out = call_target(pixel_values=pixel_values,
                                      interpolate_pos_encoding=True)
            else:
                out = call_target(pixel_values=pixel_values,
                                  interpolate_pos_encoding=True)
            logits = out.logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        return float(probs[1])