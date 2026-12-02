"""Synchronized four-second windows used to fit the AV heads."""
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from functools import lru_cache
from .base import Preprocessor
from ..demux import probe


@lru_cache(maxsize=1)
def _video_detector():
    import torch
    from facenet_pytorch import MTCNN
    return MTCNN(image_size=224, margin=20, post_process=False, select_largest=True,
                 keep_all=False, device="cuda" if torch.cuda.is_available() else "cpu").eval()


def window_starts(duration):
    span = max(0., duration - 4.)
    return np.linspace(0., span, min(4, 1 + math.ceil(span / 2.)))


def decode_audio(path, output):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
                    "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le",
                    "-y", str(output)], check=True, timeout=600)
    if output.stat().st_size == 0:
        raise ValueError("Audio stream contains no samples")
    return np.memmap(output, mode="r", dtype="<f4")


def video_branches(cap, starts, fps, total):
    import cv2
    indices = []
    for sec in starts:
        first = min(total - 1, round(sec * fps))
        end = min(total, first + max(1, round(4 * fps)))
        ids = np.linspace(first, end - 1, 16, dtype=int) if end-first >= 16 else np.pad(
            np.arange(first, end), (0, 16 - (end-first)), mode="edge")
        indices.append(ids)
    needed = sorted(set(np.concatenate(indices)))
    detector = _video_detector()
    if detector is None:
        raise RuntimeError("MTCNN is required for video window features")
    full, face, hits = {}, {}, {}
    # Bound full-resolution frame storage to the detector batch size.
    previous = -1
    for offset in range(0, len(needed), 4):
        keys = needed[offset:offset+4]
        frames = []
        for index in keys:
            for _ in range(index-previous):
                if not cap.grab(): raise ValueError("Unexpected end of video")
            ok, frame = cap.retrieve()
            if not ok: raise ValueError(f"Cannot decode frame {index}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            previous = index
        boxes, _ = detector.detect([Image.fromarray(rgb) for rgb in frames])
        for index, rgb, bb in zip(keys, frames, boxes):
            h, w = rgb.shape[:2]
            side = min(h, w)
            top, left = (h-side)//2, (w-side)//2
            full[index] = cv2.resize(rgb[top:top+side,left:left+side], (224,224), interpolation=cv2.INTER_AREA)
            hits[index] = bb is not None and len(bb)>0
            face[index] = full[index]
            if hits[index]:
                x,y,r,b = (int(max(0,t)) for t in bb[0])
                crop = rgb[y:min(b,h), x:min(r,w)]
                face[index] = cv2.resize(crop if crop.size else rgb, (224,224), interpolation=cv2.INTER_AREA)
    def stack(frames): return np.stack([[frames[i] for i in ids] for ids in indices])
    return dict(full=stack(full), face=stack(face), face_frames=stack(hits).sum(axis=1).tolist())


def prepare(path, info, wanted):
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
        wave = decode_audio(path, Path(tmp)/"mono.f32") if info.has_audio else None
        cap = cv2.VideoCapture(str(path)) if info.kind=="video" else None
        try:
            duration = len(wave)/16000 if wave is not None else float("inf")
            if cap is not None:
                fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError("Video is missing a usable frame rate")
                if total <= 0:
                    # Browser-recorded WebM often omits duration and frame count.
                    total = 0
                    while cap.grab():
                        total += 1
                    cap.release()
                    if not total:
                        raise ValueError("Video contains no decodable frames")
                    cap = cv2.VideoCapture(str(path))
                duration = min(duration,total/fps)
            if not np.isfinite(duration): raise ValueError("No usable stream")
            starts = window_starts(duration)
            data = {"starts": starts.tolist()}
            if "audio" in wanted:
                if wave is None: raise ValueError("Missing audio stream")
                samples = []
                for sec in starts:
                    first = round(sec*16000)
                    part = wave[first:first+64000]
                    samples.append(np.pad(part,(0,64000-len(part))))
                data["samples"] = samples
            if "video" in wanted:
                if cap is None: raise ValueError("Missing video stream")
                data.update(video_branches(cap, starts, fps, total))
            return data
        finally:
            if cap is not None: cap.release()
            # Close the mapping before TemporaryDirectory removes its file (Windows).
            if wave is not None:
                wave._mmap.close()


class WindowPreprocessor(Preprocessor):
    """One aligned decode for both branches, with a versioned preprocessing cache."""
    name = "windows"

    def supports(self, media_kind):
        return media_kind in ("video", "audio")

    def run(self, source_path, media_key, record, *, force=False, modalities=None):
        info = probe(source_path)
        wanted = list(modalities) if modalities else [
            k for k, present in (("video", info.kind=="video"), ("audio", info.has_audio)) if present]
        folder = self.store.subdir(media_key, "windows_v1")
        cache = folder / ("_".join(sorted(wanted)) + ".npz")
        if force or not cache.exists():
            data = prepare(source_path, info, wanted)
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
                tmp = Path(stream.name)
            try:
                with tmp.open("wb") as stream:
                    np.savez(stream, **data)
                tmp.replace(cache)
            finally:
                tmp.unlink(missing_ok=True)
        with np.load(cache, allow_pickle=False) as arrays:
            data = {k: arrays[k] for k in arrays.files}
        data["starts"] = data["starts"].tolist()
        data["full_frames_path"] = str(cache)  # output directory for the CAM overlay
        return data
