"""Compatibility import for scripts launching with server/ on sys.path."""
from app.engines.audio.wavlm import WavLMAudioEngine

__all__ = ["WavLMAudioEngine"]
