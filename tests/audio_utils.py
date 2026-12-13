"""Helpers to fabricate PCM audio for tests."""

import numpy as np

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1600  # 0.1 s at 16 kHz
CHUNK_SECONDS = CHUNK_SAMPLES / SAMPLE_RATE


def pcm_chunk(amplitude: int = 0, samples: int = CHUNK_SAMPLES) -> bytes:
    """A constant-level 16-bit little-endian chunk (amplitude 0 = silence)."""
    return np.full(samples, amplitude, dtype="<i2").tobytes()


LOUD = pcm_chunk(12000)    # RMS ~0.37, far above the 0.01 threshold
QUIET = pcm_chunk(0)
