"""Voice-activity detection primitives (pure, no I/O)."""

import numpy as np


def compute_rms(audio_bytes: bytes, sample_width: int = 2) -> float:
    """RMS energy of a little-endian 16-bit PCM chunk, normalised to [0, 1].

    Used as a simple energy-based VAD: speech if above the silence threshold.
    Returns 0.0 for empty or malformed input.
    """
    if not audio_bytes or len(audio_bytes) < sample_width:
        return 0.0

    n_samples = len(audio_bytes) // sample_width
    if n_samples == 0:
        return 0.0

    try:
        samples = np.frombuffer(audio_bytes[: n_samples * sample_width], dtype="<i2")
        arr = samples.astype(np.float32) / 32768.0
        return float(np.sqrt(np.mean(arr**2)))
    except Exception:
        return 0.0
