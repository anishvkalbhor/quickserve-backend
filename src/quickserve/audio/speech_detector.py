"""Is there actually speech in this audio? (Silero VAD)

The streaming VAD is energy-based: anything loud enough (a cough, a door, a
hum) becomes an "utterance". Whisper would then transcribe it, and it invents
words from noise ("Thanks for watching!", "Five", or with the menu hint,
"Hot & Crispy Chicken"). Whisper normally reports a no-speech probability that
catches this, but the project's LoRA fine-tune has lost that ability (it always
reports 0), so a dedicated speech detector checks the audio first.

Silero VAD: ~2 MB model bundled in the ``silero-vad`` package (no download),
fast on CPU. Fails open: if it is unavailable, everything is treated as speech.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


class SpeechDetector:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._model = None
        self._unavailable = False

    def _load(self):
        if self._model is None and not self._unavailable:
            try:
                from silero_vad import load_silero_vad

                self._model = load_silero_vad()
                logger.info("Speech detector (Silero VAD) loaded")
            except Exception as exc:
                self._unavailable = True
                logger.warning("Speech detector unavailable, not filtering noise: %s", exc)
        return self._model

    def speech_seconds(self, audio, sample_rate: int = SAMPLE_RATE) -> Optional[float]:
        """Seconds of speech in a mono float waveform, or ``None`` if unknown."""
        model = self._load()
        if model is None:
            return None
        try:
            import numpy as np
            import torch
            from silero_vad import get_speech_timestamps

            wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
            stamps = get_speech_timestamps(
                wav,
                model,
                sampling_rate=sample_rate,
                threshold=self.threshold,
                min_speech_duration_ms=100,
                min_silence_duration_ms=100,
            )
            return sum(s["end"] - s["start"] for s in stamps) / sample_rate
        except Exception as exc:  # a safeguard must never block ordering
            logger.warning("Speech detection failed, treating audio as speech: %s", exc)
            return None
