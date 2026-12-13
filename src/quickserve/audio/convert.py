"""Audio container conversion (webm/m4a/... -> 16 kHz mono WAV)."""

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# Formats soundfile/librosa read natively (fast path, no conversion needed)
NATIVE_AUDIO_FORMATS = {".wav", ".flac", ".ogg", ".mp3"}


def convert_to_wav(audio_path: str) -> str:
    """Return a WAV path for *audio_path*, converting with ffmpeg if needed.

    Falls back to pydub when ffmpeg is not on PATH. Returns the original
    path untouched for natively readable formats. The caller owns (and
    should delete) any converted file, i.e. when the returned path differs.
    """
    ext = Path(audio_path).suffix.lower()
    if ext in NATIVE_AUDIO_FORMATS:
        return audio_path

    logger.info("Converting %s -> .wav", ext)
    wav_path = audio_path.rsplit(".", 1)[0] + "_converted.wav"

    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", audio_path,
                "-ar", "16000",
                "-ac", "1",
                "-sample_fmt", "s16",
                "-f", "wav",
                wav_path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            logger.error("ffmpeg error: %s", result.stderr)
            raise RuntimeError(f"ffmpeg conversion failed: {result.stderr[:200]}")
        return wav_path

    except FileNotFoundError:
        logger.warning("ffmpeg not found, trying pydub fallback")
        try:
            from pydub import AudioSegment

            audio = AudioSegment.from_file(audio_path)
            audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
            audio.export(wav_path, format="wav")
            return wav_path
        except Exception as exc:
            logger.error("pydub fallback also failed: %s", exc)
            raise RuntimeError(
                f"Cannot convert {ext} audio. Install ffmpeg (https://ffmpeg.org) "
                "or run: conda install ffmpeg"
            )
