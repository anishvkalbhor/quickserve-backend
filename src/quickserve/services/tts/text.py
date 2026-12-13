"""Pure text-to-speech helpers: language mapping, voice choice, text cleanup."""

import re
from typing import List, Optional


def normalize_language(language: Optional[str]) -> str:
    value = (language or "english").strip().lower()
    if value in {"hi", "hindi", "hi-in", "hi_in"}:
        return "hindi"
    if value in {"mr", "marathi", "mr-in", "mr_in"}:
        return "marathi"
    return "english"


_VOICES = {
    "hindi": ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural", "en-IN-NeerjaNeural"],
    "marathi": [
        "mr-IN-AarohiNeural",
        "mr-IN-ManoharNeural",
        "hi-IN-SwaraNeural",
        "en-IN-NeerjaNeural",
    ],
    "english": [
        "en-US-AriaNeural",
        "en-US-JennyNeural",
        "en-GB-SoniaNeural",
        "en-IN-NeerjaNeural",
    ],
}


def edge_voice_candidates(
    language: Optional[str], preferred_voice: Optional[str] = None
) -> List[str]:
    """Voices to try in order: the client's preference first, then fallbacks."""
    voices: List[str] = []
    if preferred_voice:
        voices.append(preferred_voice)
    voices.extend(_VOICES[normalize_language(language)])

    seen = set()
    ordered: List[str] = []
    for voice in voices:
        if voice and voice not in seen:
            ordered.append(voice)
            seen.add(voice)
    return ordered


def prepare_tts_text(text: str) -> str:
    """Make cart-style text sound natural when read aloud.

    "1x Zinger", "2 x Fries" and "3× Cola" become "1 Zinger", "2 Fries",
    "3 Cola"; extra whitespace is collapsed.
    """
    if not text:
        return text

    normalized = re.sub(r"(?<!\w)(\d+)\s*[xX×](?=\s+[\wऀ-ॿ])", r"\1", text)
    normalized = re.sub(r"[ \t]{2,}", " ", normalized)
    normalized = re.sub(r"\n\s+", "\n", normalized)
    return normalized.strip()
