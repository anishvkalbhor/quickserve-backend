"""Pure language helpers shared by ASR backends (no heavy imports)."""

from typing import List


def detect_code_switching(text: str) -> List[str]:
    """Languages present in *text*, judged by script.

    Latin letters -> ``english``; Devanagari -> ``hindi`` (Marathi shares the
    script). The order is fixed (english first) so results are deterministic;
    the legacy implementation returned an arbitrary set order.
    """
    languages: List[str] = []
    if any("a" <= c.lower() <= "z" for c in text if c.isalpha()):
        languages.append("english")
    if any("ऀ" <= c <= "ॿ" for c in text):
        languages.append("hindi")
    return languages or ["english"]


def language_label(detected_languages: List[str]) -> str:
    """Single label for a transcript: ``mixed`` for code-switched text."""
    if len(detected_languages) > 1:
        return "mixed"
    return detected_languages[0] if detected_languages else "en"


def normalize_whisper_language(language: str) -> str:
    """Map a client language selection to a Whisper language name."""
    value = (language or "").strip().lower()
    if value in {"hi", "hindi", "hi-in", "hi_in"}:
        return "hindi"
    if value in {"mr", "marathi", "mr-in", "mr_in"}:
        return "marathi"
    return "english"
