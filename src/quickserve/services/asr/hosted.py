"""Hosted Whisper speech-to-text (``ASR_BACKEND=hosted``).

For deployments without a GPU (e.g. a free Hugging Face Space): audio goes to an
OpenAI-compatible ``/audio/transcriptions`` API. Default: Groq (free tier,
``whisper-large-v3``). Any compatible URL / model can be set instead.

Accuracy features carried over from the local engine:
  * the menu names are sent as the ``prompt`` (vocabulary hint, English only;
    the API allows 224 tokens, so the list is trimmed to about 600 characters)
  * segments that the model itself judges to be silence or noise
    (``no_speech_prob``) are dropped, so a cough does not become "Thank you."

Nothing heavy is imported: only ``httpx``, which the API already depends on.
"""

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from quickserve.core.config import Settings
from quickserve.services.asr.base import ASRService, ASRUnavailableError, TranscriptionResult
from quickserve.services.asr.language import (
    detect_code_switching,
    language_label,
    normalize_whisper_language,
)
from quickserve.services.asr.vocabulary import build_hint

logger = logging.getLogger(__name__)

# formats the API accepts as-is (anything else is converted to WAV first)
API_AUDIO_FORMATS = {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"}
ISO_CODES = {"english": "en", "hindi": "hi", "marathi": "mr"}
HINT_MAX_CHARS = 600  # ~150 tokens, well inside the API's 224-token prompt limit
RETRY_STATUS = {429, 500, 502, 503, 504}


def trim_hint(terms: List[str], max_chars: int = HINT_MAX_CHARS) -> str:
    """Comma list of as many terms as fit (terms come shortest-first)."""
    kept: List[str] = []
    for term in terms:
        if len(build_hint(kept + [term])) > max_chars:
            break
        kept.append(term)
    return build_hint(kept)


def speech_text(payload: Dict[str, Any], no_speech_threshold: float) -> Optional[str]:
    """Transcript without the segments the model thinks are not speech.

    Returns None when the payload has no segments (plain ``json`` reply)."""
    segments = payload.get("segments")
    if not isinstance(segments, list) or not segments:
        return None
    kept = [
        str(seg.get("text") or "")
        for seg in segments
        if float(seg.get("no_speech_prob") or 0.0) < no_speech_threshold
    ]
    return " ".join(t.strip() for t in kept if t.strip())


class HostedWhisperASR(ASRService):
    name = "hosted"

    def __init__(self, settings: Settings, client: Optional[httpx.AsyncClient] = None) -> None:
        self._settings = settings
        self._client = client
        self._owns_client = client is None
        self._available = False
        self._hint = ""

    @property
    def _key(self) -> str:
        key = self._settings.asr_api_key
        return key.get_secret_value().strip() if key else ""

    @property
    def is_available(self) -> bool:
        return self._available

    async def initialize(self) -> bool:
        if not self._key:
            logger.warning("ASR_BACKEND=hosted but ASR_API_KEY is not set: voice is unavailable")
            self._available = False
            return False
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._settings.asr_api_timeout_seconds, connect=10.0)
            )
        # Check the key without spending audio quota (the models list is free).
        models_url = self._settings.asr_api_url.rsplit("/audio/", 1)[0] + "/models"
        try:
            response = await self._client.get(models_url, headers=self._headers())
            if response.status_code in (401, 403):
                logger.error("Hosted ASR rejected the API key (HTTP %s): voice is unavailable",
                             response.status_code)
                self._available = False
                return False
            if response.status_code == 200:
                ids = {m.get("id") for m in (response.json().get("data") or []) if isinstance(m, dict)}
                if ids and self._settings.asr_api_model not in ids:
                    logger.warning("Hosted ASR model %r is not in the provider's model list",
                                   self._settings.asr_api_model)
        except Exception as exc:  # network hiccup at startup: try anyway on first use
            logger.warning("Could not reach the hosted ASR at startup (%s); will try on first use", exc)
        self._available = True
        logger.info("Hosted ASR ready: %s (%s)", self._settings.asr_api_model, self._settings.asr_api_url)
        return True

    def set_vocabulary(self, terms: List[str]) -> None:
        self._hint = trim_hint(list(terms))
        logger.info("Hosted ASR vocabulary hint: %d characters", len(self._hint))

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"}

    async def transcribe(self, audio_path: str, language: str = "english") -> TranscriptionResult:
        if not self._available or self._client is None:
            raise ASRUnavailableError("Hosted speech recognition is not configured")

        path, converted = await self._uploadable(audio_path)
        try:
            whisper_language = normalize_whisper_language(language)
            data = {
                "model": self._settings.asr_api_model,
                "response_format": "verbose_json",
                "temperature": "0",
                "language": ISO_CODES.get(whisper_language, "en"),
            }
            if self._hint and whisper_language == "english":
                data["prompt"] = self._hint
            payload = await self._post(path, data)
        finally:
            if converted:
                Path(path).unlink(missing_ok=True)

        full = str(payload.get("text") or "").strip()
        threshold = self._settings.asr_api_no_speech_threshold
        filtered = speech_text(payload, threshold) if threshold < 1.0 else None
        text = full if filtered is None else filtered
        probs = [float(s.get("no_speech_prob") or 0.0) for s in payload.get("segments") or [] if isinstance(s, dict)]
        no_speech = min(probs) if probs else None
        if full and not text:
            logger.info("Hosted ASR: no speech (no_speech_prob=%.2f), ignoring %r", no_speech or 0, full[:60])
        logger.info("Hosted transcription: %r", text)
        detected = detect_code_switching(text) if text else ["english"]
        return TranscriptionResult(
            text=text,
            language=language_label(detected),
            detected_languages=detected,
            confidence=0.95 if text else 0.0,
            no_speech_prob=no_speech,
        )

    async def _uploadable(self, audio_path: str):
        if Path(audio_path).suffix.lower() in API_AUDIO_FORMATS:
            return audio_path, False
        from quickserve.audio.convert import convert_to_wav

        wav = await asyncio.to_thread(convert_to_wav, audio_path)
        return wav, wav != audio_path

    async def _post(self, path: str, data: Dict[str, str]) -> Dict[str, Any]:
        content = await asyncio.to_thread(Path(path).read_bytes)
        last_error: Optional[Exception] = None
        for attempt in range(2):  # one retry on rate limits / provider hiccups
            try:
                response = await self._client.post(
                    self._settings.asr_api_url,
                    headers=self._headers(),
                    data=data,
                    files={"file": (Path(path).name, content)},
                )
            except httpx.HTTPError as exc:
                last_error = exc
            else:
                if response.status_code == 200:
                    return response.json()
                last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
                if response.status_code not in RETRY_STATUS:
                    break
            if attempt == 0:
                await asyncio.sleep(1.0)
        logger.error("Hosted transcription failed: %s", last_error)
        raise RuntimeError(f"Hosted transcription failed: {last_error}")

    def info(self) -> Dict[str, Any]:
        return {
            "available": self._available,
            "backend": self.name,
            "model": self._settings.asr_api_model,
            "url": self._settings.asr_api_url,
            "vocabulary_hint_chars": len(self._hint),
            "no_speech_threshold": self._settings.asr_api_no_speech_threshold,
        }

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None
