"""Text-to-speech via Microsoft Edge voices (``edge-tts``, free, no API key).

Two ways to get audio:
- ``stream_speak_text``: MP3 chunks as they arrive (used by the WebSocket).
- ``speak_text``: a complete MP3 file (used by the REST endpoints).

Generated files live in a dedicated directory and are served only by exact
name via ``resolve_audio_file``. The legacy endpoint joined the request value
onto the system temp dir (path traversal on Windows) and never deleted
anything; here files expire after ``TTS_AUDIO_TTL_SECONDS``.

If edge-tts is missing or unreachable the service falls back to "demo" mode:
it reports ``initialized`` but produces no audio, so the app still runs.
"""

import asyncio
import logging
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import AsyncIterator, Optional

from quickserve.core.config import Settings
from quickserve.services.tts.text import edge_voice_candidates, prepare_tts_text

logger = logging.getLogger(__name__)

AUDIO_FILE_RE = re.compile(r"^quickserve_tts_[A-Za-z0-9_-]+\.mp3$")
MIN_VALID_MP3_BYTES = 1000


class EdgeTTSService:
    def __init__(self, settings: Settings, audio_dir: Optional[Path] = None) -> None:
        self._rate = settings.tts_rate
        self._ttl = settings.tts_audio_ttl_seconds
        self._audio_dir = audio_dir or Path(tempfile.gettempdir()) / "quickserve_tts"
        self.tts_type: Optional[str] = None  # "edge" | "demo"
        self.initialized = False
        self.retry_delays = (1.0, 2.5)  # seconds to wait before each retry after an HTTP 429

    @property
    def audio_dir(self) -> Path:
        self._audio_dir.mkdir(parents=True, exist_ok=True)
        return self._audio_dir

    # ── lifecycle ────────────────────────────────────────────────────────

    async def initialize(self) -> bool:
        """Probe edge-tts with a tiny synthesis; fall back to demo mode."""
        try:
            import edge_tts  # noqa: F401
        except ImportError:
            logger.warning("edge-tts is not installed; TTS runs in demo mode (no audio)")
            return self._enter_demo_mode()

        probe = self.audio_dir / f"probe_{uuid.uuid4().hex}.mp3"
        try:
            await self._synthesize_to_file("Test", "en-US-AriaNeural", probe)
            if probe.exists() and probe.stat().st_size > 0:
                self.tts_type = "edge"
                self.initialized = True
                logger.info("TTS ready: Edge TTS (Microsoft)")
                return True
            logger.error("Edge TTS probe produced no audio")
        except Exception as exc:
            logger.error("Edge TTS probe failed: %s", exc)
        finally:
            probe.unlink(missing_ok=True)

        return self._enter_demo_mode()

    def _enter_demo_mode(self) -> bool:
        self.tts_type = "demo"
        self.initialized = True
        logger.warning("TTS in demo mode: responses will have no audio")
        return True

    # ── synthesis ────────────────────────────────────────────────────────

    async def _synthesize_to_file(self, text: str, voice: str, path: Path) -> None:
        import edge_tts

        communicate = edge_tts.Communicate(text, voice, rate=self._rate, volume="+0%")
        await asyncio.wait_for(communicate.save(str(path)), timeout=30.0)

    async def _edge_stream(self, text: str, voice: str) -> AsyncIterator[bytes]:
        """Raw audio chunks from Edge TTS for one voice (overridable in tests)."""
        import edge_tts

        communicate = edge_tts.Communicate(text, voice, rate=self._rate, volume="+0%")
        async for chunk in communicate.stream():
            if chunk["type"] == "audio" and chunk["data"]:
                yield chunk["data"]

    @staticmethod
    def _is_rate_limited(exc: Exception) -> bool:
        """Microsoft answers bursts with HTTP 429 (aiohttp exposes ``.status``)."""
        return getattr(exc, "status", None) == 429

    async def _file_for_voice(self, text: str, voice: str, path: Path) -> bool:
        """Synthesize with one voice, retrying briefly when rate limited."""
        for attempt in range(len(self.retry_delays) + 1):
            try:
                await self._synthesize_to_file(text, voice, path)
                if path.exists() and path.stat().st_size > MIN_VALID_MP3_BYTES:
                    return True
                logger.error("Edge TTS audio too small for voice %s", voice)
                return False
            except asyncio.TimeoutError:
                logger.error("Edge TTS timed out for voice %s", voice)
                return False
            except Exception as exc:
                if self._is_rate_limited(exc) and attempt < len(self.retry_delays):
                    delay = self.retry_delays[attempt]
                    logger.warning("Edge TTS rate limited (429); retrying in %.1fs", delay)
                    await asyncio.sleep(delay)
                    continue
                logger.error("Edge TTS failed for voice %s: %s", voice, exc)
                return False
        return False

    async def speak_text(
        self,
        text: str,
        language: Optional[str] = "english",
        voice: Optional[str] = None,
    ) -> Optional[str]:
        """Synthesize *text* to an MP3 file; returns its path or ``None``."""
        try:
            if not self.initialized:
                await self.initialize()

            if not text or not text.strip():
                logger.warning("Empty text given to TTS")
                return None

            if self.tts_type != "edge":
                logger.info("Demo TTS (no audio): %s", text[:80])
                return None

            tts_text = prepare_tts_text(text)
            path = self.audio_dir / f"quickserve_tts_{uuid.uuid4().hex}.mp3"

            for candidate in edge_voice_candidates(language, preferred_voice=voice):
                if await self._file_for_voice(tts_text, candidate, path):
                    return str(path)

            path.unlink(missing_ok=True)
            return None
        except Exception as exc:
            logger.error("TTS error: %s", exc, exc_info=True)
            return None

    async def stream_speak_text(
        self,
        text: str,
        language: Optional[str] = "english",
        voice: Optional[str] = None,
    ) -> AsyncIterator[bytes]:
        """Yield MP3 chunks as they arrive from Edge TTS.

        Tries each candidate voice until one produces audio. If streaming is
        not possible, falls back to one complete file as a single chunk.
        """
        if not self.initialized:
            await self.initialize()

        if not text or not text.strip():
            return

        tts_text = prepare_tts_text(text)

        if self.tts_type == "edge":
            for candidate in edge_voice_candidates(language, preferred_voice=voice):
                for attempt in range(len(self.retry_delays) + 1):
                    chunk_count = 0
                    try:
                        async for data in self._edge_stream(tts_text, candidate):
                            chunk_count += 1
                            yield data
                        if chunk_count > 0:
                            logger.info("Edge TTS stream done: %d chunks, voice=%s", chunk_count, candidate)
                            return
                        break  # this voice produced nothing: try the next one
                    except Exception as exc:
                        if chunk_count > 0:
                            return  # audio already sent; a retry would repeat it
                        if self._is_rate_limited(exc) and attempt < len(self.retry_delays):
                            delay = self.retry_delays[attempt]
                            logger.warning("Edge TTS stream rate limited (429); retrying in %.1fs", delay)
                            await asyncio.sleep(delay)
                            continue
                        logger.warning("Edge TTS stream failed for voice %s: %s", candidate, exc)
                        break
            logger.warning("All Edge voices failed for streaming; trying a full file")

        path = await self.speak_text(text, language, voice)
        if path and os.path.exists(path):
            try:
                yield Path(path).read_bytes()
            finally:
                Path(path).unlink(missing_ok=True)

    # ── generated-file store ─────────────────────────────────────────────

    def resolve_audio_file(self, filename: str) -> Optional[Path]:
        """Path of a previously generated file, or ``None``.

        Accepts only names we generate, so request input can never escape the
        audio directory (``../x``, ``..\\x``, absolute paths all fail the match).
        """
        if not filename or not AUDIO_FILE_RE.fullmatch(filename):
            return None
        path = self.audio_dir / filename
        return path if path.is_file() else None

    def cleanup_old_audio(self, max_age_seconds: Optional[int] = None) -> int:
        """Delete generated files older than the TTL; returns how many."""
        max_age = self._ttl if max_age_seconds is None else max_age_seconds
        cutoff = time.time() - max_age
        removed = 0
        for path in self.audio_dir.glob("quickserve_tts_*.mp3"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed += 1
            except OSError:
                pass
        if removed:
            logger.info("Removed %d expired TTS audio files", removed)
        return removed
