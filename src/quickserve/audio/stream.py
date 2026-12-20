"""Live audio buffering and utterance segmentation.

Accumulates PCM chunks from a WebSocket client and decides, with an
energy-based VAD, when an utterance has ended so it can be transcribed.
State is per connection (``StreamSession``); ``AudioStreamService`` owns them.

Pre-roll: the VAD only notices speech once a chunk is loud enough, and chunks
are ~0.25 s long, so the soft start of a word ("Moun-" in "Mountain Dew") used
to be dropped before recording began. The last ``preroll_duration`` seconds of
quiet audio are now kept and prepended when speech starts. They do not count
towards ``min_speech_duration``, so background noise is still discarded.
"""

import logging
import os
import tempfile
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional

from quickserve.audio.vad import compute_rms

logger = logging.getLogger(__name__)


@dataclass
class StreamConfig:
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2  # 16-bit PCM

    silence_threshold: float = 0.01  # RMS below this is silence
    silence_duration: float = 0.8  # seconds of silence before transcribing
    min_speech_duration: float = 0.5  # shorter speech is treated as noise
    max_buffer_duration: float = 300.0  # force a transcription beyond this
    preroll_duration: float = 0.0  # quiet audio kept before speech starts (0 = legacy behaviour)

    chunk_duration: float = 0.1

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.sample_width


@dataclass
class StreamSession:
    session_id: str
    config: StreamConfig = field(default_factory=StreamConfig)

    audio_buffer: bytearray = field(default_factory=bytearray)
    preroll: Deque[bytes] = field(default_factory=deque)
    preroll_bytes: int = 0  # size of the pre-roll audio at the start of audio_buffer

    is_speaking: bool = False
    silence_start: Optional[float] = None
    speech_start: Optional[float] = None
    last_chunk_time: float = field(default_factory=time.time)

    is_processing: bool = False
    chunks_received: int = 0
    total_transcriptions: int = 0

    @property
    def buffer_duration(self) -> float:
        bps = self.config.bytes_per_second
        return len(self.audio_buffer) / bps if bps else 0.0

    @property
    def speech_duration(self) -> float:
        """Buffered audio excluding the pre-roll (what decides speech vs noise)."""
        bps = self.config.bytes_per_second
        return (len(self.audio_buffer) - self.preroll_bytes) / bps if bps else 0.0

    def clear_buffer(self) -> None:
        self.audio_buffer = bytearray()
        self.preroll_bytes = 0
        self.preroll.clear()
        self.is_speaking = False
        self.silence_start = None
        self.speech_start = None

    def remember_quiet(self, chunk: bytes) -> None:
        """Keep the most recent quiet audio, up to ``preroll_duration`` seconds."""
        limit = int(self.config.preroll_duration * self.config.bytes_per_second)
        if limit <= 0:
            return
        self.preroll.append(chunk)
        total = sum(len(c) for c in self.preroll)
        while self.preroll and total - len(self.preroll[0]) >= limit:
            total -= len(self.preroll.popleft())


class AudioStreamService:
    """Manages live streaming sessions: chunk accumulation, VAD, extraction."""

    def __init__(self) -> None:
        self.active_sessions: Dict[str, StreamSession] = {}

    def create_session(
        self, session_id: str, config: Optional[StreamConfig] = None
    ) -> StreamSession:
        session = StreamSession(session_id=session_id, config=config or StreamConfig())
        self.active_sessions[session_id] = session
        logger.info("Stream session created: %s", session_id)
        return session

    def get_session(self, session_id: str) -> Optional[StreamSession]:
        return self.active_sessions.get(session_id)

    def remove_session(self, session_id: str) -> None:
        session = self.active_sessions.pop(session_id, None)
        if session is not None:
            session.clear_buffer()
            logger.info("Stream session removed: %s", session_id)

    def process_chunk(
        self, session: StreamSession, chunk: bytes, now: Optional[float] = None
    ) -> dict:
        """Feed one PCM chunk through the VAD.

        Returns ``{"action": "continue" | "transcribe" | "silence",
        "buffer_duration", "is_speaking", "rms"}``. ``now`` (seconds) is
        injectable so tests can control the clock; silence is measured in
        wall-clock arrival time, as in the legacy implementation.
        """
        now = time.time() if now is None else now
        session.chunks_received += 1
        session.last_chunk_time = now

        rms = compute_rms(chunk, session.config.sample_width)
        is_voice = rms > session.config.silence_threshold

        result = {
            "action": "continue",
            "buffer_duration": session.buffer_duration,
            "is_speaking": session.is_speaking,
            "rms": round(rms, 6),
        }

        if is_voice:
            if not session.is_speaking:
                session.is_speaking = True
                session.speech_start = now
                if session.preroll:  # the quiet lead-in may hold the start of the word
                    lead_in = b"".join(session.preroll)
                    session.audio_buffer.extend(lead_in)
                    session.preroll_bytes = len(lead_in)
                    session.preroll.clear()
            session.audio_buffer.extend(chunk)
            session.silence_start = None
            result["is_speaking"] = True

        elif session.is_speaking:
            if session.silence_start is None:
                session.silence_start = now

            # keep audio during the gap so trailing words are captured
            session.audio_buffer.extend(chunk)

            if now - session.silence_start >= session.config.silence_duration:
                if session.speech_duration >= session.config.min_speech_duration:
                    result["action"] = "transcribe"
                    logger.info(
                        "[%s] silence after %.1fs of speech -> transcribe",
                        session.session_id,
                        session.buffer_duration,
                    )
                else:
                    result["action"] = "silence"  # too short: noise
                    session.clear_buffer()
        else:
            session.remember_quiet(chunk)
            result["action"] = "silence"

        if (
            session.buffer_duration >= session.config.max_buffer_duration
            and len(session.audio_buffer) > 0
        ):
            result["action"] = "transcribe"
            logger.info(
                "[%s] max buffer %.1fs reached -> force transcribe",
                session.session_id,
                session.buffer_duration,
            )

        result["buffer_duration"] = round(session.buffer_duration, 2)
        return result

    def extract_audio_for_transcription(self, session: StreamSession) -> Optional[str]:
        """Write the buffered audio to a temp WAV file and clear the buffer.

        Returns the file path, or ``None`` if there was nothing buffered. The
        caller owns the file and must delete it.
        """
        if not session.audio_buffer:
            return None

        try:
            audio_data = bytes(session.audio_buffer)
            session.clear_buffer()
            session.total_transcriptions += 1

            fd, path = tempfile.mkstemp(suffix=".wav", prefix="stream_audio_")
            os.close(fd)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(session.config.channels)
                wf.setsampwidth(session.config.sample_width)
                wf.setframerate(session.config.sample_rate)
                wf.writeframes(audio_data)

            duration = len(audio_data) / session.config.bytes_per_second
            logger.info("[%s] extracted %.1fs audio -> %s", session.session_id, duration, path)
            return path
        except Exception as exc:
            logger.error("Failed to extract audio: %s", exc)
            return None

    def get_stats(self) -> dict:
        return {
            "active_sessions": len(self.active_sessions),
            "sessions": {
                sid: {
                    "chunks_received": s.chunks_received,
                    "buffer_duration": round(s.buffer_duration, 2),
                    "is_speaking": s.is_speaking,
                    "total_transcriptions": s.total_transcriptions,
                }
                for sid, s in self.active_sessions.items()
            },
        }
