"""The speech-recognition contract.

Everything that needs a transcript depends on ``ASRService``, never on a
specific engine. Adding a hosted backend (e.g. a free cloud Whisper API for
GPU-less hosting) means one new subclass plus a line in ``factory.py``.
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class ASRUnavailableError(RuntimeError):
    """Raised when transcription is requested but the engine is not ready."""


@dataclass
class TranscriptionResult:
    text: str
    language: str = "en"
    detected_languages: List[str] = field(default_factory=lambda: ["english"])
    confidence: float = 0.0
    no_speech_prob: Optional[float] = None  # the engine's own "this was not speech" probability
    speech_seconds: Optional[float] = None  # speech found by the speech detector, if it ran

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ASRService(ABC):
    name: str = "asr"

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """True once the engine is loaded and can transcribe."""

    @abstractmethod
    async def initialize(self) -> bool:
        """Load the engine. Must not raise; returns availability instead."""

    @abstractmethod
    async def transcribe(self, audio_path: str, language: str = "english") -> TranscriptionResult:
        """Transcribe an audio file. Raises ``ASRUnavailableError`` if not ready."""

    def info(self) -> Dict[str, Any]:
        return {"available": self.is_available, "backend": self.name}

    def set_vocabulary(self, terms: List[str]) -> None:
        """Domain words (menu item names) the engine should favour. Optional."""

    @property
    def gpu_status(self) -> str:
        """``available`` | ``cpu_only`` | ``not_detected`` (shown by /api/health)."""
        return "not_detected"

    async def close(self) -> None:
        """Release resources (models, GPU memory)."""
