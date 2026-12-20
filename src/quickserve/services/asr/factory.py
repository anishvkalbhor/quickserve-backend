"""Select the ASR backend from settings (``ASR_BACKEND``)."""

import logging
from typing import Optional

from quickserve.core.config import Settings
from quickserve.services.asr.base import ASRService

logger = logging.getLogger(__name__)


def build_asr(settings: Settings) -> Optional[ASRService]:
    """Return the configured ASR service, or ``None`` when ASR is disabled."""
    backend = settings.asr_backend.strip().lower()

    if backend in {"none", "off", "disabled", ""}:
        logger.info("ASR disabled (ASR_BACKEND=%s); voice endpoints will return 503", backend or "none")
        return None

    if backend == "local_whisper":
        from quickserve.services.asr.local_whisper import LocalWhisperASR

        return LocalWhisperASR(settings)

    if backend in {"hosted", "groq", "api"}:
        from quickserve.services.asr.hosted import HostedWhisperASR

        return HostedWhisperASR(settings)

    raise ValueError(
        f"Unknown ASR_BACKEND {settings.asr_backend!r}. Use 'local_whisper', 'hosted' or 'none'."
    )
