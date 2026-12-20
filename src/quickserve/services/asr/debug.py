"""Optional capture of what speech recognition actually received.

Enabled by ``ASR_DEBUG_DIR``. Each utterance is saved as the exact audio file
the recogniser was given plus a JSON sidecar (what it heard, language, timing).
Replay the folder with ``scripts/asr_compare.py`` to measure changes against
real voices instead of guessing. Off by default: it stores customers' voices.
"""

import json
import logging
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from quickserve.services.asr.base import TranscriptionResult

logger = logging.getLogger(__name__)


def save_asr_sample(
    audio_path: str,
    debug_dir: str,
    *,
    channel: str,
    language: str,
    result: Optional[TranscriptionResult] = None,
    error: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """Copy *audio_path* into *debug_dir* with a JSON sidecar. Never raises."""
    if not debug_dir:
        return None
    try:
        folder = Path(debug_dir)
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        target = folder / f"{stem}{Path(audio_path).suffix or '.wav'}"
        shutil.copyfile(audio_path, target)

        meta: Dict[str, Any] = {
            "audio": target.name,
            "channel": channel,
            "language": language,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "heard": result.text if result else None,
            "detected_languages": result.detected_languages if result else None,
            "no_speech_prob": result.no_speech_prob if result else None,
            "speech_seconds": result.speech_seconds if result else None,
            "error": error,
            # fill this in by hand to turn the sample into a test case for scripts/asr_compare.py
            "expected": None,
        }
        if extra:
            meta.update(extra)
        target.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return target
    except Exception as exc:  # diagnostics must never break ordering
        logger.warning("Could not save ASR debug sample: %s", exc)
        return None
