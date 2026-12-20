"""Voice and speech endpoints (REST counterparts of the WebSocket stream)."""

import logging
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from quickserve.api.deps import get_services
from quickserve.container import Services
from quickserve.services.asr.base import ASRUnavailableError
from quickserve.services.asr.debug import save_asr_sample

logger = logging.getLogger(__name__)
router = APIRouter(tags=["voice"])

_SAFE_SUFFIX = re.compile(r"^\.[a-z0-9]{1,5}$")
NO_CACHE = {"Cache-Control": "no-cache"}


class TTSRequest(BaseModel):
    text: str = ""


def _upload_suffix(filename: Optional[str]) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix if _SAFE_SUFFIX.fullmatch(suffix) else ".webm"


@router.post("/process-voice-order")
async def process_voice_order(
    audio: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    services: Services = Depends(get_services),
):
    """Uploaded audio -> transcript -> LLM turn -> spoken reply (as a URL)."""
    # (the legacy code raised this inside its try block, so it surfaced as a 500)
    if not services.asr_available:
        raise HTTPException(status_code=503, detail="Speech recognition not available")

    limit = services.settings.max_upload_bytes
    content = await audio.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"Audio larger than {limit} bytes")

    fd, temp_path = tempfile.mkstemp(suffix=_upload_suffix(audio.filename), prefix="qs_voice_")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)

        try:
            result = await services.asr.transcribe(temp_path)
        except ASRUnavailableError:
            raise HTTPException(status_code=503, detail="Speech recognition not available")
        save_asr_sample(
            temp_path, services.settings.asr_debug_dir, channel="rest", language="english", result=result
        )

        transcription = result.text.strip()
        language = result.detected_languages[0] if result.detected_languages else "english"
        logger.info("Transcription: %r (languages=%s)", transcription, result.detected_languages)

        turn = await services.conversation.process_turn(
            user_message=transcription,
            session_id=session_id,
            language=language,
            channel="voice",
        )
        current_order = turn["current_order"]

        ai_audio_url = None
        try:
            audio_file = await services.tts.speak_text(turn["ai_response"])
            if audio_file:
                ai_audio_url = f"/api/get-audio/{os.path.basename(audio_file)}"
        except Exception as exc:
            logger.error("TTS generation error: %s", exc)

        return {
            "success": True,
            "session_id": turn["session_id"],
            "transcription": transcription,
            "confidence": result.confidence,
            "ai_response": turn["ai_response"],
            "ai_audio_url": ai_audio_url,
            "order_items": current_order.get("items", []),
            "order_total": current_order.get("total", 0),
            "conversation_state": turn.get("ai_action", "general"),
            "order_finalized": turn.get("order_finalized", False),
            "timestamp": int(time.time()),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Voice processing error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Voice processing failed: {exc}")
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


@router.post("/text-to-speech")
async def text_to_speech(body: TTSRequest, services: Services = Depends(get_services)):
    """Synthesize speech for *text*. Returns an MP3, or JSON ``success: false``."""
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    try:
        audio_file = await services.tts.speak_text(text)
    except Exception as exc:
        logger.error("TTS error: %s", exc)
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}")

    if audio_file and os.path.exists(audio_file):
        return FileResponse(
            audio_file, media_type="audio/mpeg", filename="speech.mp3", headers=NO_CACHE
        )
    return JSONResponse(
        content={"success": False, "message": "TTS not available, but text processed", "text": text}
    )


@router.get("/get-audio/{filename}")
async def get_audio(filename: str, services: Services = Depends(get_services)):
    """Serve a generated MP3 by exact name (names are validated, files expire)."""
    path = services.tts.resolve_audio_file(filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(path, media_type="audio/mpeg", filename=filename, headers=NO_CACHE)


@router.get("/whisper-status")
async def whisper_status(services: Services = Depends(get_services)):
    """Speech-recognition engine status."""
    try:
        info = services.asr.info() if services.asr else {"available": False, "backend": "none"}
        return {"success": True, "whisper": info}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
