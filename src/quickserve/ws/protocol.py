"""Wire format of the ``/ws/audio-stream`` protocol.

Every message the server sends is built here, so the protocol is defined in
one place (see ``docs/websocket-protocol.md``). The shapes are identical to
the legacy backend: the existing frontend client relies on them.
"""

from datetime import datetime
from typing import Any, Dict, Optional


# ── client -> server ────────────────────────────────────────────────────
CLIENT_START = "start"
CLIENT_STOP = "stop"
CLIENT_TTS_DONE = "client_tts_done"

# ── server -> client ────────────────────────────────────────────────────
LISTENING = "listening"
VAD = "vad"
PROCESSING = "processing"
TRANSCRIPT = "transcript"
ORDER_UPDATE = "order_update"
AI_RESPONSE = "ai_response"
PAYMENT_REQUIRED = "payment_required"
TTS_START = "tts_start"
TTS_AUDIO_CHUNK = "tts_audio_chunk"  # progressive chunk (new clients)
TTS_AUDIO = "tts_audio"  # whole clip (what the current frontend plays)
TTS_AUDIO_END = "tts_audio_end"
TTS_END = "tts_end"  # "no audio will play": client must resume the mic
STREAM_STOPPED = "stream_stopped"
ERROR = "error"

# ── close codes ─────────────────────────────────────────────────────────
CLOSE_BAD_HANDSHAKE = 4000
CLOSE_SERVER_ERROR = 4500


def json_safe(obj: Any) -> Any:
    """Recursively turn datetimes into ISO strings so ``send_json`` works."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    return obj


def listening(session_id: Optional[str] = None, ws_session_id: Optional[str] = None) -> Dict[str, Any]:
    """Ready for audio. The first one (handshake ack) carries the ids."""
    msg: Dict[str, Any] = {"type": LISTENING}
    if session_id is not None:
        msg["session_id"] = session_id
        msg["ws_session_id"] = ws_session_id
    return msg


def vad(is_speaking: bool, rms: float, buffer_duration: float) -> Dict[str, Any]:
    return {
        "type": VAD,
        "is_speaking": is_speaking,
        "rms": rms,
        "buffer_duration": buffer_duration,
    }


def processing() -> Dict[str, Any]:
    return {"type": PROCESSING}


def transcript(text: str, language: Optional[str] = None, confidence: Optional[float] = None,
               message: Optional[str] = None) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"type": TRANSCRIPT, "text": text}
    if message is not None:
        msg["message"] = message
    if language is not None:
        msg["language"] = language
    if confidence is not None:
        msg["confidence"] = confidence
    return msg


def order_update(order: Dict[str, Any], session_id: str) -> Dict[str, Any]:
    return {
        "type": ORDER_UPDATE,
        "order": order,
        "session_id": session_id,
        "order_version": order.get("order_version", 0),
    }


def ai_response(turn: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": AI_RESPONSE,
        "text": turn["ai_response"],
        "order": turn["current_order"],
        "action": turn.get("ai_action", "general"),
        "session_id": turn["session_id"],
        "payment": turn.get("payment"),
        "language": turn.get("language_detected", "en"),
        "order_finalized": turn.get("order_finalized", False),
    }


def ai_response_error(text: str, error: str) -> Dict[str, Any]:
    return {"type": AI_RESPONSE, "text": text, "error": error}


def payment_required(turn: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": PAYMENT_REQUIRED,
        "session_id": turn["session_id"],
        "payment": turn["payment"],
        "order": turn["current_order"],
    }


def tts_start() -> Dict[str, Any]:
    return {"type": TTS_START}


def tts_audio_chunk(audio_b64: str, seq: int) -> Dict[str, Any]:
    return {"type": TTS_AUDIO_CHUNK, "audio": audio_b64, "seq": seq, "format": "mp3"}


def tts_audio(audio_b64: str, size: int) -> Dict[str, Any]:
    return {"type": TTS_AUDIO, "audio": audio_b64, "format": "mp3", "size": size}


def tts_audio_end() -> Dict[str, Any]:
    return {"type": TTS_AUDIO_END, "format": "mp3"}


def tts_end() -> Dict[str, Any]:
    return {"type": TTS_END}


def stream_stopped() -> Dict[str, Any]:
    return {"type": STREAM_STOPPED}


def error(message: str) -> Dict[str, Any]:
    return {"type": ERROR, "message": message}
