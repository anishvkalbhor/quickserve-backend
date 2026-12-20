"""WebSocket endpoint for real-time voice ordering.

    browser mic (PCM) -> VAD -> ASR -> ConversationService (LLM) -> TTS -> browser

The protocol is documented in ``docs/websocket-protocol.md`` and built from
``ws/protocol.py``. One ``StreamConnection`` holds the state of one client.

Echo prevention: the server sends ``tts_start`` before speaking and ignores
microphone audio until the client reports ``client_tts_done``.
"""

import asyncio
import base64
import json
import logging
import os
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from quickserve.api.deps import get_services
from quickserve.audio.stream import StreamConfig, StreamSession
from quickserve.container import Services
from quickserve.services.asr.debug import save_asr_sample
from quickserve.ws import protocol

logger = logging.getLogger(__name__)

router = APIRouter()

PROCESSING_FAILED_REPLY = "Sorry, I had trouble processing that. Could you repeat?"


@router.websocket("/ws/audio-stream")
async def audio_stream_websocket(
    websocket: WebSocket, services: Services = Depends(get_services)
) -> None:
    await websocket.accept()
    logger.info("WebSocket connection accepted")
    await StreamConnection(websocket, services).run()


class StreamConnection:
    """State and behaviour for a single voice-stream client."""

    def __init__(self, websocket: WebSocket, services: Services) -> None:
        self._ws = websocket
        self._services = services

        self.ws_session_id: Optional[str] = None  # this connection
        self.session_id: Optional[str] = None  # the persistent order session
        self.stream: Optional[StreamSession] = None
        self.language = "english"
        self.tts_voice: Optional[str] = None
        self.tts_playing = False  # True from TTS delivery until client_tts_done

    # ── transport helpers ────────────────────────────────────────────────

    def _is_open(self) -> bool:
        return self._ws.client_state == WebSocketState.CONNECTED

    async def _send(self, message: dict) -> None:
        """Send JSON; never raises (the client may have gone away)."""
        try:
            if self._is_open():
                await self._ws.send_json(protocol.json_safe(message))
        except Exception as exc:
            logger.warning("WebSocket send failed: %s", exc)

    # ── lifecycle ────────────────────────────────────────────────────────

    async def run(self) -> None:
        try:
            if not await self._handshake():
                return
            await self._message_loop()
        except WebSocketDisconnect:
            logger.info("WebSocket disconnected: %s", self.ws_session_id)
        except Exception as exc:
            logger.error("WebSocket error for %s: %s", self.ws_session_id, exc, exc_info=True)
            try:
                await self._ws.close(code=protocol.CLOSE_SERVER_ERROR, reason=str(exc)[:120])
            except Exception:
                pass
        finally:
            if self.ws_session_id:
                self._services.audio_streams.remove_session(self.ws_session_id)
                logger.info("Stream session cleaned up: %s", self.ws_session_id)

    async def _handshake(self) -> bool:
        """Expect ``{"type": "start", ...}``, create sessions, ack with ``listening``."""
        raw = await self._ws.receive_text()
        try:
            init = json.loads(raw)
        except json.JSONDecodeError:
            init = {}

        if not isinstance(init, dict) or init.get("type") != protocol.CLIENT_START:
            await self._ws.close(code=protocol.CLOSE_BAD_HANDSHAKE, reason="Expected start message")
            return False

        settings = self._services.settings
        self.ws_session_id = str(uuid.uuid4())
        self.session_id = init.get("session_id")
        self.language = (init.get("language") or "english").strip().lower()
        self.tts_voice = init.get("tts_voice")

        client_config = init.get("config") or {}
        config = StreamConfig(
            sample_rate=client_config.get("sample_rate", 16000),
            channels=client_config.get("channels", 1),
            sample_width=client_config.get("sample_width", 2),
            silence_threshold=client_config.get("silence_threshold", settings.stream_silence_threshold),
            silence_duration=client_config.get("silence_duration", settings.stream_silence_duration),
            min_speech_duration=client_config.get(
                "min_speech_duration", settings.stream_min_speech_duration
            ),
            preroll_duration=client_config.get("preroll_duration", settings.stream_preroll_seconds),
        )
        self.stream = self._services.audio_streams.create_session(self.ws_session_id, config)

        if not self.session_id:
            try:
                session = await self._services.sessions.get_or_create_session(
                    None, self._services.menu.get_cache_version()
                )
                self.session_id = session["session_id"]
            except Exception as exc:
                logger.warning("Could not create order session: %s", exc)
                self.session_id = self.ws_session_id

        await self._send(protocol.listening(self.session_id, self.ws_session_id))
        return True

    async def _message_loop(self) -> None:
        while True:
            message = await self._ws.receive()
            if message["type"] == "websocket.disconnect":
                logger.info("Client disconnected: %s", self.ws_session_id)
                return

            if message.get("text") is not None:
                if await self._handle_text(message["text"]):
                    return
            elif message.get("bytes") is not None:
                await self._handle_audio(message["bytes"])

    # ── incoming messages ────────────────────────────────────────────────

    async def _handle_text(self, raw: str) -> bool:
        """Handle a JSON command. Returns True when the connection should end."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Ignoring non-JSON text message")
            return False

        msg_type = data.get("type") if isinstance(data, dict) else None

        if msg_type == protocol.CLIENT_STOP:
            logger.info("Client requested stop: %s", self.ws_session_id)
            if self._is_open():
                # process whatever is still buffered before closing
                if await self._process_and_respond():
                    self.tts_playing = True
                await self._send(protocol.stream_stopped())
            return True

        if msg_type == protocol.CLIENT_TTS_DONE:
            self.tts_playing = False
            await self._send(protocol.listening())
        return False

    async def _handle_audio(self, chunk: bytes) -> None:
        if self.tts_playing:  # echo prevention: drop mic audio while speaking
            return

        streams = self._services.audio_streams
        result = streams.process_chunk(self.stream, chunk)

        if self.stream.chunks_received % 5 == 0:  # throttled VAD feedback
            await self._send(
                protocol.vad(
                    result.get("is_speaking", False),
                    result.get("rms", 0),
                    result.get("buffer_duration", 0),
                )
            )

        if result.get("action") == "transcribe":
            if await self._process_and_respond():
                self.tts_playing = True

    # ── the voice pipeline ───────────────────────────────────────────────

    async def _process_and_respond(self) -> bool:
        """Buffered audio -> ASR -> LLM turn -> TTS.

        Returns True if TTS audio was delivered (the caller then holds the
        mic until ``client_tts_done``).
        """
        self.stream.is_processing = True
        delivered = False
        try:
            if not self._is_open():
                return False

            await self._send(protocol.processing())

            audio_path = self._services.audio_streams.extract_audio_for_transcription(self.stream)
            if not audio_path:
                return False  # nothing buffered (``listening`` is sent below)

            try:
                delivered = await self._run_turn(audio_path)
            finally:
                if os.path.exists(audio_path):
                    try:
                        os.remove(audio_path)
                    except OSError:
                        pass
        except Exception as exc:
            logger.error("Process-and-respond error: %s", exc, exc_info=True)
        finally:
            self.stream.is_processing = False
            if not delivered:
                await self._send(protocol.listening())
        return delivered

    async def _run_turn(self, audio_path: str) -> bool:
        services = self._services

        # 1. speech -> text
        if not services.asr_available:
            await self._send(protocol.error("Speech recognition is not available."))
            return False
        debug_dir = services.settings.asr_debug_dir
        try:
            result = await services.asr.transcribe(audio_path, self.language)
        except Exception as exc:
            logger.error("Transcription failed: %s", exc)
            save_asr_sample(audio_path, debug_dir, channel="stream", language=self.language, error=str(exc))
            await self._send(protocol.error("Transcription failed."))
            return False
        save_asr_sample(
            audio_path, debug_dir, channel="stream", language=self.language, result=result,
            extra={"session_id": self.session_id},
        )

        if not self._is_open():
            return False

        text = result.text.strip()
        if not text:
            await self._send(protocol.transcript("", message="No speech detected"))
            return False

        detected = result.detected_languages or ["english"]
        await self._send(
            protocol.transcript(text, language=detected[0], confidence=result.confidence)
        )
        logger.info("Transcript: %r (conf=%s, langs=%s)", text, result.confidence, detected)

        # 2. LLM turn. TTS starts as soon as the reply text is known, while
        #    the rest of the JSON (cart, totals) is still being parsed.
        tts_task: Optional[asyncio.Task] = None

        async def on_response_ready(response_text: str) -> None:
            nonlocal tts_task
            if self._is_open() and response_text:
                tts_task = asyncio.create_task(self._stream_tts(response_text))

        ai_response = PROCESSING_FAILED_REPLY
        try:
            turn = await services.conversation.process_turn(
                user_message=text,
                session_id=self.session_id,
                language=detected[0],
                channel="voice_stream",
                on_response_ready=on_response_ready,
            )
            # keep following the session the turn actually used (a stale or
            # unknown client id would otherwise start a new session every turn)
            self.session_id = turn["session_id"]
            ai_response = turn["ai_response"]

            if not self._is_open():
                return False

            await self._send(protocol.order_update(turn["current_order"], turn["session_id"]))
            await self._send(protocol.ai_response(turn))

            payment = turn.get("payment")
            if payment and str(payment.get("status") or "").lower() in {"created", "pending"}:
                await self._send(protocol.payment_required(turn))

        except Exception as exc:
            logger.error("AI processing error: %s", exc, exc_info=True)
            await self._send(protocol.ai_response_error(PROCESSING_FAILED_REPLY, "processing_failed"))

        # 3. wait for the early TTS, or speak now if the callback never fired
        delivered = False
        if tts_task is not None:
            try:
                delivered = await tts_task
            except Exception as exc:
                logger.error("TTS task error: %s", exc)
        elif ai_response and self._is_open():
            delivered = await self._stream_tts(ai_response)
        return delivered

    async def _stream_tts(self, text: str) -> bool:
        """Stream TTS to the client. Returns True if audio was delivered.

        Sends progressive ``tts_audio_chunk`` messages plus one combined
        ``tts_audio`` (what the current frontend plays). If no audio could be
        produced it sends ``tts_end`` so the client resumes its microphone;
        the legacy code left both sides waiting forever in that case.
        """
        tts = self._services.tts
        started = False
        delivered = False
        try:
            if not tts.initialized:
                await tts.initialize()

            await self._send(protocol.tts_start())
            started = True

            audio = bytearray()
            seq = 0
            async for chunk in tts.stream_speak_text(text, self.language, self.tts_voice):
                if not self._is_open():
                    logger.warning("WebSocket closed during TTS streaming")
                    break
                audio.extend(chunk)
                await self._send(
                    protocol.tts_audio_chunk(base64.b64encode(chunk).decode("ascii"), seq)
                )
                seq += 1

            if audio and self._is_open():
                combined = bytes(audio)
                await self._send(
                    protocol.tts_audio(base64.b64encode(combined).decode("ascii"), len(combined))
                )
                delivered = True
            logger.info("TTS streamed: %d chunks, %d bytes", seq, len(audio))
        except Exception as exc:
            logger.error("TTS streaming error: %s", exc)
        finally:
            if self._is_open():
                await self._send(protocol.tts_audio_end())
                if started and not delivered:
                    await self._send(protocol.tts_end())
        return delivered
