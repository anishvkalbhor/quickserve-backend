"""WebSocket protocol tests: the whole voice loop with fake ASR/LLM/TTS."""

import base64
import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from quickserve.main import create_app
from tests.audio_utils import LOUD, QUIET
from tests.fakes import FakeASR, FakeLLM, FakeTTS, make_services

# end an utterance on the first silent chunk, and accept very short speech
FAST = {"silence_duration": 0, "min_speech_duration": 0}


def start_msg(session_id=None, **extra):
    msg = {"type": "start", "language": "english", "tts_voice": "en-US-AriaNeural", "config": FAST}
    if session_id:
        msg["session_id"] = session_id
    msg.update(extra)
    return msg


def say(ws, loud_chunks=4):
    """One utterance: speech chunks, then one silent chunk that ends it."""
    for _ in range(loud_chunks):
        ws.send_bytes(LOUD)
    ws.send_bytes(QUIET)


def collect(ws, until, limit=40):
    """Read messages until every type in *until* has been seen."""
    seen, wanted = [], set(until)
    for _ in range(limit):
        msg = ws.receive_json()
        seen.append(msg)
        wanted.discard(msg["type"])
        if not wanted:
            return seen
    raise AssertionError(f"never saw {wanted}; got {[m['type'] for m in seen]}")


def types(messages):
    return [m["type"] for m in messages]


@pytest.fixture
def asr():
    return FakeASR("one zinger burger please")


@pytest.fixture
def tts(tmp_path):
    return FakeTTS(audio_dir=tmp_path)


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def services(asr, tts, llm):
    return make_services(asr=asr, tts=tts, llm=llm)


@pytest.fixture
def client(services):
    app = create_app()
    app.state.services = services
    return TestClient(app)


# ── handshake ───────────────────────────────────────────────────────────

def test_handshake_creates_session_and_acks(client, services):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ack = ws.receive_json()
    assert ack["type"] == "listening"
    assert ack["session_id"].startswith("session_") and ack["ws_session_id"]
    assert services.audio_streams.get_stats()["active_sessions"] == 0   # cleaned up on close


def test_handshake_keeps_client_supplied_session_id(client):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg(session_id="session_mine"))
        assert ws.receive_json()["session_id"] == "session_mine"


def test_wrong_first_message_closes_with_4000(client):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json({"type": "hello"})
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 4000


def test_non_json_first_message_closes_with_4000(client):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_text("not json")
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 4000


# ── the voice loop ──────────────────────────────────────────────────────

def test_full_utterance_flow(client, asr, tts, llm):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        sid = ws.receive_json()["session_id"]

        say(ws)
        msgs = collect(ws, {"processing", "transcript", "order_update", "ai_response", "tts_audio", "tts_audio_end"})

    by_type = {m["type"]: m for m in msgs}
    assert types(msgs).index("processing") < types(msgs).index("transcript")
    assert by_type["transcript"]["text"] == "one zinger burger please"
    assert by_type["transcript"]["confidence"] == 0.95 and by_type["transcript"]["language"] == "english"

    assert by_type["order_update"]["session_id"] == sid
    assert by_type["order_update"]["order"]["total"] == 199.0
    assert by_type["order_update"]["order_version"] == 1
    assert by_type["ai_response"]["text"] == "Added one Zinger Burger. Anything else?"
    assert by_type["ai_response"]["action"] == "general" and by_type["ai_response"]["order_finalized"] is False

    # TTS: start, progressive chunks, one combined clip, end. Chunks reassemble to the clip.
    chunks = [m for m in msgs if m["type"] == "tts_audio_chunk"]
    assert [c["seq"] for c in chunks] == [0, 1] and "tts_start" in types(msgs)
    combined = base64.b64decode(by_type["tts_audio"]["audio"])
    assert combined == b"MP3-AMP3-B" == b"".join(base64.b64decode(c["audio"]) for c in chunks)
    assert by_type["tts_audio"]["size"] == len(combined) and by_type["tts_audio"]["format"] == "mp3"
    assert "tts_end" not in types(msgs)

    assert asr.calls[0]["language"] == "english"
    assert llm.calls[0]["message"] == "one zinger burger please" and llm.calls[0]["has_callback"] is True
    assert tts.spoken[0][0] == "Added one Zinger Burger. Anything else?" and tts.spoken[0][2] == "en-US-AriaNeural"


def test_vad_feedback_is_throttled_to_every_fifth_chunk(client):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        for _ in range(5):
            ws.send_bytes(LOUD)
        vad = ws.receive_json()
    assert vad["type"] == "vad" and vad["is_speaking"] is True and vad["rms"] > 0.3
    assert vad["buffer_duration"] == pytest.approx(0.5)


def test_echo_prevention_until_client_reports_tts_done(client, asr):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        say(ws)
        collect(ws, {"ai_response", "tts_audio_end"})

        say(ws)                                  # mic audio while the reply plays: must be ignored
        ws.send_json({"type": "client_tts_done"})
        assert ws.receive_json() == {"type": "listening"}   # nothing else was queued before it
        assert len(asr.calls) == 1

        say(ws)                                  # now the mic is live again
        collect(ws, {"ai_response"})
        assert len(asr.calls) == 2


def test_second_turn_reuses_the_session_and_history(client, llm):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        say(ws)
        first = collect(ws, {"order_update", "tts_audio_end"})
        ws.send_json({"type": "client_tts_done"})
        assert ws.receive_json()["type"] == "listening"
        say(ws)
        second = collect(ws, {"order_update", "tts_audio_end"})

    sid1 = next(m for m in first if m["type"] == "order_update")["session_id"]
    sid2 = next(m for m in second if m["type"] == "order_update")["session_id"]
    assert sid1 == sid2
    assert len(llm.calls[1]["history"]) == 2


def test_unknown_client_session_id_is_replaced_and_then_followed(client, services):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg(session_id="session_does_not_exist"))
        ws.receive_json()
        say(ws)
        first = collect(ws, {"order_update", "tts_audio_end"})
        ws.send_json({"type": "client_tts_done"})
        ws.receive_json()
        say(ws)
        second = collect(ws, {"order_update", "tts_audio_end"})

    sid1 = next(m for m in first if m["type"] == "order_update")["session_id"]
    sid2 = next(m for m in second if m["type"] == "order_update")["session_id"]
    assert sid1 != "session_does_not_exist" and sid1 == sid2     # legacy created a new one every turn


def test_confirmation_sends_payment_required(client, llm):
    llm.result = {**llm.result, "confirm_order": True}
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        say(ws)
        msgs = collect(ws, {"ai_response", "payment_required", "tts_audio_end"})

    ai = next(m for m in msgs if m["type"] == "ai_response")
    pay = next(m for m in msgs if m["type"] == "payment_required")
    assert ai["action"] == "payment_required" and ai["order_finalized"] is True
    assert ai["text"].startswith("Your total is Rs 199.00")
    assert pay["payment"]["payment_id"] == "pay_test" and pay["order"]["total"] == 199.0


# ── stop ────────────────────────────────────────────────────────────────

def test_stop_with_nothing_buffered_just_acknowledges(client):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        ws.send_json({"type": "stop"})
        msgs = collect(ws, {"stream_stopped"})
    assert types(msgs)[-1] == "stream_stopped"


def test_stop_processes_audio_still_in_the_buffer(client, asr):
    # silence_duration is long, so nothing triggers until the client stops
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg(config={"silence_duration": 60, "min_speech_duration": 0}))
        ws.receive_json()
        for _ in range(3):
            ws.send_bytes(LOUD)
        ws.send_json({"type": "stop"})
        msgs = collect(ws, {"transcript", "ai_response", "stream_stopped"})
    assert len(asr.calls) == 1 and msgs[-1]["type"] in {"stream_stopped", "tts_audio_end", "tts_audio", "ai_response"}


# ── failure handling ────────────────────────────────────────────────────

def test_empty_transcript_reports_no_speech(client, asr):
    asr.text = "   "
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        say(ws)
        msgs = collect(ws, {"transcript", "listening"})
    transcript = next(m for m in msgs if m["type"] == "transcript")
    assert transcript["text"] == "" and transcript["message"] == "No speech detected"


def test_asr_not_available_sends_error_then_listening(asr, tts):
    asr.available = False
    app = create_app()
    app.state.services = make_services(asr=asr, tts=tts)
    with TestClient(app).websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        say(ws)
        msgs = collect(ws, {"error", "listening"})
    err = next(m for m in msgs if m["type"] == "error")
    assert "not available" in err["message"]


def test_asr_exception_sends_error_and_connection_survives(client, asr):
    asr.error = RuntimeError("cuda out of memory")
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        say(ws)
        msgs = collect(ws, {"error", "listening"})
        assert "cuda" not in json.dumps(msgs)           # internals are not leaked to the client

        asr.error = None                                # recovers on the next utterance
        say(ws)
        collect(ws, {"ai_response"})


def test_llm_failure_still_speaks_the_fallback_reply(client, llm):
    llm.error = RuntimeError("openrouter down")
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        say(ws)
        msgs = collect(ws, {"ai_response", "tts_audio_end"})
    ai = next(m for m in msgs if m["type"] == "ai_response")
    assert ai["text"] == "Sorry, I'm having a moment. Could you repeat that?"


def test_tts_failure_resumes_the_mic_instead_of_deadlocking(asr, tmp_path):
    """Legacy: no audio -> client never sent client_tts_done -> both sides waited forever."""
    app = create_app()
    app.state.services = make_services(asr=asr, tts=FakeTTS(audio_dir=tmp_path, fail=True))
    with TestClient(app).websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        say(ws)
        msgs = collect(ws, {"ai_response", "tts_start", "tts_audio_end", "tts_end", "listening"})
        assert "tts_audio" not in types(msgs)

        say(ws)                                         # the mic is NOT held: next turn works
        collect(ws, {"ai_response"})
        assert len(asr.calls) == 2


def test_invalid_json_command_is_ignored(client):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        ws.send_text("this is not json")
        ws.send_json({"type": "something_unknown"})
        ws.send_json({"type": "client_tts_done"})
        assert ws.receive_json() == {"type": "listening"}   # still alive and in sync


def test_disconnect_cleans_up_stream_session(client, services):
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json(start_msg())
        ws.receive_json()
        assert services.audio_streams.get_stats()["active_sessions"] == 1
    assert services.audio_streams.get_stats()["active_sessions"] == 0
