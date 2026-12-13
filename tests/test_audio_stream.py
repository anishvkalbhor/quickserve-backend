import wave

import pytest

from quickserve.audio.stream import AudioStreamService, StreamConfig
from quickserve.audio.vad import compute_rms
from tests.audio_utils import LOUD, QUIET, pcm_chunk


# ── VAD primitive ───────────────────────────────────────────────────────

def test_rms_of_silence_and_signal():
    assert compute_rms(QUIET) == 0.0
    assert compute_rms(pcm_chunk(32767)) == pytest.approx(1.0, abs=1e-3)
    assert compute_rms(pcm_chunk(16384)) == pytest.approx(0.5, abs=1e-3)
    assert compute_rms(pcm_chunk(-16384)) == pytest.approx(0.5, abs=1e-3)  # sign-agnostic


def test_rms_handles_degenerate_input():
    assert compute_rms(b"") == 0.0
    assert compute_rms(b"\x01") == 0.0                       # shorter than one sample
    assert compute_rms(pcm_chunk(16384) + b"\x7f") == pytest.approx(0.5, abs=1e-3)  # odd trailing byte


# ── utterance segmentation ──────────────────────────────────────────────

def _service(**cfg):
    svc = AudioStreamService()
    config = StreamConfig(silence_duration=0.8, min_speech_duration=0.3, **cfg)
    return svc, svc.create_session("s1", config)


def test_speech_then_enough_silence_triggers_transcribe():
    svc, session = _service()
    t = 0.0
    for _ in range(5):                                       # 5 chunks of speech
        r = svc.process_chunk(session, LOUD, now=t)
        assert r["action"] == "continue" and r["is_speaking"] is True
        t += 0.125                                           # exact in binary: no float drift

    r = svc.process_chunk(session, QUIET, now=t)             # silence begins at t=0.625
    assert r["action"] == "continue" and session.silence_start == t
    r = svc.process_chunk(session, QUIET, now=t + 0.5)       # 0.5 s of silence: not enough
    assert r["action"] == "continue"
    r = svc.process_chunk(session, QUIET, now=t + 0.875)     # >= 0.8 s: utterance ended
    assert r["action"] == "transcribe"
    assert r["buffer_duration"] == pytest.approx(0.8, abs=0.01)  # 5 speech + 3 gap chunks kept


def test_speech_resuming_cancels_silence_timer():
    svc, session = _service()
    svc.process_chunk(session, LOUD, now=0.0)
    svc.process_chunk(session, QUIET, now=0.1)
    assert session.silence_start == 0.1
    svc.process_chunk(session, LOUD, now=0.5)
    assert session.silence_start is None and session.is_speaking


def test_short_noise_is_discarded():
    svc, session = _service(sample_rate=16000)
    session.config.min_speech_duration = 0.5
    svc.process_chunk(session, LOUD, now=0.0)                # 0.1 s blip
    svc.process_chunk(session, QUIET, now=0.1)
    r = svc.process_chunk(session, QUIET, now=1.0)           # silence long enough, speech too short
    assert r["action"] == "silence"
    assert len(session.audio_buffer) == 0 and not session.is_speaking


def test_silence_without_speech_buffers_nothing():
    svc, session = _service()
    for i in range(10):
        r = svc.process_chunk(session, QUIET, now=i * 0.1)
        assert r["action"] == "silence"
    assert len(session.audio_buffer) == 0


def test_max_buffer_forces_transcription():
    svc, session = _service(max_buffer_duration=0.25)
    assert svc.process_chunk(session, LOUD, now=0.0)["action"] == "continue"
    assert svc.process_chunk(session, LOUD, now=0.1)["action"] == "continue"
    assert svc.process_chunk(session, LOUD, now=0.2)["action"] == "transcribe"


def test_chunk_counter_and_rms_reported():
    svc, session = _service()
    r = svc.process_chunk(session, LOUD, now=0.0)
    assert session.chunks_received == 1 and r["rms"] > 0.3


# ── extraction ──────────────────────────────────────────────────────────

def test_extract_writes_valid_wav_and_resets(tmp_path):
    svc, session = _service()
    for i in range(3):
        svc.process_chunk(session, LOUD, now=i * 0.1)

    path = svc.extract_audio_for_transcription(session)
    try:
        with wave.open(path, "rb") as wav:
            assert wav.getframerate() == 16000
            assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
            assert wav.getnframes() == 3 * 1600
    finally:
        import os
        os.remove(path)

    assert len(session.audio_buffer) == 0 and not session.is_speaking
    assert session.total_transcriptions == 1
    assert svc.extract_audio_for_transcription(session) is None   # nothing left


def test_session_registry_and_stats():
    svc = AudioStreamService()
    session = svc.create_session("abc")
    assert svc.get_session("abc") is session
    svc.process_chunk(session, LOUD, now=0.0)
    assert svc.get_stats()["sessions"]["abc"]["chunks_received"] == 1
    svc.remove_session("abc")
    assert svc.get_session("abc") is None and svc.get_stats()["active_sessions"] == 0
    svc.remove_session("abc")   # idempotent
