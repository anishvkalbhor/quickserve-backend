"""Speech-accuracy fixes: VAD pre-roll, menu vocabulary hint, debug capture."""

import json
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quickserve.audio.stream import AudioStreamService, StreamConfig
from quickserve.core.config import Settings
from quickserve.main import create_app
from quickserve.services.asr.base import TranscriptionResult
from quickserve.services.asr.debug import save_asr_sample
from quickserve.services.asr.local_whisper import LocalWhisperASR
from quickserve.services.asr.vocabulary import build_hint, menu_terms
from tests.audio_utils import LOUD, QUIET, pcm_chunk
from tests.fakes import FakeASR, FakeTTS, make_services

SOFT = pcm_chunk(200)  # RMS ~0.006: below the 0.01 threshold, but not silence (a soft "M-")
CHUNK_BYTES = len(LOUD)  # 0.1 s


def session_with(preroll: float, **cfg):
    svc = AudioStreamService()
    return svc, svc.create_session("s", StreamConfig(preroll_duration=preroll, silence_duration=0.3, min_speech_duration=0.3, **cfg))


# ── pre-roll ─────────────────────────────────────────────────────────────

def test_without_preroll_the_soft_start_of_a_word_is_lost():
    """The legacy behaviour (preroll 0): recording starts at the first loud chunk."""
    svc, s = session_with(0.0)
    svc.process_chunk(s, SOFT, now=0.0)
    svc.process_chunk(s, LOUD, now=0.1)
    assert bytes(s.audio_buffer) == LOUD


def test_preroll_keeps_the_soft_start_of_a_word():
    svc, s = session_with(0.25)
    svc.process_chunk(s, QUIET, now=0.0)
    svc.process_chunk(s, SOFT, now=0.1)
    svc.process_chunk(s, LOUD, now=0.2)
    assert bytes(s.audio_buffer) == QUIET + SOFT + LOUD
    assert s.preroll_bytes == 2 * CHUNK_BYTES
    assert s.speech_duration == pytest.approx(0.1)
    assert s.buffer_duration == pytest.approx(0.3)


def test_preroll_is_bounded_to_the_configured_duration():
    svc, s = session_with(0.25)
    for i in range(10):
        svc.process_chunk(s, pcm_chunk(i), now=i * 0.1)  # distinct quiet chunks
    svc.process_chunk(s, LOUD, now=1.0)
    # the newest chunks that cover 0.25 s: 3 x 0.1 s, oldest dropped
    assert bytes(s.audio_buffer) == pcm_chunk(7) + pcm_chunk(8) + pcm_chunk(9) + LOUD


@pytest.mark.parametrize("blip_chunks,expected", [(1, "silence"), (3, "transcribe")])
def test_preroll_never_changes_the_speech_or_noise_decision(blip_chunks, expected):
    """Pre-roll is excluded from the speech-length check, so a click is still discarded
    exactly as without pre-roll (if it counted, 0.5 s of lead-in would pass any blip)."""
    decisions = []
    for preroll in (0.0, 0.5):
        svc = AudioStreamService()
        s = svc.create_session("s", StreamConfig(preroll_duration=preroll, silence_duration=0.2, min_speech_duration=0.35))
        t = 0.0
        for _ in range(5):
            svc.process_chunk(s, QUIET, now=t)
            t += 0.1
        for _ in range(blip_chunks):
            svc.process_chunk(s, LOUD, now=t)
            t += 0.1
        svc.process_chunk(s, QUIET, now=t)
        decisions.append(svc.process_chunk(s, QUIET, now=t + 0.2)["action"])
    assert decisions == [expected, expected]


def test_real_speech_is_transcribed_with_its_lead_in(tmp_path):
    svc, s = session_with(0.2)
    svc.process_chunk(s, SOFT, now=0.0)
    for i in range(4):
        svc.process_chunk(s, LOUD, now=0.1 + i * 0.1)
    svc.process_chunk(s, QUIET, now=0.5)
    assert svc.process_chunk(s, QUIET, now=0.8)["action"] == "transcribe"

    path = svc.extract_audio_for_transcription(s)
    with wave.open(path, "rb") as w:
        frames = w.readframes(w.getnframes())
    Path(path).unlink()
    assert frames.startswith(SOFT + LOUD)
    assert s.preroll_bytes == 0 and len(s.preroll) == 0


def test_the_next_utterance_gets_fresh_preroll():
    svc, s = session_with(0.1)
    svc.process_chunk(s, pcm_chunk(1), now=0.0)
    svc.process_chunk(s, LOUD, now=0.1)
    svc.process_chunk(s, QUIET, now=0.2)
    svc.process_chunk(s, QUIET, now=0.5)
    Path(svc.extract_audio_for_transcription(s)).unlink()

    svc.process_chunk(s, pcm_chunk(2), now=1.0)
    svc.process_chunk(s, LOUD, now=1.1)
    assert bytes(s.audio_buffer).startswith(pcm_chunk(2) + LOUD)


# ── vocabulary hint ──────────────────────────────────────────────────────

def test_menu_terms_are_distinct_speakable_and_short_first():
    names = ["2 Pc Hot & Crispy Chicken", "6 Pc Hot & Crispy Chicken", "Mountain Dew", "Pepsi",
             "  Chicken   Zinger Burger ", "pepsi", "10 pcs Strips Bucket", "", None]
    assert menu_terms(names) == ["Pepsi", "Mountain Dew", "Strips Bucket", "Hot & Crispy Chicken", "Chicken Zinger Burger"]


def test_build_hint():
    assert build_hint(["Pepsi", "Mountain Dew"]) == "Pepsi, Mountain Dew."
    assert build_hint([]) == ""


class FakeIds:
    def __init__(self, n):
        self.shape = (n,)
        self.device = None

    def to(self, device):
        self.device = device
        return self


class FakeProcessor:
    """Token count ~ one per word, like a tokenizer would roughly produce."""

    def __init__(self):
        self.calls = 0

    def get_prompt_ids(self, text, return_tensors="np"):
        self.calls += 1
        return FakeIds(len(text.split()) + 1)


def whisper_with(terms, max_tokens):
    asr = LocalWhisperASR(Settings(_env_file=None, whisper_hint_max_tokens=max_tokens))
    asr._processor = FakeProcessor()
    asr.set_vocabulary(terms)
    return asr


def test_hint_drops_the_longest_terms_to_fit_the_token_budget():
    asr = whisper_with(["Pepsi", "Mirinda", "Mountain Dew", "Chicken Zinger Burger"], max_tokens=5)
    ids = asr._hint_prompt_ids()
    assert ids.shape == (5,)  # "Pepsi, Mirinda, Mountain Dew." = 4 words + 1
    assert asr._hint_term_count == 3 and ids.device == "cpu"
    assert asr.info()["vocabulary_terms"] == 4 and asr.info()["vocabulary_terms_in_prompt"] == 3


def test_hint_is_built_once_and_rebuilt_when_the_menu_changes():
    asr = whisper_with(["Pepsi"], max_tokens=50)
    first = asr._hint_prompt_ids()
    assert asr._hint_prompt_ids() is first and asr._processor.calls == 1
    asr.set_vocabulary(["Pepsi", "Mirinda"])
    assert asr._hint_prompt_ids() is not first


def test_no_hint_without_terms_or_when_nothing_fits():
    assert whisper_with([], max_tokens=50)._hint_prompt_ids() is None
    assert whisper_with(["A very long menu item name"], max_tokens=2)._hint_prompt_ids() is None


def test_settings_defaults_for_accuracy():
    s = Settings(_env_file=None)
    assert s.whisper_trim_top_db == 40.0 and s.whisper_vocabulary_hint is True
    assert s.stream_preroll_seconds == 0.5 and s.asr_debug_dir == ""
    assert s.whisper_hint_max_tokens + s.whisper_max_new_tokens < 448  # Whisper's decoder window
    # the fine-tune's own no-speech signal is dead, so the Silero gate does the job
    assert s.whisper_no_speech_threshold == 1.0
    assert s.asr_speech_gate is True and 0 < s.asr_min_speech_seconds < 0.5


# ── speech gate ──────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "speech_seconds, blocked",
    [(None, False), (0.0, True), (0.19, True), (0.2, False), (1.5, False)],
)
def test_speech_gate_blocks_only_measured_non_speech(speech_seconds, blocked):
    asr = LocalWhisperASR(Settings(_env_file=None, asr_min_speech_seconds=0.2))
    assert asr._is_not_speech(speech_seconds) is blocked  # None = detector off/broken: fail open


def test_speech_detector_fails_open_when_unavailable(monkeypatch):
    import builtins

    from quickserve.audio.speech_detector import SpeechDetector

    real_import = builtins.__import__

    def no_silero(name, *args, **kwargs):
        if name == "silero_vad":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_silero)
    detector = SpeechDetector()
    assert detector.speech_seconds([0.0] * 16000) is None
    assert detector._unavailable is True


def test_speech_detector_hears_no_speech_in_silence_and_noise():
    np = pytest.importorskip("numpy")
    pytest.importorskip("silero_vad")
    from quickserve.audio.speech_detector import SpeechDetector

    detector = SpeechDetector()
    rng = np.random.default_rng(0)
    assert detector.speech_seconds(np.zeros(16000, dtype=np.float32)) == 0.0
    noise = (rng.standard_normal(16000) * 0.1).astype(np.float32)
    assert detector.speech_seconds(noise) < 0.2


# ── debug capture ────────────────────────────────────────────────────────

def test_debug_capture_is_off_by_default(tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    assert save_asr_sample(str(audio), "", channel="stream", language="english") is None


def test_debug_capture_saves_audio_and_what_was_heard(tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFFdata")
    result = TranscriptionResult(text="Continue", detected_languages=["english"], confidence=0.95)
    saved = save_asr_sample(str(audio), str(tmp_path / "dbg"), channel="stream", language="english",
                            result=result, extra={"session_id": "s1"})
    assert saved.read_bytes() == b"RIFFdata" and saved.suffix == ".wav"
    meta = json.loads(saved.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["heard"] == "Continue" and meta["expected"] is None
    assert meta["channel"] == "stream" and meta["session_id"] == "s1" and meta["error"] is None


def test_debug_capture_records_failures_and_never_raises(tmp_path):
    audio = tmp_path / "a.webm"
    audio.write_bytes(b"x")
    saved = save_asr_sample(str(audio), str(tmp_path / "d"), channel="rest", language="english", error="cuda oom")
    assert saved.suffix == ".webm"
    assert json.loads(saved.with_suffix(".json").read_text())["error"] == "cuda oom"

    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file in the way")
    assert save_asr_sample(str(audio), str(blocker), channel="rest", language="english") is None
    assert save_asr_sample(str(tmp_path / "missing.wav"), str(tmp_path / "d2"), channel="rest", language="english") is None


# ── wiring ───────────────────────────────────────────────────────────────

def ws_client(tmp_path, **settings_kw):
    services = make_services(settings=Settings(_env_file=None, **settings_kw), asr=FakeASR("Mountain Dew"),
                             tts=FakeTTS(audio_dir=tmp_path / "tts"))
    app = create_app()
    app.state.services = services
    return TestClient(app), services


def test_stream_uses_the_configured_preroll_and_lets_clients_override_it(tmp_path):
    client, services = ws_client(tmp_path, stream_preroll_seconds=0.4)
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json({"type": "start", "config": {}})
        ws.receive_json()
        assert next(iter(services.audio_streams.active_sessions.values())).config.preroll_duration == 0.4
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json({"type": "start", "config": {"preroll_duration": 0}})
        ws.receive_json()
        assert next(iter(services.audio_streams.active_sessions.values())).config.preroll_duration == 0


def test_stream_saves_debug_samples_when_enabled(tmp_path):
    client, _ = ws_client(tmp_path, asr_debug_dir=str(tmp_path / "dbg"))
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json({"type": "start", "config": {"silence_duration": 0, "min_speech_duration": 0}})
        ws.receive_json()
        for _ in range(3):
            ws.send_bytes(LOUD)
        ws.send_bytes(QUIET)
        while ws.receive_json()["type"] != "ai_response":
            pass
    [sidecar] = list((tmp_path / "dbg").glob("*.json"))
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["heard"] == "Mountain Dew" and meta["channel"] == "stream"
    assert sidecar.with_suffix(".wav").stat().st_size > 0


def test_stream_saves_nothing_by_default(tmp_path):
    client, _ = ws_client(tmp_path)
    with client.websocket_connect("/ws/audio-stream") as ws:
        ws.send_json({"type": "start", "config": {"silence_duration": 0, "min_speech_duration": 0}})
        ws.receive_json()
        ws.send_bytes(LOUD)
        ws.send_bytes(QUIET)
        while ws.receive_json()["type"] != "ai_response":
            pass
    assert not (tmp_path / "dbg").exists()


def test_rest_voice_saves_debug_samples_when_enabled(tmp_path):
    client, _ = ws_client(tmp_path, asr_debug_dir=str(tmp_path / "dbg"))
    resp = client.post("/api/process-voice-order", files={"audio": ("a.webm", b"RIFFfake", "audio/webm")})
    assert resp.status_code == 200
    [sidecar] = list((tmp_path / "dbg").glob("*.json"))
    assert json.loads(sidecar.read_text())["channel"] == "rest"
