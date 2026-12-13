import pytest
from fastapi.testclient import TestClient

from quickserve.core.config import Settings
from quickserve.main import create_app
from tests.fakes import FakeASR, FakeLLM, FakeTTS, make_services


def make_client(**overrides) -> TestClient:
    app = create_app()
    app.state.services = make_services(**overrides)
    return TestClient(app)


@pytest.fixture
def asr():
    return FakeASR("one zinger burger please")


@pytest.fixture
def tts(tmp_path):
    return FakeTTS(audio_dir=tmp_path)


@pytest.fixture
def client(asr, tts):
    return make_client(asr=asr, tts=tts)


def upload(client, name="speech.webm", content=b"RIFFfakeaudio", **form):
    return client.post("/api/process-voice-order", files={"audio": (name, content, "audio/webm")}, data=form)


# ── /api/process-voice-order ────────────────────────────────────────────

def test_voice_order_happy_path(client, asr):
    resp = upload(client)
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["transcription"] == "one zinger burger please"
    assert body["confidence"] == 0.95
    assert body["ai_response"] == "Added one Zinger Burger. Anything else?"
    assert body["order_total"] == 199.0 and body["order_items"][0]["name"] == "Zinger Burger"
    assert body["order_finalized"] is False and body["conversation_state"] == "general"
    assert body["session_id"] and isinstance(body["timestamp"], int)
    assert body["ai_audio_url"].startswith("/api/get-audio/")
    assert asr.calls[0]["path"].endswith(".webm")


def test_voice_order_continues_a_session(client):
    sid = upload(client).json()["session_id"]
    assert upload(client, session_id=sid).json()["session_id"] == sid


def test_voice_audio_url_is_fetchable(client):
    url = upload(client).json()["ai_audio_url"]
    audio = client.get(url)
    assert audio.status_code == 200 and audio.headers["content-type"] == "audio/mpeg"
    assert len(audio.content) > 1000


def test_voice_order_without_audio_reply_when_tts_fails(asr, tmp_path):
    client = make_client(asr=asr, tts=FakeTTS(audio_dir=tmp_path, fail=True))
    body = upload(client).json()
    assert body["success"] is True and body["ai_audio_url"] is None


def test_voice_order_is_503_when_asr_disabled():
    resp = upload(make_client(asr=None))
    assert resp.status_code == 503 and "not available" in resp.json()["detail"]


def test_voice_order_is_503_when_asr_not_ready(asr):
    asr.available = False
    assert upload(make_client(asr=asr)).status_code == 503


def test_voice_order_rejects_oversized_upload(asr):
    client = make_client(asr=asr, settings=Settings(_env_file=None, max_upload_bytes=100))
    assert upload(client, content=b"x" * 101).status_code == 413
    assert upload(client, content=b"x" * 100).status_code == 200


def test_voice_order_transcription_failure_is_500(asr):
    asr.error = RuntimeError("cuda exploded")
    resp = upload(make_client(asr=asr))
    assert resp.status_code == 500 and "Voice processing failed" in resp.json()["detail"]


@pytest.mark.parametrize("name", ["../../evil", "noext", "a.verylongextension", "x.we bm"])
def test_voice_order_sanitises_upload_filename(client, asr, name):
    assert upload(client, name=name).status_code == 200
    path = asr.calls[-1]["path"]
    assert path.endswith(".webm") and ".." not in path.rsplit("qs_voice_", 1)[-1]


def test_voice_order_requires_audio_field(client):
    assert client.post("/api/process-voice-order", data={"session_id": "x"}).status_code == 422


# ── /api/text-to-speech ─────────────────────────────────────────────────

def test_tts_returns_mp3(client, tts):
    resp = client.post("/api/text-to-speech", json={"text": "Hello there"})
    assert resp.status_code == 200 and resp.headers["content-type"] == "audio/mpeg"
    assert tts.spoken[-1][0] == "Hello there"


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {}])
def test_tts_requires_text(client, payload):
    resp = client.post("/api/text-to-speech", json=payload)
    assert resp.status_code == 400 and resp.json()["detail"] == "Text is required"


def test_tts_failure_returns_success_false(asr, tmp_path):
    client = make_client(asr=asr, tts=FakeTTS(audio_dir=tmp_path, fail=True))
    resp = client.post("/api/text-to-speech", json={"text": "Hi"})
    assert resp.status_code == 200
    assert resp.json() == {"success": False, "message": "TTS not available, but text processed", "text": "Hi"}


# ── /api/get-audio ──────────────────────────────────────────────────────

def test_get_audio_serves_generated_file(client, tts):
    (tts.audio_dir / "quickserve_tts_abc.mp3").write_bytes(b"ID3" + b"x" * 50)
    resp = client.get("/api/get-audio/quickserve_tts_abc.mp3")
    assert resp.status_code == 200 and resp.content.startswith(b"ID3")


@pytest.mark.parametrize(
    "name",
    ["quickserve_tts_missing.mp3", "..%5C..%5Cwindows%5Cwin.ini", "..%2F..%2Fetc%2Fpasswd",
     "%2E%2E%2Fsecret", "other.mp3", "quickserve_tts_x.wav"],
)
def test_get_audio_rejects_unknown_and_traversal(client, tts, name):
    (tts.audio_dir.parent / "secret").write_text("top secret")
    resp = client.get(f"/api/get-audio/{name}")
    assert resp.status_code == 404
    assert b"top secret" not in resp.content


# ── /api/whisper-status and /api/health ─────────────────────────────────

def test_whisper_status(client):
    body = client.get("/api/whisper-status").json()
    assert body == {"success": True, "whisper": {"available": True, "backend": "fake_asr"}}


def test_whisper_status_when_disabled():
    body = make_client(asr=None).get("/api/whisper-status").json()
    assert body["whisper"] == {"available": False, "backend": "none"}


def test_health_reports_audio_services(client, asr, tts):
    services = client.get("/api/health").json()["services"]
    assert services["whisper"] == "available" and services["tts"] == "available"
    assert services["gpu"] == "not_detected"

    asr.available = False
    tts.tts_type = "demo"
    services = client.get("/api/health").json()["services"]
    assert services["whisper"] == "unavailable" and services["tts"] == "demo"
