"""Hosted Whisper API backend (ASR_BACKEND=hosted), against a mocked HTTP API."""

import json

import httpx
import pytest

from quickserve.core.config import Settings
from quickserve.services.asr.base import ASRUnavailableError
from quickserve.services.asr.factory import build_asr
from quickserve.services.asr.hosted import HostedWhisperASR, speech_text, trim_hint


def settings(**kw):
    base = {"asr_backend": "hosted", "asr_api_key": "test-key"}
    return Settings(_env_file=None, **{**base, **kw})


class FakeAPI:
    """Records requests; answers /models and /audio/transcriptions."""

    def __init__(self, payload=None, status=200, models_status=200, fail_first=None):
        self.payload = payload or {"text": " One Mountain Dew please.", "language": "english",
                                   "segments": [{"text": " One Mountain Dew please.", "no_speech_prob": 0.01}]}
        self.status = status
        self.models_status = models_status
        self.fail_first = fail_first
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(self.models_status, json={"data": [{"id": "whisper-large-v3"}]})
        if self.fail_first:
            status, self.fail_first = self.fail_first, None
            return httpx.Response(status, text="busy")
        return httpx.Response(self.status, json=self.payload)

    def client(self):
        return httpx.AsyncClient(transport=httpx.MockTransport(self))

    def form(self, index=-1) -> bytes:
        return self.requests[index].read()


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "utt.wav"
    path.write_bytes(b"RIFF....WAVEfmt fake")
    return str(path)


def test_factory_builds_hosted_backend():
    assert isinstance(build_asr(settings()), HostedWhisperASR)
    assert isinstance(build_asr(settings(asr_backend="groq")), HostedWhisperASR)


async def test_without_key_voice_is_unavailable(wav):
    asr = HostedWhisperASR(settings(asr_api_key=None), client=FakeAPI().client())
    assert await asr.initialize() is False
    with pytest.raises(ASRUnavailableError):
        await asr.transcribe(wav)


async def test_rejected_key_is_unavailable():
    api = FakeAPI(models_status=401)
    asr = HostedWhisperASR(settings(), client=api.client())
    assert await asr.initialize() is False


async def test_transcribe_sends_model_language_hint_and_auth(wav):
    api = FakeAPI()
    asr = HostedWhisperASR(settings(), client=api.client())
    assert await asr.initialize() is True
    asr.set_vocabulary(["Pepsi", "Mirinda", "Mountain Dew"])

    result = await asr.transcribe(wav, language="english")
    assert result.text == "One Mountain Dew please." and result.no_speech_prob == 0.01
    request = api.requests[-1]
    assert request.url == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert request.headers["authorization"] == "Bearer test-key"
    body = api.form()
    for part in (b'name="model"', b"whisper-large-v3", b"verbose_json", b'name="language"', b"\r\nen\r\n",
                 b"Pepsi, Mirinda, Mountain Dew.", b'filename="utt.wav"'):
        assert part in body


async def test_hint_only_in_english_and_iso_language_codes(wav):
    api = FakeAPI()
    asr = HostedWhisperASR(settings(), client=api.client())
    await asr.initialize()
    asr.set_vocabulary(["Pepsi"])
    await asr.transcribe(wav, language="hindi")
    body = api.form()
    assert b"\r\nhi\r\n" in body and b'name="prompt"' not in body


async def test_noise_segments_are_dropped(wav):
    noise = {"text": " Thank you.", "segments": [{"text": " Thank you.", "no_speech_prob": 0.93}]}
    asr = HostedWhisperASR(settings(), client=FakeAPI(payload=noise).client())
    await asr.initialize()
    result = await asr.transcribe(wav)
    assert result.text == "" and result.no_speech_prob == 0.93

    off = HostedWhisperASR(settings(asr_api_no_speech_threshold=1.0), client=FakeAPI(payload=noise).client())
    await off.initialize()
    assert (await off.transcribe(wav)).text == "Thank you."


async def test_one_retry_on_rate_limit_then_error(wav):
    api = FakeAPI(fail_first=429)
    asr = HostedWhisperASR(settings(), client=api.client())
    await asr.initialize()
    assert (await asr.transcribe(wav)).text == "One Mountain Dew please."

    broken = HostedWhisperASR(settings(), client=FakeAPI(status=400).client())
    await broken.initialize()
    with pytest.raises(RuntimeError, match="HTTP 400"):
        await broken.transcribe(wav)


def test_helpers():
    terms = [f"Item {i}" for i in range(200)]
    hint = trim_hint(terms, max_chars=60)
    assert len(hint) <= 60 and hint.startswith("Item 0, Item 1")
    assert speech_text({"text": "x"}, 0.6) is None
    payload = {"segments": [{"text": " hi", "no_speech_prob": 0.1}, {"text": " noise", "no_speech_prob": 0.9}]}
    assert speech_text(payload, 0.6) == "hi"


def test_info_never_contains_the_key():
    asr = HostedWhisperASR(settings())
    assert "test-key" not in json.dumps(asr.info())
