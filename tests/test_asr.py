import pytest

from quickserve.core.config import Settings
from quickserve.services.asr.base import ASRUnavailableError, TranscriptionResult
from quickserve.services.asr.factory import build_asr
from quickserve.services.asr.language import (
    detect_code_switching,
    language_label,
    normalize_whisper_language,
)
from quickserve.services.asr.local_whisper import LocalWhisperASR, has_model_weights


# ── language helpers ────────────────────────────────────────────────────

def test_detect_code_switching():
    assert detect_code_switching("two zinger burgers") == ["english"]
    assert detect_code_switching("मुझे दो बर्गर चाहिए") == ["hindi"]
    assert detect_code_switching("mujhe do बर्गर chahiye") == ["english", "hindi"]  # fixed order
    assert detect_code_switching("") == ["english"]
    assert detect_code_switching("1234 !!") == ["english"]


def test_language_label():
    assert language_label(["english"]) == "english"
    assert language_label(["english", "hindi"]) == "mixed"
    assert language_label([]) == "en"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("hi", "hindi"), ("Hindi", "hindi"), ("hi-IN", "hindi"), ("hi_in", "hindi"),
        ("mr", "marathi"), ("MARATHI", "marathi"), ("mr-IN", "marathi"),
        ("english", "english"), ("fr", "english"), ("", "english"), (None, "english"),
    ],
)
def test_normalize_whisper_language(value, expected):
    assert normalize_whisper_language(value) == expected


def test_transcription_result_to_dict():
    d = TranscriptionResult(text="hi", confidence=0.9).to_dict()
    assert d == {"text": "hi", "language": "en", "detected_languages": ["english"], "confidence": 0.9,
                 "no_speech_prob": None, "speech_seconds": None}


# ── model detection (the legacy loader got this wrong) ──────────────────

def test_has_model_weights_for_every_layout(tmp_path):
    assert not has_model_weights(tmp_path / "missing")
    empty = tmp_path / "empty"; empty.mkdir()
    assert not has_model_weights(empty)

    single = tmp_path / "single"; single.mkdir()
    (single / "model.safetensors").write_bytes(b"x")
    assert has_model_weights(single)

    legacy_bin = tmp_path / "bin"; legacy_bin.mkdir()
    (legacy_bin / "pytorch_model.bin").write_bytes(b"x")
    assert has_model_weights(legacy_bin)

    # the real merged model: 4 shards + index (legacy checked for 'of-00002' only)
    sharded = tmp_path / "sharded"; sharded.mkdir()
    for i in range(1, 5):
        (sharded / f"model-0000{i}-of-00004.safetensors").write_bytes(b"x")
    (sharded / "model.safetensors.index.json").write_text("{}")
    assert has_model_weights(sharded)

    only_config = tmp_path / "cfg"; only_config.mkdir()
    (only_config / "config.json").write_text("{}")
    assert not has_model_weights(only_config)


# ── backend behaviour without a model ───────────────────────────────────

async def test_local_whisper_without_model_is_unavailable(tmp_path):
    asr = LocalWhisperASR(Settings(_env_file=None, whisper_model_dir=str(tmp_path / "nope")))
    assert await asr.initialize() is False
    assert asr.is_available is False
    assert asr.gpu_status == "not_detected"
    assert asr.info()["available"] is False and asr.info()["backend"] == "local_whisper"
    with pytest.raises(ASRUnavailableError):
        await asr.transcribe("whatever.wav")
    await asr.close()


# ── factory ─────────────────────────────────────────────────────────────

def test_factory_selects_backend():
    assert build_asr(Settings(_env_file=None, asr_backend="none")) is None
    assert build_asr(Settings(_env_file=None, asr_backend="")) is None
    assert isinstance(build_asr(Settings(_env_file=None, asr_backend="local_whisper")), LocalWhisperASR)
    assert isinstance(build_asr(Settings(_env_file=None, asr_backend=" Local_Whisper ")), LocalWhisperASR)
    with pytest.raises(ValueError, match="Unknown ASR_BACKEND"):
        build_asr(Settings(_env_file=None, asr_backend="groq"))
