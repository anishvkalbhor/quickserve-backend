import os
import sys
import time

import pytest

from quickserve.core.config import Settings
from quickserve.services.tts.edge import EdgeTTSService
from quickserve.services.tts.text import (
    edge_voice_candidates,
    normalize_language,
    prepare_tts_text,
)


# ── text helpers ────────────────────────────────────────────────────────

def test_prepare_tts_text_reads_quantities_naturally():
    assert prepare_tts_text("1x Zinger Burger and 2 x Fries, 3× Cola") == "1 Zinger Burger and 2 Fries, 3 Cola"
    assert prepare_tts_text("Added 2x मसाला dosa") == "Added 2 मसाला dosa"
    assert prepare_tts_text("Total   is   Rs 199") == "Total is Rs 199"
    assert prepare_tts_text("line one\n   line two") == "line one\nline two"


def test_prepare_tts_text_leaves_non_quantities_alone():
    assert prepare_tts_text("Box 5x") == "Box 5x"           # no following word
    assert prepare_tts_text("Max 5 items") == "Max 5 items"
    assert prepare_tts_text("") == "" and prepare_tts_text(None) is None


@pytest.mark.parametrize(
    "value,expected",
    [("hi", "hindi"), ("Hindi", "hindi"), ("mr-IN", "marathi"), ("english", "english"),
     (None, "english"), ("klingon", "english")],
)
def test_normalize_language(value, expected):
    assert normalize_language(value) == expected


def test_voice_candidates_order_and_dedup():
    english = edge_voice_candidates("english")
    assert english[0] == "en-US-AriaNeural" and len(english) == len(set(english))
    assert edge_voice_candidates("hindi")[0] == "hi-IN-SwaraNeural"
    assert edge_voice_candidates("marathi")[0] == "mr-IN-AarohiNeural"

    preferred = edge_voice_candidates("english", preferred_voice="en-US-JennyNeural")
    assert preferred[0] == "en-US-JennyNeural"
    assert preferred.count("en-US-JennyNeural") == 1           # not repeated
    assert edge_voice_candidates("english", preferred_voice="x-Custom")[0] == "x-Custom"


# ── generated-file store ────────────────────────────────────────────────

@pytest.fixture
def tts(tmp_path):
    return EdgeTTSService(Settings(_env_file=None), audio_dir=tmp_path)


def test_resolve_returns_only_existing_generated_files(tts):
    (tts.audio_dir / "quickserve_tts_abc123.mp3").write_bytes(b"x" * 10)
    assert tts.resolve_audio_file("quickserve_tts_abc123.mp3") == tts.audio_dir / "quickserve_tts_abc123.mp3"
    assert tts.resolve_audio_file("quickserve_tts_missing.mp3") is None


@pytest.mark.parametrize(
    "name",
    [
        "", "../quickserve_tts_x.mp3", "..\\quickserve_tts_x.mp3", "quickserve_tts_/../x.mp3",
        "/etc/passwd", "C:\\Windows\\win.ini", "..%5C..%5Cwin.ini", "quickserve_tts_x.mp3/..",
        "other.mp3", "quickserve_tts_x.wav", "quickserve_tts_x.mp3\x00.txt", "quickserve_tts_.mp3 ",
    ],
)
def test_resolve_rejects_traversal_and_foreign_names(tts, name):
    (tts.audio_dir / "quickserve_tts_x.mp3").write_bytes(b"x")
    (tts.audio_dir.parent / "secret.txt").write_text("nope")
    assert tts.resolve_audio_file(name) is None


def test_cleanup_removes_only_expired_generated_files(tts):
    old = tts.audio_dir / "quickserve_tts_old.mp3"
    fresh = tts.audio_dir / "quickserve_tts_fresh.mp3"
    other = tts.audio_dir / "keep_me.txt"
    for p in (old, fresh, other):
        p.write_bytes(b"x")
    long_ago = time.time() - 3600
    os.utime(old, (long_ago, long_ago))
    os.utime(other, (long_ago, long_ago))

    assert tts.cleanup_old_audio(max_age_seconds=600) == 1
    assert not old.exists() and fresh.exists() and other.exists()
    assert tts.cleanup_old_audio(max_age_seconds=600) == 0


# ── modes ───────────────────────────────────────────────────────────────

async def test_demo_mode_produces_no_audio(tts):
    assert tts._enter_demo_mode() is True
    assert tts.tts_type == "demo" and tts.initialized
    assert await tts.speak_text("hello") is None
    assert [c async for c in tts.stream_speak_text("hello")] == []


async def test_missing_edge_tts_package_falls_back_to_demo(tts, monkeypatch):
    monkeypatch.setitem(sys.modules, "edge_tts", None)     # makes ``import edge_tts`` fail
    assert await tts.initialize() is True
    assert tts.tts_type == "demo"


class RateLimited(Exception):
    status = 429


class Forbidden(Exception):
    status = 403


def edge_ready(tts):
    tts.initialized, tts.tts_type = True, "edge"
    tts.retry_delays = (0, 0)            # no real sleeping in tests
    return tts


async def test_speak_text_retries_after_429_then_succeeds(tts):
    edge_ready(tts)
    attempts = []

    async def flaky(text, voice, path):
        attempts.append(voice)
        if len(attempts) < 3:
            raise RateLimited()
        path.write_bytes(b"x" * 2000)

    tts._synthesize_to_file = flaky
    result = await tts.speak_text("hello")
    assert result and len(attempts) == 3 and len(set(attempts)) == 1   # same voice retried, not skipped


async def test_speak_text_skips_to_next_voice_on_non_retryable_error(tts):
    edge_ready(tts)
    voices = []

    async def fn(text, voice, path):
        voices.append(voice)
        if voice == "en-US-AriaNeural":
            raise Forbidden()                                          # retrying would not help
        path.write_bytes(b"x" * 2000)

    tts._synthesize_to_file = fn
    assert await tts.speak_text("hello") is not None
    assert voices == ["en-US-AriaNeural", "en-US-JennyNeural"]


async def test_speak_text_gives_up_after_exhausting_retries(tts):
    edge_ready(tts)
    calls = []

    async def always_limited(text, voice, path):
        calls.append(voice)
        raise RateLimited()

    tts._synthesize_to_file = always_limited
    assert await tts.speak_text("hello") is None
    assert len(calls) == 3 * 4                                          # 3 tries x 4 english voices


async def test_stream_retries_429_before_first_chunk(tts):
    edge_ready(tts)
    attempts = []

    async def flaky_stream(text, voice):
        attempts.append(voice)
        if len(attempts) == 1:
            raise RateLimited()
        yield b"A"
        yield b"B"

    tts._edge_stream = flaky_stream
    assert [c async for c in tts.stream_speak_text("hello")] == [b"A", b"B"]
    assert len(attempts) == 2


async def test_stream_never_repeats_audio_after_a_mid_stream_failure(tts):
    edge_ready(tts)

    async def breaks_midway(text, voice):
        yield b"A"
        raise RateLimited()

    tts._edge_stream = breaks_midway
    assert [c async for c in tts.stream_speak_text("hello")] == [b"A"]   # no retry, no duplicates


async def test_stream_falls_back_to_a_single_file_when_all_voices_fail(tts):
    edge_ready(tts)

    async def dead_stream(text, voice):
        raise Forbidden()
        yield  # pragma: no cover  (makes this an async generator)

    async def make_file(text, voice, path):
        path.write_bytes(b"FILEDATA" * 300)

    tts._edge_stream = dead_stream
    tts._synthesize_to_file = make_file
    chunks = [c async for c in tts.stream_speak_text("hello")]
    assert chunks == [b"FILEDATA" * 300]
    assert list(tts.audio_dir.glob("quickserve_tts_*.mp3")) == []         # fallback file is cleaned up


async def test_blank_text_is_ignored(tts):
    tts.initialized, tts.tts_type = True, "edge"
    assert await tts.speak_text("   ") is None
    assert [c async for c in tts.stream_speak_text("")] == []
