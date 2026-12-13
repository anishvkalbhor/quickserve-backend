"""Migration parity check: legacy modules vs the v2 ports, on the same MongoDB.

    python scripts/parity_check.py --legacy d:\\Projects\\QuickServe\\backend

Imports the legacy code read-only (no bytecode is written into that folder),
loads the menu through BOTH implementations against the same database and
compares the results. Temporary session documents it creates are deleted.
Needs MONGODB_URL (read from the legacy .env automatically via its config).

This is a migration-time tool; delete it once the legacy project is retired.
"""

import argparse
import asyncio
import json
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}".rstrip())


def norm(obj):
    """Order- and type-stable form for comparison (datetimes/ObjectIds -> str)."""
    return json.loads(json.dumps(obj, default=str, sort_keys=True))


def shape(obj):
    """Structure of a document: keys and value types, ignoring the values."""
    if isinstance(obj, dict):
        return {k: shape(v) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [shape(obj[0])] if obj else []
    return type(obj).__name__


def audio_parity() -> None:
    """VAD, segmentation, WAV extraction, TTS text and language helpers vs legacy."""
    import random
    import wave
    from unittest.mock import patch

    import numpy as np

    from services import audio_stream_service as legacy_stream_mod
    from services.tts_service import SimpleTTSService

    from quickserve.audio.stream import AudioStreamService, StreamConfig
    from quickserve.audio.vad import compute_rms
    from quickserve.services.asr.language import detect_code_switching, normalize_whisper_language
    from quickserve.services.tts.text import edge_voice_candidates, normalize_language, prepare_tts_text

    rng = random.Random(1234)
    legacy_svc = legacy_stream_mod.AudioStreamService()

    # ── compute_rms on assorted byte strings ──
    corpus = [b"", b"\x01", b"\x00\x00" * 100, np.full(1600, 12000, "<i2").tobytes(),
              np.full(1600, -32768, "<i2").tobytes(), b"\x01\x02\x03"]
    corpus += [bytes(rng.randrange(256) for _ in range(rng.choice([2, 3, 160, 1601]))) for _ in range(40)]
    check("compute_rms matches legacy on 46 byte strings",
          all(abs(legacy_svc.compute_rms(b) - compute_rms(b)) < 1e-9 for b in corpus))

    # ── process_chunk: identical decisions over randomised chunk/time sequences ──
    loud = np.full(1600, 12000, "<i2").tobytes()
    quiet = np.zeros(1600, "<i2").tobytes()
    identical = True
    for trial in range(25):
        cfg_args = dict(silence_duration=rng.choice([0.0, 0.4, 0.8, 1.5]),
                        min_speech_duration=rng.choice([0.0, 0.3, 0.5]),
                        max_buffer_duration=rng.choice([1.0, 300.0]))
        legacy_session = legacy_svc.create_session(f"l{trial}", legacy_stream_mod.StreamConfig(**cfg_args))
        new_svc = AudioStreamService()
        new_session = new_svc.create_session(f"n{trial}", StreamConfig(**cfg_args))
        clock = {"t": 1000.0}
        for _ in range(60):
            chunk = loud if rng.random() < 0.45 else quiet
            clock["t"] += rng.choice([0.05, 0.1, 0.2, 0.5])
            with patch.object(legacy_stream_mod.time, "time", side_effect=lambda: clock["t"]):
                old = legacy_svc.process_chunk(legacy_session, chunk)
            new = new_svc.process_chunk(new_session, chunk, now=clock["t"])
            if old != new or bytes(legacy_session.audio_buffer) != bytes(new_session.audio_buffer):
                identical = False
            if new["action"] == "transcribe":          # the caller drains the buffer here
                with patch.object(legacy_stream_mod.time, "time", side_effect=lambda: clock["t"]):
                    p_old = legacy_svc.extract_audio_for_transcription(legacy_session)
                p_new = new_svc.extract_audio_for_transcription(new_session)
                for p in (p_old, p_new):
                    pass
                if p_old and p_new:
                    with wave.open(p_old, "rb") as a, wave.open(p_new, "rb") as b:
                        if (a.getparams()[:4], a.readframes(a.getnframes())) != (b.getparams()[:4], b.readframes(b.getnframes())):
                            identical = False
                for p in (p_old, p_new):
                    if p and os.path.exists(p):
                        os.remove(p)
    check("process_chunk + WAV extraction identical over 25 random sessions x 60 chunks", identical)

    # ── TTS text helpers ──
    legacy_tts = SimpleTTSService()
    texts = ["1x Zinger Burger and 2 x Fries, 3× Cola", "Added 2x मसाला dosa", "Total   is   Rs 199",
             "line\n   two", "Box 5x", "", "Max 5 items", "10X Wings please"]
    check("prepare_tts_text identical", all(legacy_tts._prepare_tts_text(t) == prepare_tts_text(t) for t in texts))
    langs = [None, "english", "hi", "Hindi", "hi-IN", "mr", "marathi", "mr_in", "fr", ""]
    check("normalize_language identical", all(legacy_tts._normalize_language(l) == normalize_language(l) for l in langs))
    check("edge voice candidates identical (incl. preferred voice)",
          all(legacy_tts._edge_voice_candidates(l, v) == edge_voice_candidates(l, v)
              for l in langs for v in (None, "en-US-JennyNeural", "custom-Voice", "hi-IN-SwaraNeural")))

    # ── language helpers & model detection (need the legacy whisper module = torch) ──
    try:
        import whisper_service as legacy_whisper
    except ImportError as exc:
        print(f"[SKIP] whisper language helpers ({exc.name} not installed in this env; run under the legacy env)")
        return

    samples = ["two zinger burgers", "मुझे दो बर्गर चाहिए", "mujhe do बर्गर chahiye", "", "1234 !!", "ok"]
    check("detect_code_switching same language set as legacy",
          all(set(legacy_whisper.detect_code_switching(s)) == set(detect_code_switching(s)) for s in samples))
    check("normalize_whisper_language identical",
          all(legacy_whisper.normalize_whisper_language(l or "") == normalize_whisper_language(l or "") for l in langs))

    from quickserve.services.asr.local_whisper import has_model_weights
    model_dir = legacy_whisper.MERGED_MODEL_DIR
    legacy_sees_model = any((model_dir / n).exists() for n in
                            ("model.safetensors", "pytorch_model.bin", "model-00001-of-00002.safetensors"))
    if model_dir.exists():
        check("model detection: legacy misses the 4-shard model (it would re-merge every start); v2 finds it",
              (not legacy_sees_model) and has_model_weights(model_dir))


async def main(legacy_path: str) -> int:
    sys.path.insert(0, legacy_path)

    # ── legacy imports (importing app.config also loads the legacy .env) ──
    from app.config import settings as legacy_settings  # noqa: E402
    from db.mongodb import mongodb as legacy_db  # noqa: E402
    from services.menu_service import menu_service as legacy_menu  # noqa: E402
    from services.mongodb_session_manager import (  # noqa: E402
        mongodb_session_manager as legacy_sessions,
    )
    from services.openRouterConversationService import (  # noqa: E402
        OpenRouterConversationService,
    )

    # ── new implementation ──
    from quickserve.core.config import Settings
    from quickserve.core.database import Database
    from quickserve.repositories.menu_repository import MenuRepository
    from quickserve.repositories.session_repository import SessionRepository
    from quickserve.services.llm.parsing import try_extract_response
    from quickserve.services.llm.prompts import PromptBuilder
    from quickserve.services.menu.service import MenuService
    from quickserve.services.session.manager import SessionManager

    settings = Settings(_env_file=None)  # MONGODB_URL comes from the process env
    created_session_ids = []

    await legacy_db.connect_db()
    new_db = Database(settings.mongodb_url, settings.mongodb_db_name)
    await new_db.connect()
    try:
        # ── menu ──
        await legacy_menu.load_menu_to_cache(force_reload=True)
        new_menu = MenuService(MenuRepository(new_db))
        await new_menu.load_menu_to_cache(force_reload=True)

        legacy_flat = await legacy_menu.get_menu_items_flat()
        new_flat = await new_menu.get_menu_items_flat()
        print(f"items: legacy={len(legacy_flat)} new={len(new_flat)}")

        check("menu grouped by category identical",
              norm(await legacy_menu.get_full_menu()) == norm(await new_menu.get_full_menu()))
        check("flat item list identical (incl. canonical_id)", norm(legacy_flat) == norm(new_flat))
        check("active promotions identical",
              norm(await legacy_menu.get_active_promotions()) == norm(await new_menu.get_active_promotions()))
        check("every item has canonical_id", all(i.get("canonical_id") for i in new_flat))

        # ── LLM system prompt: byte-for-byte ──
        legacy_llm = OpenRouterConversationService()
        restaurant = getattr(legacy_settings, "RESTAURANT_NAME", "QuickServe")
        legacy_prompt = legacy_llm._build_system_prompt(legacy_flat)
        new_prompt = PromptBuilder(restaurant).build(new_flat)
        check("LLM system prompt byte-identical", legacy_prompt == new_prompt,
              f"({len(new_prompt)} chars)")

        # ── streaming extraction helper ──
        corpus = [
            '{"response": "Hello there',
            '{"response": "Hello there", "cart": [',
            '{"response":"Hi"}',
            r'{"response": "Say \"cheese\"", "cart"',
            r'{"response": "a\nb", "x"',
            '{"response": "abc" def',
            '{"cart": []}',
            "",
        ]
        check("try_extract_response identical on corpus",
              all(legacy_llm._try_extract_response(s) == try_extract_response(s) for s in corpus))

        # ── session document shape ──
        new_sessions = SessionManager(SessionRepository(new_db), session_timeout=1800)
        legacy_doc = await legacy_sessions.create_session(7)
        new_doc = await new_sessions.create_session(7)
        created_session_ids += [legacy_doc["session_id"], new_doc["session_id"]]
        check("new session document has identical structure", shape(legacy_doc) == shape(new_doc))

        audio_parity()
    finally:
        if created_session_ids:
            await new_db.db.sessions.delete_many({"session_id": {"$in": created_session_ids}})
        await new_db.close()
        await legacy_db.close_db()

    failed = RESULTS.count(False)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} parity checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", required=True, help="path to the legacy backend folder")
    sys.exit(asyncio.run(main(parser.parse_args().legacy)))
