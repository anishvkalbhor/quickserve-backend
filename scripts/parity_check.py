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
