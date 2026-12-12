from datetime import datetime, timedelta

import pytest

from quickserve.services.session.manager import SessionManager
from tests.fakes import FakeSessionRepository

CART = [
    {"item_name": "Zinger Burger", "quantity": 2, "unit_price": 100.0, "subtotal": 200.0, "modifiers": ["spicy"]},
    {"item_name": "Fries", "quantity": 1, "unit_price": 50.0, "subtotal": 50.0},
]


@pytest.fixture
def repo():
    return FakeSessionRepository()


@pytest.fixture
def manager(repo):
    return SessionManager(repo, session_timeout=1800)


async def test_create_session_shape(manager, repo):
    session = await manager.create_session(menu_version=5)
    sid = session["session_id"]
    assert sid.startswith("session_")
    assert session["menu_version_at_creation"] == 5
    assert session["current_order"]["items"] == []
    assert session["payment"]["status"] == "none"
    assert "_id" not in session            # driver-added id must not leak into the cache
    assert sid in repo.docs


async def test_get_or_create_reuses_existing(manager):
    first = await manager.get_or_create_session(None, 1)
    again = await manager.get_or_create_session(first["session_id"], 1)
    assert again["session_id"] == first["session_id"]
    other = await manager.get_or_create_session("does-not-exist", 1)
    assert other["session_id"] != first["session_id"]


async def test_get_session_empty_id(manager):
    assert await manager.get_session(None) is None
    assert await manager.get_session("") is None


async def test_get_session_loads_from_db_and_slides_expiry(manager, repo):
    session = await manager.create_session(1)
    sid = session["session_id"]
    manager._cache.clear()  # simulate a restart / other instance
    repo.docs[sid]["expires_at"] = datetime.now() + timedelta(seconds=5)

    loaded = await manager.get_session(sid)
    assert loaded["_id"] == f"oid-{sid}"       # str-ified
    assert repo.docs[sid]["expires_at"] > datetime.now() + timedelta(seconds=1000)


async def test_expired_session_is_ended(manager, repo):
    session = await manager.create_session(1)
    sid = session["session_id"]
    manager._cache.clear()
    repo.docs[sid]["expires_at"] = datetime.now() - timedelta(seconds=1)

    assert await manager.get_session(sid) is None
    assert repo.docs[sid]["is_active"] is False


async def test_add_messages_batch_updates_db_and_cache(manager, repo):
    sid = (await manager.create_session(1))["session_id"]
    ok = await manager.add_messages_batch(
        sid, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    )
    assert ok
    assert [m["role"] for m in repo.docs[sid]["conversation_history"]] == ["user", "assistant"]
    assert len(manager._cache[sid]["conversation_history"]) == 2


async def test_conversation_context_is_trimmed(manager):
    sid = (await manager.create_session(1))["session_id"]
    await manager.add_messages_batch(
        sid, [{"role": "user", "content": str(i)} for i in range(10)]
    )
    context = await manager.get_conversation_context(sid, max_messages=3)
    assert [m["content"] for m in context] == ["7", "8", "9"]
    assert await manager.get_conversation_context("missing") == []


async def test_set_order_from_llm_builds_items_and_bumps_version(manager, repo):
    sid = (await manager.create_session(1))["session_id"]
    assert await manager.set_order_from_llm(sid, CART, 250.0)

    order = repo.docs[sid]["current_order"]
    assert order["total"] == 250.0
    assert order["order_version"] == 1
    assert order["items"][0]["name"] == "Zinger Burger"
    assert order["items"][0]["quantity"] == 2
    assert order["items"][0]["modifiers"] == ["spicy"]
    assert manager._cache[sid]["current_order"]["order_version"] == 1

    await manager.set_order_from_llm(sid, CART[:1], 200.0)
    assert repo.docs[sid]["current_order"]["order_version"] == 2


async def test_complete_order_archives_and_resets(manager, repo):
    sid = (await manager.create_session(1))["session_id"]
    assert not await manager.complete_order(sid)      # empty order: nothing to archive

    await manager.set_order_from_llm(sid, CART, 250.0)
    assert await manager.complete_order(sid)

    doc = repo.docs[sid]
    assert doc["order_history"][0]["order_id"].startswith("order_")
    assert doc["order_history"][0]["total"] == 250.0
    assert doc["current_order"]["items"] == [] and doc["current_order"]["order_version"] == 0
    assert doc["user_preferences"]["order_count"] == 1
    assert manager._cache[sid]["current_order"]["items"] == []


async def test_payment_status_merges_extra_fields(manager, repo):
    sid = (await manager.create_session(1))["session_id"]
    await manager.set_payment_details(sid, {"status": "pending", "amount": 250.0})
    assert await manager.update_payment_status(sid, "paid", {"order_id": "order_1"})
    payment = repo.docs[sid]["payment"]
    assert payment["status"] == "paid"
    assert payment["amount"] == 250.0 and payment["order_id"] == "order_1"
    assert not await manager.update_payment_status("missing", "paid")


async def test_end_session(manager, repo):
    sid = (await manager.create_session(1))["session_id"]
    assert await manager.end_session(sid)
    assert sid not in manager._cache and repo.docs[sid]["is_active"] is False
    assert not await manager.end_session("missing")


async def test_cleanup_expired(manager, repo):
    fresh = (await manager.create_session(1))["session_id"]
    stale = (await manager.create_session(1))["session_id"]
    for store in (repo.docs[stale], manager._cache[stale]):
        store["expires_at"] = datetime.now() - timedelta(seconds=1)

    await manager.cleanup_expired_sessions()
    assert repo.docs[stale]["is_active"] is False
    assert stale not in manager._cache
    assert fresh in manager._cache and repo.docs[fresh]["is_active"] is True
