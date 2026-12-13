"""Payment routes, using the REAL PaymentService over in-memory sessions."""

import pytest
from fastapi.testclient import TestClient

from quickserve.core.config import Settings
from quickserve.main import create_app
from quickserve.services.payment.service import PaymentService
from tests.fakes import make_services

CART = [{"item_name": "Zinger Burger", "quantity": 2, "unit_price": 199.0, "subtotal": 398.0, "modifiers": []}]


def build(mode="mock", **settings_kw):
    settings = Settings(_env_file=None, payment_gateway_mode=mode, **settings_kw)
    services = make_services(settings=settings)
    services.payment = PaymentService(settings, services.sessions)   # the real one
    app = create_app()
    app.state.services = services
    return TestClient(app), services


async def new_session(services, with_order=True):
    session = await services.sessions.create_session(menu_version=1)
    if with_order:
        await services.sessions.set_order_from_llm(session["session_id"], CART, 398.0)
    return session["session_id"]


@pytest.fixture
def env():
    return build()


# ── GET /payment/session ────────────────────────────────────────────────

async def test_get_payment_session(env):
    client, services = env
    sid = await new_session(services)
    body = client.get(f"/api/payment/session/{sid}").json()
    assert body["success"] and body["session_id"] == sid
    assert body["payment"]["status"] == "none"
    assert body["current_order"]["total"] == 398.0


def test_get_payment_session_unknown_is_404(env):
    assert env[0].get("/api/payment/session/nope").status_code == 404


# ── POST /payment/create ────────────────────────────────────────────────

async def test_create_payment_for_active_order(env):
    client, services = env
    sid = await new_session(services)
    resp = client.post(f"/api/payment/create/{sid}")
    assert resp.status_code == 200
    payment = resp.json()["payment"]
    assert payment["status"] == "pending" and payment["amount"] == 398.0
    assert payment["mode"] == "mock" and payment["currency"] == "INR"
    assert payment["qr_payload"].startswith("quickserve-mock://")      # never a real UPI deep link
    assert payment["qr_code_url"].startswith("https://api.qrserver.com/")
    assert payment["order_snapshot"]["total"] == 398.0


async def test_create_payment_is_idempotent_for_the_same_order(env):
    client, services = env
    sid = await new_session(services)
    first = client.post(f"/api/payment/create/{sid}").json()["payment"]
    again = client.post(f"/api/payment/create/{sid}").json()["payment"]
    assert first["payment_id"] == again["payment_id"]


async def test_changing_the_order_creates_a_new_payment(env):
    client, services = env
    sid = await new_session(services)
    first = client.post(f"/api/payment/create/{sid}").json()["payment"]
    await services.sessions.set_order_from_llm(sid, CART[:1], 398.0)   # order_version bumps
    second = client.post(f"/api/payment/create/{sid}").json()["payment"]
    assert second["payment_id"] != first["payment_id"]


async def test_create_payment_provider_is_recorded(env):
    client, services = env
    sid = await new_session(services)
    payment = client.post(f"/api/payment/create/{sid}?provider=stripe").json()["payment"]
    assert payment["provider"] == "stripe"


def test_create_payment_unknown_session_is_404(env):
    assert env[0].post("/api/payment/create/nope").status_code == 404


async def test_create_payment_without_items_is_400(env):
    client, services = env
    sid = await new_session(services, with_order=False)
    resp = client.post(f"/api/payment/create/{sid}")
    assert resp.status_code == 400 and "no active order" in resp.json()["detail"]


# ── POST /payment/mock-confirm ──────────────────────────────────────────

async def test_mock_confirm_marks_paid_and_archives_the_order(env):
    client, services = env
    sid = await new_session(services)
    client.post(f"/api/payment/create/{sid}")

    resp = client.post(f"/api/payment/mock-confirm/{sid}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] and body["order_id"].startswith("order_")
    assert body["payment"]["status"] == "paid" and body["payment"]["order_id"] == body["order_id"]

    session = await services.sessions.get_session(sid)
    assert session["current_order"]["items"] == []
    assert session["order_history"][0]["total"] == 398.0


async def test_mock_confirm_without_a_pending_payment_is_400(env):
    client, services = env
    sid = await new_session(services)
    resp = client.post(f"/api/payment/mock-confirm/{sid}")
    assert resp.status_code == 400 and "No pending payment" in resp.json()["detail"]


async def test_mock_confirm_cannot_be_replayed(env):
    client, services = env
    sid = await new_session(services)
    client.post(f"/api/payment/create/{sid}")
    assert client.post(f"/api/payment/mock-confirm/{sid}").status_code == 200
    assert client.post(f"/api/payment/mock-confirm/{sid}").status_code == 400
    assert len((await services.sessions.get_session(sid))["order_history"]) == 1   # not archived twice


def test_mock_confirm_unknown_session_is_400(env):
    assert env[0].post("/api/payment/mock-confirm/nope").status_code == 400


async def test_mock_confirm_is_forbidden_in_live_mode():
    """Legacy let anyone mark an order paid without paying once real gateways were on."""
    client, services = build(mode="live")
    sid = await new_session(services)
    # live mode without gateway credentials falls back to a mock payload, so a pending payment exists
    client.post(f"/api/payment/create/{sid}")
    resp = client.post(f"/api/payment/mock-confirm/{sid}")
    assert resp.status_code == 403 and "live" in resp.json()["detail"]
    assert (await services.sessions.get_session(sid))["payment"]["status"] == "pending"   # still unpaid
