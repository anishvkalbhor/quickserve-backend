import pytest
from fastapi.testclient import TestClient

from quickserve.main import create_app
from tests.fakes import FakeDatabase, FakeLLM, make_services


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(llm):
    app = create_app()
    app.state.services = make_services(llm=llm)
    return TestClient(app)  # no ``with``: lifespan (real Mongo) is not started


def test_root_reports_running():
    assert TestClient(create_app()).get("/").json()["status"] == "running"


def test_health_shape_matches_legacy(client):
    body = client.get("/api/health").json()
    assert body["status"] == "healthy"
    assert {"mongodb", "whisper", "tts", "openrouter_ai", "model"} <= set(body["services"])
    assert body["services"]["mongodb"] == "connected"
    assert body["services"]["openrouter_ai"] == "available"
    assert body["services"]["model"] == "fake/model"


def test_health_degraded_when_database_down():
    app = create_app()
    app.state.services = make_services(database=FakeDatabase(up=False))
    body = TestClient(app).get("/api/health").json()
    assert body["status"] == "degraded"
    assert body["services"]["mongodb"] == "disconnected"


def test_menu_shape(client):
    resp = client.get("/api/menu")
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True and body["version"] == 3
    assert set(body["menu"]) == {"burgers", "sides"}
    assert body["menu"]["burgers"][0]["name"] == "Zinger Burger"
    assert body["offers"][0]["name"] == "Student Combo"


def test_chat_form_flow_and_session_lifecycle(client):
    resp = client.post("/api/chat", data={"message": "one zinger burger"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["ai_response"] == "Added one Zinger Burger. Anything else?"
    assert body["order_total"] == 199.0
    assert body["order_items"][0]["name"] == "Zinger Burger"
    assert body["order_finalized"] is False and body["conversation_state"] == "general"
    assert body["model_used"] == "OpenRouter"
    sid = body["session_id"]

    # same session continues
    again = client.post("/api/chat", data={"message": "and fries", "session_id": sid}).json()
    assert again["session_id"] == sid

    session = client.get(f"/api/session/{sid}")
    assert session.status_code == 200
    stored = session.json()["session"]
    assert stored["session_id"] == sid
    assert len(stored["conversation_history"]) == 4

    assert client.delete(f"/api/session/{sid}").json()["success"] is True
    assert client.get(f"/api/session/{sid}").status_code == 404
    assert client.delete(f"/api/session/{sid}").status_code == 404


def test_chat_requires_message(client):
    assert client.post("/api/chat", data={}).status_code == 422


def test_chat_internal_error_is_500(client, llm):
    # a failing LLM is absorbed by the orchestrator; a failing DB layer is not
    client.app.state.services.menu.get_menu_items_flat = None  # break the dependency
    resp = client.post("/api/chat", data={"message": "hi"})
    assert resp.status_code == 500 and "detail" in resp.json()


def test_unknown_session_is_404(client):
    assert client.get("/api/session/nope").status_code == 404


def test_cors_allows_configured_origin_only(client):
    ok = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    bad = client.options(
        "/api/health",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "access-control-allow-origin" not in bad.headers
