from fastapi.testclient import TestClient

from quickserve.main import create_app


def test_root_reports_running():
    client = TestClient(create_app())
    body = client.get("/").json()
    assert body["status"] == "running"


def test_health_shape_matches_legacy():
    client = TestClient(create_app())
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert {"mongodb", "whisper", "tts", "openrouter_ai"} <= set(body["services"])
    assert "version" in body


def test_cors_allows_configured_origin_only():
    client = TestClient(create_app())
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
