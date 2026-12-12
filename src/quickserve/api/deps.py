"""FastAPI dependencies shared by HTTP and WebSocket routes."""

from starlette.requests import HTTPConnection

from quickserve.container import Services


def get_services(conn: HTTPConnection) -> Services:
    """Return the service container (works for both Request and WebSocket)."""
    return conn.app.state.services
