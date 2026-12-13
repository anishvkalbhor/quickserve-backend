"""Application factory.

``main.py`` only wires things together: settings, logging, middleware,
routers and the startup/shutdown lifecycle. No business logic lives here.
Run with:  uvicorn quickserve.main:app --port 8001
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware

from quickserve.api.router import api_router
from quickserve.container import Services, build_services, start_services, stop_services
from quickserve.core.config import Settings, get_settings
from quickserve.core.logging import configure_logging
from quickserve.ws.audio_stream import router as audio_stream_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests may pre-install a container on app.state; otherwise build the real one.
    services: Services = getattr(app.state, "services", None) or build_services(
        app.state.settings
    )
    app.state.services = services

    logger.info("QuickServe backend starting")
    await start_services(services)
    try:
        yield
    finally:
        await stop_services(services)
        logger.info("QuickServe backend stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Voice-powered restaurant ordering API",
        lifespan=lifespan,
    )
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=500)

    app.include_router(api_router)
    app.include_router(audio_stream_router, tags=["streaming"])

    @app.get("/", tags=["meta"])
    async def root() -> dict:
        return {
            "message": settings.app_name,
            "status": "running",
            "version": settings.app_version,
            "environment": settings.environment,
            "docs": "/docs",
        }

    return app


app = create_app()
