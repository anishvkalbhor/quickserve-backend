"""Aggregates all versioned HTTP routers under the ``/api`` prefix.

The legacy backend exposed everything under ``/api/...`` without a version
segment; the frontend depends on those paths, so we keep ``/api`` for now.
Each migrated route module is registered here.
"""

from fastapi import APIRouter

from quickserve.api.v1 import health

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
