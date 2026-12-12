"""Service container: builds every service once and manages their lifecycle.

Services receive their dependencies through constructors (no module-level
singletons), which keeps them independently testable. The container lives on
``app.state.services`` and is handed to routes via ``api.deps.get_services``.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

from quickserve.core.config import Settings
from quickserve.core.database import Database
from quickserve.repositories.menu_repository import MenuRepository
from quickserve.repositories.session_repository import SessionRepository
from quickserve.services.conversation.service import ConversationService
from quickserve.services.llm.client import OpenRouterClient
from quickserve.services.llm.order_llm import OrderLLMService
from quickserve.services.menu.service import MenuService
from quickserve.services.payment.service import PaymentService
from quickserve.services.session.manager import SessionManager

logger = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    database: Database
    menu: MenuService
    sessions: SessionManager
    llm: OrderLLMService
    payment: PaymentService
    conversation: ConversationService
    cleanup_task: Optional[asyncio.Task] = None


def build_services(settings: Settings) -> Services:
    database = Database(settings.mongodb_url, settings.mongodb_db_name)

    menu = MenuService(MenuRepository(database))
    sessions = SessionManager(
        SessionRepository(database), session_timeout=settings.session_timeout_seconds
    )
    llm = OrderLLMService(OpenRouterClient(settings), settings)
    payment = PaymentService(settings, sessions)
    conversation = ConversationService(
        menu=menu,
        sessions=sessions,
        llm=llm,
        payment=payment,
        history_messages=settings.conversation_history_messages,
    )
    return Services(
        settings=settings,
        database=database,
        menu=menu,
        sessions=sessions,
        llm=llm,
        payment=payment,
        conversation=conversation,
    )


async def _periodic_cleanup(services: Services) -> None:
    interval = services.settings.session_cleanup_interval_seconds
    while True:
        await asyncio.sleep(interval)
        try:
            await services.sessions.cleanup_expired_sessions()
        except Exception as exc:  # keep the loop alive
            logger.error("Session cleanup error: %s", exc)


async def start_services(services: Services) -> None:
    """Initialise services in dependency order (same order as the legacy app)."""

    # 1. MongoDB: fatal, everything depends on it
    await services.database.connect()
    await services.database.create_indexes()
    await services.database.ensure_menu_cache_document()

    # 2. Menu cache: fatal, ordering is impossible without a menu
    await services.menu.load_menu_to_cache()

    # 3. LLM: non-fatal, retried lazily on the first request
    try:
        await services.llm.initialize()
        if services.settings.llm_warmup_enabled:
            try:
                menu_items = await services.menu.get_menu_items_flat()
                warm = await services.llm.generate_order_turn(
                    user_message="Hello", conversation_history=[], menu_items=menu_items
                )
                logger.info("LLM warm-up complete: %s", (warm.get("response") or "")[:80])
            except Exception as exc:
                logger.warning("LLM warm-up failed (non-fatal): %s", exc)
    except Exception as exc:
        logger.warning("OpenRouter init failed (will retry on first request): %s", exc)

    # 4. Background session cleanup
    services.cleanup_task = asyncio.create_task(_periodic_cleanup(services))
    logger.info("QuickServe services ready")


async def stop_services(services: Services) -> None:
    if services.cleanup_task:
        services.cleanup_task.cancel()
        try:
            await services.cleanup_task
        except asyncio.CancelledError:
            pass

    await services.conversation.drain_background()

    try:
        await services.llm.close()
    except Exception:
        pass
    await services.database.close()
    logger.info("QuickServe services stopped")
