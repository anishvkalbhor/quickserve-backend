"""Service container: builds every service once and manages their lifecycle.

Services receive their dependencies through constructors (no module-level
singletons), which keeps them independently testable. The container lives on
``app.state.services`` and is handed to routes via ``api.deps.get_services``.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

from quickserve.audio.stream import AudioStreamService
from quickserve.core.config import Settings
from quickserve.core.database import Database
from quickserve.repositories.menu_repository import MenuRepository
from quickserve.repositories.session_repository import SessionRepository
from quickserve.services.asr.base import ASRService
from quickserve.services.asr.factory import build_asr
from quickserve.services.asr.vocabulary import menu_terms
from quickserve.services.conversation.engines import build_engine
from quickserve.services.conversation.service import ConversationService
from quickserve.services.llm.client import OpenRouterClient
from quickserve.services.llm.order_llm import OrderLLMService
from quickserve.services.menu.service import MenuService
from quickserve.services.nlu.engine import RulesEngine
from quickserve.services.payment.service import PaymentService
from quickserve.services.session.manager import SessionManager
from quickserve.services.tts.edge import EdgeTTSService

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
    tts: EdgeTTSService
    audio_streams: AudioStreamService
    asr: Optional[ASRService] = None  # None when ASR_BACKEND=none
    rules: Optional[RulesEngine] = None  # None when NLU_MODE=llm
    cleanup_task: Optional[asyncio.Task] = None

    @property
    def asr_available(self) -> bool:
        return self.asr is not None and self.asr.is_available

    @property
    def llm_in_use(self) -> bool:
        """Whether any turn can reach the LLM (not in rules mode, key configured)."""
        return self.settings.nlu_mode != "rules" and _llm_configured(self.settings)


def build_services(settings: Settings) -> Services:
    database = Database(settings.mongodb_url, settings.mongodb_db_name)

    menu = MenuService(MenuRepository(database))
    sessions = SessionManager(
        SessionRepository(database), session_timeout=settings.session_timeout_seconds
    )
    llm = OrderLLMService(OpenRouterClient(settings), settings)
    payment = PaymentService(settings, sessions)
    rules = None
    if settings.nlu_mode != "llm":
        rules = RulesEngine(
            settings.restaurant_name,
            confirm_threshold=settings.nlu_confirm_threshold,
            min_confidence=settings.nlu_min_confidence,
        )
    engine = build_engine(settings.nlu_mode, rules, llm, llm_configured=_llm_configured(settings))
    conversation = ConversationService(
        menu=menu,
        sessions=sessions,
        engine=engine,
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
        tts=EdgeTTSService(settings),
        audio_streams=AudioStreamService(),
        asr=build_asr(settings),
        rules=rules,
    )


def _llm_configured(settings: Settings) -> bool:
    key = settings.openrouter_api_key
    return bool(key and key.get_secret_value().strip())


async def _periodic_cleanup(services: Services) -> None:
    interval = services.settings.session_cleanup_interval_seconds
    while True:
        await asyncio.sleep(interval)
        try:
            await services.sessions.cleanup_expired_sessions()
            services.tts.cleanup_old_audio()
        except Exception as exc:  # keep the loop alive
            logger.error("Periodic cleanup error: %s", exc)


async def start_services(services: Services) -> None:
    """Initialise services in dependency order (same order as the legacy app)."""

    # 1. MongoDB: fatal, everything depends on it
    await services.database.connect()
    await services.database.create_indexes()
    await services.database.ensure_menu_cache_document()

    # 2. Menu cache: fatal, ordering is impossible without a menu
    await services.menu.load_menu_to_cache()

    # 3. Speech recognition: non-fatal (text chat still works without it)
    if services.asr is not None:
        try:
            ready = await services.asr.initialize()
            logger.info("ASR (%s) available: %s", services.asr.name, ready)
            if ready and services.settings.whisper_vocabulary_hint:
                items = await services.menu.get_menu_items_flat()
                services.asr.set_vocabulary(menu_terms(item.get("name", "") for item in items))
        except Exception as exc:
            logger.warning("ASR initialisation failed (non-fatal): %s", exc)

    # 4. Rules engine: train the intent classifier (~2-4 s, in a worker thread).
    #    Non-fatal: hybrid mode then uses the LLM for every turn.
    if services.rules is not None:
        try:
            await asyncio.to_thread(services.rules.train)
            services.rules.set_menu(await services.menu.get_menu_items_flat())
            logger.info("Order engine: %s (rules ready)", services.settings.nlu_mode)
        except Exception as exc:
            logger.error("Rules engine unavailable (%s); NLU_MODE=%s will %s", exc,
                         services.settings.nlu_mode,
                         "fail" if services.settings.nlu_mode == "rules" else "use the LLM only")

    # 5. LLM: non-fatal, retried lazily on the first request. Not used in rules mode.
    if not services.llm_in_use:
        logger.info("LLM not used (NLU_MODE=%s, key %s)", services.settings.nlu_mode,
                    "set" if _llm_configured(services.settings) else "not set")
    else:
        await _start_llm(services)

    # 6. TTS: falls back to demo (silent) mode instead of failing
    try:
        await services.tts.initialize()
    except Exception as exc:
        logger.warning("TTS initialisation failed (non-fatal): %s", exc)

    # 7. Background cleanup (expired sessions, old TTS audio files)
    services.cleanup_task = asyncio.create_task(_periodic_cleanup(services))
    logger.info("QuickServe services ready")


async def _start_llm(services: Services) -> None:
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
    if services.asr is not None:
        try:
            await services.asr.close()
        except Exception:
            pass
    await services.database.close()
    logger.info("QuickServe services stopped")
