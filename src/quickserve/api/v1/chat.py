"""Text chat endpoint (same orchestrator as voice)."""

import logging
import time
from typing import Optional

from fastapi import APIRouter, Depends, Form, HTTPException

from quickserve.api.deps import get_services
from quickserve.container import Services
from quickserve.schemas.responses import ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    message: str = Form(...),
    session_id: Optional[str] = Form(default=None),
    services: Services = Depends(get_services),
):
    """One conversational turn: message in, reply + updated order out."""
    try:
        started = time.time()
        turn = await services.conversation.process_turn(
            user_message=message,
            session_id=session_id,
            language="english",
            channel="chat",
        )
        current_order = turn.get("current_order", {})
        return ChatResponse(
            session_id=turn["session_id"],
            user_message=message,
            ai_response=turn.get("ai_response", ""),
            conversation_state=turn.get("ai_action", "general"),
            order_items=current_order.get("items", []),
            order_total=current_order.get("total", 0),
            response_time=time.time() - started,
            # which engine answered: "OpenRouter" (LLM) or "rules" (built-in engine)
            model_used="rules" if turn.get("order_action") == "rules_managed" else "OpenRouter",
            order_finalized=turn.get("order_finalized", False),
        )
    except Exception as exc:
        logger.error("Chat error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
