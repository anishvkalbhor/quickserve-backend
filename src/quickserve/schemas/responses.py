"""Response models for the HTTP API (shapes match the legacy backend)."""

from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict


class MenuResponse(BaseModel):
    success: bool = True
    menu: Dict[str, List[Dict[str, Any]]]
    offers: List[Dict[str, Any]]
    version: int


class ChatResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allow the legacy ``model_used`` field

    success: bool = True
    session_id: str
    user_message: str
    ai_response: str
    conversation_state: str
    order_items: List[Dict[str, Any]]
    order_total: float
    response_time: float
    model_used: str
    order_finalized: bool


class SessionResponse(BaseModel):
    success: bool = True
    session: Dict[str, Any]


class MessageResponse(BaseModel):
    success: bool = True
    message: str
