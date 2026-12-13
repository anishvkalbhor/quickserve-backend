"""Payment endpoints used by the order page's checkout sheet.

The order flow normally opens the sheet from the WebSocket ``payment_required``
event; these routes cover fetching, (re)creating and, in demo mode, confirming
a payment.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from quickserve.api.deps import get_services
from quickserve.container import Services

router = APIRouter(tags=["payment"])


@router.get("/payment/session/{session_id}")
async def get_payment_session(session_id: str, services: Services = Depends(get_services)):
    session = await services.sessions.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    return {
        "success": True,
        "session_id": session_id,
        "payment": session.get("payment") or {},
        "current_order": session.get("current_order", {}),
    }


@router.post("/payment/create/{session_id}")
async def create_payment_session(
    session_id: str,
    provider: Optional[str] = Query(default=None),
    services: Services = Depends(get_services),
):
    session = await services.sessions.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    current_order = session.get("current_order", {})
    if not current_order.get("items"):
        raise HTTPException(status_code=400, detail="Session has no active order")

    try:
        payment = await services.payment.create_or_get_payment_session(
            session_id=session_id, current_order=current_order, provider=provider
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"success": True, "session_id": session_id, "payment": payment}


@router.post("/payment/mock-confirm/{session_id}")
async def mock_confirm_payment(session_id: str, services: Services = Depends(get_services)):
    """Simulate a successful payment (demo mode only).

    The legacy endpoint had no mode check, so with real gateways enabled anyone
    could mark an order as paid without paying. It is now refused unless
    ``PAYMENT_GATEWAY_MODE=mock``.
    """
    if services.payment.mode != "mock":
        raise HTTPException(
            status_code=403, detail="Mock confirmation is disabled when payments are live"
        )

    try:
        result = await services.payment.confirm_mock_payment(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"success": True, **result}
