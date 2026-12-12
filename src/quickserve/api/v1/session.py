"""Session inspection and deletion."""

from fastapi import APIRouter, Depends, HTTPException

from quickserve.api.deps import get_services
from quickserve.container import Services
from quickserve.schemas.responses import MessageResponse, SessionResponse

router = APIRouter(tags=["session"])


@router.get("/session/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str, services: Services = Depends(get_services)):
    session = await services.sessions.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return SessionResponse(session=session)


@router.delete("/session/{session_id}", response_model=MessageResponse)
async def delete_session(session_id: str, services: Services = Depends(get_services)):
    if not await services.sessions.end_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return MessageResponse(message=f"Session {session_id} deleted")
