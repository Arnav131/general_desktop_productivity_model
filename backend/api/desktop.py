from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.config import LOOPBACK_HOSTS, get_local_token
from backend.ingestion.normalizer import normalize_desktop_event
from backend.schemas.events import DesktopEventIn, IngestResponse
from backend.sessions.builder import get_session_builder
from backend.storage.database import append_raw_jsonl, insert_event

router = APIRouter(prefix="/api/v1/desktop", tags=["desktop"])


def require_local_access(request: Request) -> None:
    host = request.client.host if request.client else ""
    if host not in LOOPBACK_HOSTS:
        raise HTTPException(status_code=403, detail=f"Local-only endpoint (got '{host}').")
    expected = get_local_token()
    if expected and request.headers.get("X-Local-Token", "") != expected:
        raise HTTPException(status_code=403, detail="Invalid local authentication token.")


@router.post("/event", response_model=IngestResponse)
def ingest_desktop_event(evt: DesktopEventIn, request: Request):
    require_local_access(request)
    try:
        norm = normalize_desktop_event(evt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid timestamp: {exc}") from exc

    inserted = insert_event(norm)
    if not inserted:
        return IngestResponse(
            status="duplicate_ignored",
            event_id=norm["event_id"],
            source="desktop",
            normalized_timestamp=norm["timestamp"],
            session_id=None,
        )

    append_raw_jsonl(norm)
    sess = get_session_builder().process_event(norm)
    return IngestResponse(
        status="recorded",
        event_id=norm["event_id"],
        source="desktop",
        normalized_timestamp=norm["timestamp"],
        session_id=sess["session_id"] if sess else None,
    )
