from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.api.desktop import require_local_access
from backend.ingestion.normalizer import normalize_browser_event
from backend.schemas.events import BrowserEventIn, IngestResponse
from backend.sessions.builder import get_session_builder
from backend.storage.database import append_raw_jsonl, insert_event

router = APIRouter(prefix="/api/v1/browser", tags=["browser"])


@router.post("/event", response_model=IngestResponse)
def ingest_browser_event(evt: BrowserEventIn, request: Request):
    require_local_access(request)
    try:
        norm = normalize_browser_event(evt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid timestamp: {exc}") from exc

    inserted = insert_event(norm)
    if not inserted:
        return IngestResponse(
            status="duplicate_ignored",
            event_id=norm["event_id"],
            source="browser",
            normalized_timestamp=norm["timestamp"],
            session_id=None,
        )

    append_raw_jsonl(norm)
    sess = get_session_builder().process_event(norm)
    return IngestResponse(
        status="recorded",
        event_id=norm["event_id"],
        source="browser",
        normalized_timestamp=norm["timestamp"],
        session_id=sess["session_id"] if sess else None,
    )
