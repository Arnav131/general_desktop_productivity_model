from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.api.desktop import require_local_access
from backend.ml.registry import (
    list_training_runs,
    retrain_personal_model,
    rollback_personal_model,
)

router = APIRouter(prefix="/api/v1/training", tags=["training"])


class RetrainIn(BaseModel):
    force: bool = False
    reason: str | None = Field(default="manual_local_trigger", max_length=200)


class RollbackIn(BaseModel):
    target_version: str | None = Field(default=None, max_length=64)


@router.post("/retrain")
def trigger_retrain(req: RetrainIn, request: Request):
    require_local_access(request)
    return retrain_personal_model(force=req.force, reason=req.reason or "manual_local_trigger")


@router.post("/rollback")
def trigger_rollback(req: RollbackIn, request: Request):
    require_local_access(request)
    try:
        return rollback_personal_model(target_version=req.target_version)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/history")
def training_history(limit: int = Query(default=25, ge=1, le=100)):
    items = list_training_runs(limit=limit)
    return {"total": len(items), "items": items}
