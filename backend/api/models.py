from __future__ import annotations

from fastapi import APIRouter

from backend.config import SCHEMA_VERSION
from backend.ml.predict import get_desktop_predictor
from backend.ml.registry import get_personal_predictor

router = APIRouter(prefix="/api/v1/models", tags=["models"])


@router.get("/status")
def get_models_status():
    return {
        "schema_version": SCHEMA_VERSION,
        "desktop_general_model": get_desktop_predictor().status(),
        "desktop_personal_model": get_personal_predictor().status(),
    }
