"""
Thread-safe loader for the active Desktop General Activity Classifier
(models/general/active.json -> pipeline.joblib).
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.config import ROOT, load_taxonomy_config
from backend.ml.dataset_schema import ACTIVITY_CLASSES
from backend.ml.features import build_feature_dataframe
from backend.policy.decision_engine import decide_activity_status


class ModelUnavailableError(RuntimeError):
    """Raised when no valid desktop general model is loaded."""


def get_general_models_dir() -> Path:
    override = os.getenv("DPC_GENERAL_MODELS_DIR")
    return Path(override) if override else ROOT / "models" / "general"


@dataclass(frozen=True)
class DesktopActivityPrediction:
    activity_class_id: int
    activity_class: str
    activity_confidence: float
    class_probabilities: dict[str, float]
    model_version: str
    needs_review: bool
    decision_status: str = "automatic"
    decision_reason: str = "high_confidence_automatic"
    final_activity: str | None = None
    raw_probabilities: dict[str, float] | None = None


class DesktopActivityPredictor:
    def __init__(self):
        self._lock = threading.Lock()
        self._cached_dir: Path | None = None
        self._cached_version: str | None = None
        self._pipeline = None
        self._manifest: dict[str, Any] = {}

    def _load_if_needed(self) -> None:
        base = get_general_models_dir()
        active_path = base / "active.json"
        if not active_path.is_file():
            raise ModelUnavailableError(f"Active desktop model pointer missing: {active_path}")
        active = json.loads(active_path.read_text(encoding="utf-8"))
        version = active["active_version"]
        if self._pipeline is not None and self._cached_dir == base and self._cached_version == version:
            return
        pipe_path = base / active["pipeline_path"]
        man_path = base / active["manifest_path"]
        if not pipe_path.is_file() or not man_path.is_file():
            raise ModelUnavailableError(f"Model bundle missing for {version}")
        self._pipeline = joblib.load(pipe_path)
        self._manifest = json.loads(man_path.read_text(encoding="utf-8"))
        self._cached_dir = base
        self._cached_version = version

    def status(self) -> dict[str, Any]:
        with self._lock:
            try:
                self._load_if_needed()
                return {
                    "loaded": True,
                    "active_version": self._cached_version,
                    "model_name": self._manifest.get("model_name"),
                    "model_family": self._manifest.get("model_family"),
                    "dataset_provenance": self._manifest.get("dataset_provenance"),
                    "val_metrics": self._manifest.get("val_metrics"),
                    "test_metrics_session_grouped": self._manifest.get("test_metrics_session_grouped"),
                    "test_metrics_unseen_apps": self._manifest.get("test_metrics_unseen_apps"),
                }
            except ModelUnavailableError as exc:
                return {"loaded": False, "active_version": None, "error": str(exc)}

    def predict(self, record: dict[str, Any]) -> DesktopActivityPrediction:
        with self._lock:
            self._load_if_needed()
            pipe = self._pipeline
            version = self._cached_version or "unknown"

        df = pd.DataFrame([record])
        X = build_feature_dataframe(df)
        raw_arr = np.asarray(pipe.predict_proba(X)[0], dtype=float)
        cfg = load_taxonomy_config()
        threshold = float(cfg.get("policy_defaults", {}).get("confidence_threshold", 0.60))
        priv = cfg.get("privacy_defaults", {})

        # Fail-closed check before argmax so malformed/NaN/zero-sum vectors never become class 0
        if (
            raw_arr.ndim != 1
            or raw_arr.size != len(ACTIVITY_CLASSES)
            or not np.all(np.isfinite(raw_arr))
            or np.any(raw_arr < 0.0)
            or float(raw_arr.sum()) <= 0.0
        ):
            decision = decide_activity_status(
                predicted_activity=None,
                probabilities=None,
                confidence_threshold=threshold,
                process_name=record.get("process_name"),
                domain=record.get("domain"),
                excluded_apps=priv.get("excluded_apps"),
                excluded_domains=priv.get("excluded_domains"),
            )
            return DesktopActivityPrediction(
                activity_class_id=-1,
                activity_class="uncertain_or_mixed",
                activity_confidence=0.0,
                class_probabilities={},
                model_version=version,
                needs_review=decision.requires_review,
                decision_status=decision.decision_status,
                decision_reason=decision.decision_reason,
                final_activity=decision.final_activity,
                raw_probabilities=None,
            )

        norm = raw_arr / float(raw_arr.sum())
        pred_id = int(np.argmax(norm))
        pred_cls = ACTIVITY_CLASSES[pred_id]
        raw_prob_map = {ACTIVITY_CLASSES[i]: float(norm[i]) for i in range(len(ACTIVITY_CLASSES))}
        decision = decide_activity_status(
            predicted_activity=pred_cls,
            probabilities=raw_prob_map,
            confidence_threshold=threshold,
            process_name=record.get("process_name"),
            domain=record.get("domain"),
            excluded_apps=priv.get("excluded_apps"),
            excluded_domains=priv.get("excluded_domains"),
        )
        conf = round(float(decision.confidence), 4)
        prob_map = {k: round(v, 4) for k, v in raw_prob_map.items()}
        return DesktopActivityPrediction(
            activity_class_id=pred_id,
            activity_class=pred_cls,
            activity_confidence=conf,
            class_probabilities=prob_map,
            model_version=version,
            needs_review=decision.requires_review,
            decision_status=decision.decision_status,
            decision_reason=decision.decision_reason,
            final_activity=decision.final_activity,
            raw_probabilities=raw_prob_map,
        )


_DEFAULT_PREDICTOR = DesktopActivityPredictor()


def get_desktop_predictor() -> DesktopActivityPredictor:
    return _DEFAULT_PREDICTOR
