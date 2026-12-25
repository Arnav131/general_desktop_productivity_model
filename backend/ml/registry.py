"""
Phase 7: Separate Personal Binary Productivity Model, Version Registry,
Golden Holdout Regression Gate, Experiment History & Instant Rollback.

Guarantees:
- Trains ONLY on explicit user-confirmed labels (label_status == 'user_confirmed')
  whose personal_productivity is 'productive' (1) or 'unproductive' (0).
- 'needs_review' and 'excluded' are NEVER included in binary training.
- Untouched evaluation/golden_test.jsonl is strictly excluded from training.
- Promotes a candidate ONLY if it passes the regression gate on the same eval set.
- Syncs promoted/rejected/rolled-back events to SQLite model_versions & training_runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from backend.config import ROOT, load_taxonomy_config
from backend.ml.annotation import load_golden_records, load_reviewed_records
from backend.ml.features import build_feature_dataframe, build_preprocessor
from backend.ml.splits import exclude_golden_holdout
from backend.storage.database import get_connection, init_db

RANDOM_STATE = 42


def get_personal_models_dir() -> Path:
    override = os.getenv("DPC_PERSONAL_MODELS_DIR")
    return Path(override) if override else ROOT / "models" / "personal"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_active(base: Path) -> dict[str, Any] | None:
    p = base / "active.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _next_version(base: Path) -> str:
    nums = []
    if base.exists():
        for child in base.iterdir():
            if child.is_dir() and child.name.startswith("desktop_personal_v"):
                s = child.name.removeprefix("desktop_personal_v")
                if s.isdigit():
                    nums.append(int(s))
    return f"desktop_personal_v{(max(nums) + 1) if nums else 1}"


def _log_training_run(status: str, metrics: dict[str, Any]) -> str:
    run_id = f"run_{uuid.uuid4().hex[:10]}"
    init_db()
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO training_runs (run_id, model_type, status, metrics_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, "desktop_personal_binary", status, json.dumps(metrics), _utc_now()),
        )
        conn.commit()
    finally:
        conn.close()
    return run_id


def _record_model_version(version: str, artifact_path: str, metrics: dict[str, Any], status: str) -> None:
    init_db()
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO model_versions (model_version, model_type, artifact_path, metrics_json, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_version) DO UPDATE SET status=excluded.status, metrics_json=excluded.metrics_json
            """,
            (version, "desktop_personal_binary", artifact_path, json.dumps(metrics), status, _utc_now()),
        )
        conn.commit()
    finally:
        conn.close()


def list_training_runs(limit: int = 50) -> list[dict[str, Any]]:
    init_db()
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM training_runs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
            out.append(d)
        return out
    finally:
        conn.close()


def _score_binary(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    preds = pipe.predict(X)
    probs = np.clip(np.asarray(pipe.predict_proba(X), dtype=float), 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return {
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "macro_f1": round(float(f1_score(y, preds, average="macro", zero_division=0)), 4),
        "productive_precision": round(float(precision_score(y, preds, pos_label=1, zero_division=0)), 4),
        "log_loss": round(float(log_loss(y, probs, labels=[0, 1])), 4),
        "eval_rows": int(len(y)),
    }


def _make_candidates(min_cls: int) -> list[tuple[str, Pipeline]]:
    cands = [
        (
            "PersonalLogReg(C=1.0)|word+char+struct",
            Pipeline(
                [
                    ("prep", build_preprocessor(include_structured=True, text_mode="word_char", min_df=1)),
                    ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "PersonalLogReg(C=3.0)|word+char+struct",
            Pipeline(
                [
                    ("prep", build_preprocessor(include_structured=True, text_mode="word_char", min_df=1)),
                    ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
    ]
    if min_cls >= 3:
        cv = min(3, min_cls)
        cands.append(
            (
                f"PersonalCalLinearSVC(C=0.5,cv={cv})",
                Pipeline(
                    [
                        ("prep", build_preprocessor(include_structured=True, text_mode="word_char", min_df=1)),
                        ("clf", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE), cv=cv, method="sigmoid")),
                    ]
                ),
            )
        )
    return cands


class PersonalBinaryPredictor:
    def __init__(self):
        self._lock = threading.Lock()
        self._cached_dir: Path | None = None
        self._cached_version: str | None = None
        self._pipeline = None
        self._manifest: dict[str, Any] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._cached_version = None
            self._pipeline = None
            self._manifest = {}

    def _load_if_needed(self) -> bool:
        base = get_personal_models_dir()
        active = _read_active(base)
        if not active:
            self._pipeline = None
            self._cached_version = None
            return False
        ver = active.get("active_version")
        if self._pipeline is not None and self._cached_dir == base and self._cached_version == ver:
            return True
        pipe_path = base / active.get("pipeline_path", "")
        man_path = base / active.get("manifest_path", "")
        if not pipe_path.is_file() or not man_path.is_file():
            self._pipeline = None
            self._cached_version = None
            return False
        self._pipeline = joblib.load(pipe_path)
        self._manifest = json.loads(man_path.read_text(encoding="utf-8"))
        self._cached_dir = base
        self._cached_version = ver
        return True

    def status(self) -> dict[str, Any]:
        base = get_personal_models_dir()
        active = _read_active(base)
        with self._lock:
            loaded = self._load_if_needed()
            if not loaded or not active:
                return {"loaded": False, "active_version": None, "previous_version": None, "history": []}
            return {
                "loaded": True,
                "active_version": self._cached_version,
                "previous_version": active.get("previous_version"),
                "model_name": self._manifest.get("model_name"),
                "eval_source": self._manifest.get("eval_source"),
                "metrics": self._manifest.get("metrics"),
                "history": active.get("history", []),
            }

    def predict(self, record: dict[str, Any]) -> tuple[str, float, str] | None:
        with self._lock:
            if not self._load_if_needed() or self._pipeline is None or not self._cached_version:
                return None
            pipe = self._pipeline
            ver = self._cached_version
        X = build_feature_dataframe(pd.DataFrame([record]))
        probs = np.asarray(pipe.predict_proba(X)[0], dtype=float)
        idx = int(np.argmax(probs))
        return ("productive" if idx == 1 else "unproductive"), float(probs[idx]), ver


_DEFAULT_PERSONAL = PersonalBinaryPredictor()


def get_personal_predictor() -> PersonalBinaryPredictor:
    return _DEFAULT_PERSONAL


def retrain_personal_model(
    *,
    force: bool = False,
    reason: str = "manual_local_trigger",
    reviewed_file: Path | None = None,
    golden_file: Path | None = None,
    candidate_builder=None,
) -> dict[str, Any]:
    cfg = load_taxonomy_config().get("retraining", {})
    min_total = int(cfg.get("min_new_confirmed_samples", 100))
    min_per_class = int(cfg.get("min_per_class", 10))
    max_reg = float(cfg.get("max_macro_f1_regression", 0.0))

    raw_confirmed = load_reviewed_records(reviewed_file, confirmed_only=True)
    golden_raw = [
        r
        for r in load_golden_records(golden_file)
        if r.get("personal_productivity") in {"productive", "unproductive"}
    ]

    # Binary training uses ONLY productive / unproductive (exclude needs_review & excluded!)
    binary_rows = [
        r for r in raw_confirmed if r.get("personal_productivity") in {"productive", "unproductive"}
    ]
    df_all = pd.DataFrame(binary_rows) if binary_rows else pd.DataFrame()
    df_golden = pd.DataFrame(golden_raw) if golden_raw else pd.DataFrame()
    df_train_pool = exclude_golden_holdout(df_all, df_golden) if not df_all.empty else df_all

    prod_n = int((df_train_pool["personal_productivity"] == "productive").sum()) if not df_train_pool.empty else 0
    unprod_n = int((df_train_pool["personal_productivity"] == "unproductive").sum()) if not df_train_pool.empty else 0
    stats = {
        "confirmed_binary_rows": int(len(df_train_pool)),
        "productive_count": prod_n,
        "unproductive_count": unprod_n,
        "golden_binary_count": int(len(df_golden)),
    }

    enough = len(df_train_pool) >= min_total and prod_n >= min_per_class and unprod_n >= min_per_class
    if not enough and not force:
        return {
            "status": "skipped_insufficient_feedback",
            "reason": f"Need >= {min_total} confirmed binary samples (>= {min_per_class}/class).",
            "stats": stats,
        }

    if prod_n < 2 or unprod_n < 2:
        return {
            "status": "skipped_single_or_tiny_class",
            "reason": "Need at least 2 confirmed samples in both productive and unproductive classes.",
            "stats": stats,
        }

    golden_classes = set(df_golden["personal_productivity"]) if not df_golden.empty else set()
    if len(df_golden) >= 4 and len(golden_classes) == 2:
        tr_df = df_train_pool
        ev_df = df_golden
        eval_source = "golden_test"
    else:
        y_tmp = (df_train_pool["personal_productivity"] == "productive").astype(int).to_numpy()
        tr_df, ev_df = train_test_split(df_train_pool, test_size=0.25, stratify=y_tmp, random_state=RANDOM_STATE)
        eval_source = "internal_val_split"

    X_tr = build_feature_dataframe(tr_df)
    y_tr = (tr_df["personal_productivity"] == "productive").astype(int).to_numpy()
    X_ev = build_feature_dataframe(ev_df)
    y_ev = (ev_df["personal_productivity"] == "productive").astype(int).to_numpy()

    min_cls = int(min(np.sum(y_tr == 0), np.sum(y_tr == 1)))
    candidates = candidate_builder(min_cls) if candidate_builder else _make_candidates(min_cls)

    cand_scores = []
    best_pipe = None
    best_rec = None
    for name, pipe in candidates:
        pipe.fit(X_tr, y_tr)
        m = _score_binary(pipe, X_ev, y_ev)
        rec = {"name": name, **m}
        cand_scores.append(rec)
        if best_rec is None or (rec["macro_f1"], rec["productive_precision"], -rec["log_loss"]) > (
            best_rec["macro_f1"],
            best_rec["productive_precision"],
            -best_rec["log_loss"],
        ):
            best_rec = rec
            best_pipe = pipe

    base = get_personal_models_dir()
    base.mkdir(parents=True, exist_ok=True)
    active = _read_active(base)
    prev_ver = active.get("active_version") if active else None
    prev_metrics = None
    if prev_ver and active:
        prev_pipe_path = base / active["pipeline_path"]
        if prev_pipe_path.is_file():
            prev_metrics = _score_binary(joblib.load(prev_pipe_path), X_ev, y_ev)

    # Regression gate
    if prev_metrics is not None and best_rec["macro_f1"] < prev_metrics["macro_f1"] - max_reg:
        payload = {
            "status": "rejected_regression",
            "candidate": best_rec,
            "active_version": prev_ver,
            "active_metrics": prev_metrics,
            "eval_source": eval_source,
            "stats": stats,
            "reason": reason,
        }
        payload["run_id"] = _log_training_run("rejected_regression", payload)
        return payload

    new_ver = _next_version(base)
    ver_dir = base / new_ver
    ver_dir.mkdir(parents=True, exist_ok=True)
    pipe_path = ver_dir / "pipeline.joblib"
    joblib.dump(best_pipe, pipe_path)
    pipe_sha = _sha256_file(pipe_path)

    manifest = {
        "schema_version": "1.0",
        "model_version": new_ver,
        "model_name": best_rec["name"],
        "previous_version": prev_ver,
        "eval_source": eval_source,
        "metrics": best_rec,
        "previous_metrics": prev_metrics,
        "stats": stats,
        "pipeline_file": "pipeline.joblib",
        "pipeline_sha256": pipe_sha,
        "sklearn_version": sklearn.__version__,
        "created_at_utc": _utc_now(),
    }
    (ver_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    history = list(active.get("history", [])) if active else []
    history.append(new_ver)
    (base / "active.json").write_text(
        json.dumps(
            {
                "active_version": new_ver,
                "previous_version": prev_ver,
                "manifest_path": f"{new_ver}/manifest.json",
                "pipeline_path": f"{new_ver}/pipeline.joblib",
                "history": history,
                "updated_at_utc": _utc_now(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    get_personal_predictor().invalidate()

    _record_model_version(new_ver, str(pipe_path), best_rec, "promoted")
    run_id = _log_training_run(
        "promoted",
        {"new_version": new_ver, "previous_version": prev_ver, "eval_source": eval_source, "metrics": best_rec, "stats": stats, "reason": reason},
    )
    return {
        "status": "promoted",
        "run_id": run_id,
        "new_version": new_ver,
        "previous_version": prev_ver,
        "eval_source": eval_source,
        "metrics": best_rec,
        "previous_metrics": prev_metrics,
        "all_candidates": cand_scores,
        "stats": stats,
    }


def rollback_personal_model(target_version: str | None = None) -> dict[str, Any]:
    base = get_personal_models_dir()
    active = _read_active(base)
    if not active:
        return {"status": "no_personal_model_version"}
    curr = active.get("active_version")
    chosen = target_version or active.get("previous_version")
    if not chosen:
        return {"status": "no_previous_version", "active_version": curr}

    ver_dir = base / chosen
    pipe_path = ver_dir / "pipeline.joblib"
    man_path = ver_dir / "manifest.json"
    if not pipe_path.is_file() or not man_path.is_file():
        raise FileNotFoundError(f"Archived personal model not found: {chosen}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if _sha256_file(pipe_path) != manifest.get("pipeline_sha256"):
        raise RuntimeError(f"Checksum mismatch for {chosen}")

    (base / "active.json").write_text(
        json.dumps(
            {
                "active_version": chosen,
                "previous_version": curr if curr != chosen else manifest.get("previous_version"),
                "manifest_path": f"{chosen}/manifest.json",
                "pipeline_path": f"{chosen}/pipeline.joblib",
                "history": active.get("history", []),
                "updated_at_utc": _utc_now(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    get_personal_predictor().invalidate()
    run_id = _log_training_run("rolled_back", {"from_version": curr, "to_version": chosen})
    return {"status": "rolled_back", "run_id": run_id, "from_version": curr, "to_version": chosen}
