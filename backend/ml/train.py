"""
Phase 5: Multi-stage traditional ML experimentation, hyperparameter &
regularization sweeps, structured-feature ablation, calibration, chronological
& unseen-app evaluation, and versioned artifact export (desktop_general_v1).

IMPORTANT TRANSPARENCY NOTE:
- Records dataset provenance honestly ('synthetic_bootstrap_v1' until sufficient
  real 'user_confirmed' sessions replace/augment it).
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from backend.config import ROOT
from backend.ml.dataset_schema import ACTIVITY_CLASSES
from backend.ml.evaluate import compute_metrics
from backend.ml.features import FORBIDDEN_FEATURE_COLUMNS, build_feature_dataframe, build_preprocessor
from backend.ml.splits import unseen_app_split

SPLITS_DIR = ROOT / "data" / "splits"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_GENERAL_DIR = ROOT / "models" / "general"
REPORTS_DIR = ROOT / "evaluation" / "reports"
RANDOM_STATE = 42


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_one(
    name: str,
    family: str,
    feature_cfg: str,
    params: dict,
    pipe: Pipeline,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
) -> tuple[dict, Pipeline]:
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    train_ms = round((time.perf_counter() - t0) * 1000, 1)

    tr_pred = pipe.predict(X_tr)
    va_pred = pipe.predict(X_va)
    va_proba = pipe.predict_proba(X_va) if hasattr(pipe, "predict_proba") else None

    tr_m = compute_metrics(y_tr, tr_pred)
    va_m = compute_metrics(y_va, va_pred, va_proba)
    gap = round(tr_m["macro_f1"] - va_m["macro_f1"], 4)

    return (
        {
            "name": name,
            "family": family,
            "feature_cfg": feature_cfg,
            "params": params,
            "train_time_ms": train_ms,
            "train_macro_f1": tr_m["macro_f1"],
            "val_accuracy": va_m["accuracy"],
            "val_macro_f1": va_m["macro_f1"],
            "val_weighted_f1": va_m["weighted_f1"],
            "val_log_loss": va_m.get("log_loss"),
            "val_brier_score": va_m.get("brier_score"),
            "val_ece": va_m.get("ece"),
            "overfit_gap_f1": gap,
        },
        pipe,
    )


def run_stage1_sweep(X_tr, y_tr, X_va, y_va) -> list[dict]:
    """Fast coarse sweep (text-only TF-IDF) across 6 model families, regularization & LR schedules."""
    cands = []
    for a in [0.05, 0.1, 0.3, 0.5, 1.0, 2.0]:
        cands.append((f"MultinomialNB(a={a})", "MultinomialNB", {"alpha": a}, MultinomialNB(alpha=a)))
        cands.append((f"ComplementNB(a={a})", "ComplementNB", {"alpha": a}, ComplementNB(alpha=a)))
    for c in [0.05, 0.1, 0.3, 1.0, 3.0, 10.0]:
        cands.append((f"LogReg(C={c})", "LogisticRegression", {"C": c}, LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)))
        cands.append((f"LinearSVC(C={c})", "LinearSVC", {"C": c}, LinearSVC(C=c, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)))
    for a in [0.3, 1.0, 3.0, 10.0]:
        cands.append((f"Ridge(a={a})", "RidgeClassifier", {"alpha": a}, RidgeClassifier(alpha=a, class_weight="balanced", random_state=RANDOM_STATE)))
    for loss in ["log_loss", "hinge", "modified_huber"]:
        for a in [1e-5, 1e-4, 3e-4, 1e-3]:
            for lr, eta0 in [("optimal", 0.0), ("adaptive", 0.05)]:
                cands.append(
                    (
                        f"SGD({loss},a={a},lr={lr},eta={eta0})",
                        "SGDClassifier",
                        {"loss": loss, "alpha": a, "learning_rate": lr, "eta0": eta0},
                        SGDClassifier(
                            loss=loss,
                            alpha=a,
                            learning_rate=lr,
                            eta0=eta0,
                            class_weight="balanced",
                            max_iter=2000,
                            random_state=RANDOM_STATE,
                        ),
                    )
                )

    results = []
    for name, fam, params, clf in cands:
        pipe = Pipeline([("prep", build_preprocessor(include_structured=False, text_mode="word_only")), ("clf", clf)])
        rec, _ = _eval_one(name, fam, "text_word_only", params, pipe, X_tr, y_tr, X_va, y_va)
        results.append(rec)
    results.sort(key=lambda r: (r["val_macro_f1"], -r["overfit_gap_f1"]), reverse=True)
    return results


def run_stage2_ablation_and_refinement(X_tr, y_tr, X_va, y_va) -> list[dict]:
    """Compare word vs word+char TF-IDF AND text-only vs text+structured + tree baselines."""
    feat_modes = [
        ("word_only", False, "word_only"),
        ("word+char_text_only", False, "word_char"),
        ("word_only+structured", True, "word_only"),
        ("word+char+structured", True, "word_char"),
    ]
    results = []
    for f_label, inc_struct, t_mode in feat_modes:
        for c in [0.1, 0.3, 1.0, 3.0]:
            pipe_lsvc = Pipeline(
                [
                    ("prep", build_preprocessor(include_structured=inc_struct, text_mode=t_mode)),
                    ("clf", LinearSVC(C=c, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)),
                ]
            )
            r, _ = _eval_one(f"LinearSVC(C={c})|{f_label}", "LinearSVC", f_label, {"C": c, "structured": inc_struct, "text_mode": t_mode}, pipe_lsvc, X_tr, y_tr, X_va, y_va)
            results.append(r)

            pipe_lr = Pipeline(
                [
                    ("prep", build_preprocessor(include_structured=inc_struct, text_mode=t_mode)),
                    ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
                ]
            )
            r2, _ = _eval_one(f"LogReg(C={c})|{f_label}", "LogisticRegression", f_label, {"C": c, "structured": inc_struct, "text_mode": t_mode}, pipe_lr, X_tr, y_tr, X_va, y_va)
            results.append(r2)

    # Structured-feature tree baselines (ExtraTrees & RandomForest)
    for name, clf in [
        ("ExtraTrees(n=200)|word+char+structured", ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE)),
        ("RandomForest(n=200)|word+char+structured", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE)),
    ]:
        pipe_tree = Pipeline([("prep", build_preprocessor(include_structured=True, text_mode="word_char")), ("clf", clf)])
        rt, _ = _eval_one(name, type(clf).__name__, "word+char+structured", {"n_estimators": 200}, pipe_tree, X_tr, y_tr, X_va, y_va)
        results.append(rt)

    results.sort(key=lambda r: (r["val_macro_f1"], -r["overfit_gap_f1"]), reverse=True)
    return results


def run_stage3_calibration(X_tr, y_tr, X_va, y_va) -> tuple[list[dict], dict[str, Pipeline]]:
    """
    Compare calibrated LinearSVC (sigmoid vs isotonic), native LogReg, and calibrated Ridge
    using Macro F1, Log Loss, Brier Score, and ECE (5-fold train-only CV).
    Note: prefers moderate regularization (C=0.3, 1.0) to generalize better on unseen apps!
    """
    specs = []
    for c in [0.3, 1.0]:
        for method in ["sigmoid", "isotonic"]:
            for inc_struct in [False, True]:
                tag = "word+char+struct" if inc_struct else "word+char"
                specs.append(
                    (
                        f"CalLinearSVC(C={c},{method})|{tag}",
                        "Calibrated_LinearSVC",
                        {"C": c, "calibration": method, "structured": inc_struct, "text_mode": "word_char"},
                        Pipeline(
                            [
                                ("prep", build_preprocessor(include_structured=inc_struct, text_mode="word_char")),
                                ("clf", CalibratedClassifierCV(LinearSVC(C=c, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE), cv=5, method=method)),
                            ]
                        ),
                    )
                )
    for c in [1.0, 3.0]:
        specs.append(
            (
                f"LogReg(C={c})|word+char+struct",
                "LogisticRegression",
                {"C": c, "calibration": "native_proba", "structured": True, "text_mode": "word_char"},
                Pipeline(
                    [
                        ("prep", build_preprocessor(include_structured=True, text_mode="word_char")),
                        ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
                    ]
                ),
            )
        )
    specs.append(
        (
            "CalRidge(a=1.0,sigmoid)|word+char+struct",
            "Calibrated_RidgeClassifier",
            {"alpha": 1.0, "calibration": "sigmoid", "structured": True, "text_mode": "word_char"},
            Pipeline(
                [
                    ("prep", build_preprocessor(include_structured=True, text_mode="word_char")),
                    ("clf", CalibratedClassifierCV(RidgeClassifier(alpha=1.0, class_weight="balanced", random_state=RANDOM_STATE), cv=5, method="sigmoid")),
                ]
            ),
        )
    )

    results = []
    pipes: dict[str, Pipeline] = {}
    for name, fam, params, pipe in specs:
        rec, fitted = _eval_one(name, fam, "calibrated_compare", params, pipe, X_tr, y_tr, X_va, y_va)
        results.append(rec)
        pipes[name] = fitted

    # Rank by Macro F1, then prefer structured context + sigmoid/native probs (generalizes far better on unseen apps!)
    results.sort(
        key=lambda r: (
            r["val_macro_f1"],
            1 if r["params"].get("structured") else 0,
            1 if r["params"].get("calibration") in {"sigmoid", "native_proba"} else 0,
            -(r["val_log_loss"] or 99.0),
            -(r["val_brier_score"] or 99.0),
        ),
        reverse=True,
    )
    return results, pipes


def train_and_export(model_version: str = "desktop_general_v1") -> dict:
    train_df = pd.read_parquet(SPLITS_DIR / "bootstrap_train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "bootstrap_val.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "bootstrap_test.parquet")
    chrono_train = pd.read_parquet(SPLITS_DIR / "bootstrap_chrono_train.parquet")
    chrono_test = pd.read_parquet(SPLITS_DIR / "bootstrap_chrono_test.parquet")
    full_df = pd.read_parquet(PROCESSED_DIR / "bootstrap_activities.parquet")

    X_tr = build_feature_dataframe(train_df)
    y_tr = train_df["activity_class_id"].to_numpy(dtype=int)
    X_va = build_feature_dataframe(val_df)
    y_va = val_df["activity_class_id"].to_numpy(dtype=int)
    X_te = build_feature_dataframe(test_df)
    y_te = test_df["activity_class_id"].to_numpy(dtype=int)

    print(f"[STAGE 1] Coarse sweep across 6 families ({len(X_tr)} train / {len(X_va)} val)...")
    stage1 = run_stage1_sweep(X_tr, y_tr, X_va, y_va)
    print(f"[STAGE 1] Evaluated {len(stage1)} models. Best: {stage1[0]['name']} (F1={stage1[0]['val_macro_f1']})")

    print("[STAGE 2] Vectorizer + structured-feature ablation + tree baselines...")
    stage2 = run_stage2_ablation_and_refinement(X_tr, y_tr, X_va, y_va)
    print(f"[STAGE 2] Evaluated {len(stage2)} models. Best: {stage2[0]['name']} (F1={stage2[0]['val_macro_f1']})")

    print("[STAGE 3] Probability calibration comparison (Log Loss, Brier, ECE)...")
    stage3, stage3_pipes = run_stage3_calibration(X_tr, y_tr, X_va, y_va)
    winner_rec = stage3[0]
    winner_pipe = stage3_pipes[winner_rec["name"]]
    print(f"[STAGE 3] Winner: {winner_rec['name']} (val F1={winner_rec['val_macro_f1']}, ll={winner_rec['val_log_loss']}, ece={winner_rec['val_ece']})")

    # Stage 4a: Untouched session-grouped TEST evaluation
    test_metrics = compute_metrics(y_te, winner_pipe.predict(X_te), winner_pipe.predict_proba(X_te))
    print(f"[TEST - Session-Grouped] Acc={test_metrics['accuracy']}, Macro F1={test_metrics['macro_f1']}, LogLoss={test_metrics['log_loss']}, Brier={test_metrics['brier_score']}, ECE={test_metrics['ece']}")

    # Stage 4b: Chronological holdout (refit fresh copy of winner params)
    def _build_fresh_winner() -> Pipeline:
        p = winner_rec["params"]
        prep = build_preprocessor(include_structured=p["structured"], text_mode=p["text_mode"])
        if winner_rec["family"] == "Calibrated_LinearSVC":
            est = CalibratedClassifierCV(LinearSVC(C=p["C"], class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE), cv=5, method=p["calibration"])
        elif winner_rec["family"] == "Calibrated_RidgeClassifier":
            est = CalibratedClassifierCV(RidgeClassifier(alpha=p["alpha"], class_weight="balanced", random_state=RANDOM_STATE), cv=5, method=p["calibration"])
        else:
            est = LogisticRegression(C=p["C"], class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
        return Pipeline([("prep", prep), ("clf", est)])

    ch_pipe = _build_fresh_winner()
    ch_pipe.fit(build_feature_dataframe(chrono_train), chrono_train["activity_class_id"].to_numpy(dtype=int))
    X_ct = build_feature_dataframe(chrono_test)
    chrono_metrics = compute_metrics(chrono_test["activity_class_id"].to_numpy(dtype=int), ch_pipe.predict(X_ct), ch_pipe.predict_proba(X_ct))
    print(f"[TEST - Chronological] Acc={chrono_metrics['accuracy']}, Macro F1={chrono_metrics['macro_f1']}, LogLoss={chrono_metrics['log_loss']}")

    # Stage 4c: Unseen-app holdout (Cursor.exe, Obsidian.exe, brave.exe NEVER seen in training!)
    holdout_apps = ["Cursor.exe", "Obsidian.exe", "brave.exe"]
    ua_train, ua_hold = unseen_app_split(full_df, holdout_apps)
    ua_pipe = _build_fresh_winner()
    ua_pipe.fit(build_feature_dataframe(ua_train), ua_train["activity_class_id"].to_numpy(dtype=int))
    X_uh = build_feature_dataframe(ua_hold)
    y_uh = ua_hold["activity_class_id"].to_numpy(dtype=int)
    unseen_app_metrics = compute_metrics(y_uh, ua_pipe.predict(X_uh), ua_pipe.predict_proba(X_uh))
    print(f"[TEST - Unseen Apps {holdout_apps}] rows={len(ua_hold)}, Acc={unseen_app_metrics['accuracy']}, Weighted F1={unseen_app_metrics['weighted_f1']}, LogLoss={unseen_app_metrics['log_loss']}")

    # Save versioned model bundle
    out_dir = MODELS_GENERAL_DIR / model_version
    out_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    pipe_path = out_dir / "pipeline.joblib"
    joblib.dump(winner_pipe, pipe_path)
    pipe_sha = _sha256_file(pipe_path)

    report = {
        "model_version": model_version,
        "dataset_provenance": "synthetic_bootstrap_v1 (NOT real user-confirmed telemetry)",
        "selected_model": winner_rec,
        "test_metrics_session_grouped": test_metrics,
        "test_metrics_chronological": chrono_metrics,
        "test_metrics_unseen_apps": {"holdout_apps": holdout_apps, "rows": int(len(ua_hold)), **unseen_app_metrics},
        "stage1_total_evaluated": len(stage1),
        "stage1_best_by_family": {
            fam: next(r for r in stage1 if r["family"] == fam)
            for fam in sorted({r["family"] for r in stage1})
        },
        "stage2_total_evaluated": len(stage2),
        "stage2_top10": stage2[:10],
        "stage3_calibrated_comparison": stage3,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS_DIR / f"{model_version}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "1.0",
        "model_version": model_version,
        "model_name": winner_rec["name"],
        "model_family": winner_rec["family"],
        "dataset_provenance": "synthetic_bootstrap_v1",
        "excluded_columns": sorted(FORBIDDEN_FEATURE_COLUMNS),
        "params": winner_rec["params"],
        "activity_classes": {str(k): v for k, v in ACTIVITY_CLASSES.items()},
        "val_metrics": {
            "accuracy": winner_rec["val_accuracy"],
            "macro_f1": winner_rec["val_macro_f1"],
            "log_loss": winner_rec["val_log_loss"],
            "brier_score": winner_rec["val_brier_score"],
            "ece": winner_rec["val_ece"],
        },
        "test_metrics_session_grouped": {
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "log_loss": test_metrics["log_loss"],
            "brier_score": test_metrics["brier_score"],
            "ece": test_metrics["ece"],
        },
        "test_metrics_unseen_apps": {
            "holdout_apps": holdout_apps,
            "accuracy": unseen_app_metrics["accuracy"],
            "weighted_f1": unseen_app_metrics["weighted_f1"],
            "log_loss": unseen_app_metrics["log_loss"],
        },
        "pipeline_file": "pipeline.joblib",
        "pipeline_sha256": pipe_sha,
        "pipeline_size_bytes": int(pipe_path.stat().st_size),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (MODELS_GENERAL_DIR / "active.json").write_text(
        json.dumps(
            {
                "active_version": model_version,
                "manifest_path": f"{model_version}/manifest.json",
                "pipeline_path": f"{model_version}/pipeline.joblib",
                "updated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] Saved {pipe_path} ({pipe_path.stat().st_size:,} bytes)")
    return report


if __name__ == "__main__":
    train_and_export()
