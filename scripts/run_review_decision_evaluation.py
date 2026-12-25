"""
Phase 3: Aligned Decision & Evaluation Re-evaluation.

Evaluates BOTH existing feature configurations under the single shared
`decide_activity_status` contract on identical splits:
  A. Original `exp3` baseline (`backend.ml.features.build_feature_dataframe`)
  B. `exp_domain_text_removed_v1` candidate (only `domain:` text removed; `url_path` & `domain_category` retained)

Strict guarantees:
  - Does NOT modify `models/general/desktop_general_v1/` or `models/general/active.json`.
  - Does NOT overwrite any historical evaluation JSON.
  - Does NOT promote or deploy any model.
  - Writes ONLY `evaluation/review_decision_metrics.json`.

Note on retraining:
  Saved `desktop_general_v1/pipeline.joblib` was trained on `bootstrap_train.parquet`,
  so validation/session-grouped test could reuse it, whereas unseen-app holdout
  and `exp_domain_text_removed_v1` were never saved as model artifacts (to avoid
  polluting `models/general/`). Both configs are therefore reproducibly fitted in
  memory with the exact same `LogReg(C=3.0, class_weight='balanced', max_iter=1000, random_state=42)`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from backend.config import ROOT
from backend.ml.dataset_schema import ACTIVITY_CLASSES
from backend.ml.evaluate import compute_metrics
from backend.ml.features import build_feature_dataframe, build_preprocessor
from backend.ml.splits import unseen_app_split
from backend.policy.decision_engine import decide_activity_status
from scripts.run_exp_domain_text_removed_v1 import build_feature_df_no_domain_text

SPLITS_DIR = ROOT / "data" / "splits"
PROCESSED_DIR = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "evaluation"
V1_PIPELINE_PATH = ROOT / "models" / "general" / "desktop_general_v1" / "pipeline.joblib"
ACTIVE_JSON_PATH = ROOT / "models" / "general" / "active.json"
EXPECTED_V1_SHA256 = "af3fe5864c2d9b24cce0b66dbfce658468c6ca55a793b63a6e9b7595bdad8c09"

HOLDOUT_APPS = ["Cursor.exe", "Obsidian.exe", "brave.exe"]
RANDOM_STATE = 42
CONF_THRESHOLD = 0.60


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fresh_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(include_structured=True, text_mode="word_char")),
            (
                "clf",
                LogisticRegression(
                    C=3.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                ),
            ),
        ]
    )


def _conf_bucket_auto(c: float) -> str:
    if c < 0.70:
        return "0.60-0.70"
    if c < 0.80:
        return "0.70-0.80"
    if c < 0.90:
        return "0.80-0.90"
    return "0.90-1.00"


def _calibration_bins(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    confs = np.max(y_proba, axis=1)
    preds = np.argmax(y_proba, axis=1)
    accs = (preds == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mc = float(np.mean(confs[mask]))
        ma = float(np.mean(accs[mask]))
        out.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_confidence": round(mc, 4),
                "empirical_accuracy": round(ma, 4),
                "abs_gap": round(abs(ma - mc), 4),
            }
        )
    return out


def _evaluate_config(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    remove_domain_text: bool,
) -> dict[str, Any]:
    builder = build_feature_df_no_domain_text if remove_domain_text else build_feature_dataframe
    X_tr = builder(train_df)
    y_tr = train_df["activity_class_id"].to_numpy(dtype=int)
    X_ev = builder(eval_df)
    y_ev = eval_df["activity_class_id"].to_numpy(dtype=int)

    pipe = _fresh_pipeline()
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_ev)
    y_proba = np.asarray(pipe.predict_proba(X_ev), dtype=float)

    aligned = compute_metrics(
        y_ev,
        y_pred,
        y_proba,
        confidence_threshold=CONF_THRESHOLD,
        process_names=eval_df["process_name"].tolist() if "process_name" in eval_df.columns else None,
        domains=eval_df["domain"].tolist() if "domain" in eval_df.columns else None,
    )

    # Reason breakdown & incorrect automatic decisions by confidence range
    reasons: Counter = Counter()
    incorrect_auto_by_conf: Counter = Counter()
    incorrect_auto_pairs: Counter = Counter()
    for i in range(len(eval_df)):
        pred_name = ACTIVITY_CLASSES[int(y_pred[i])]
        true_name = ACTIVITY_CLASSES[int(y_ev[i])]
        dec = decide_activity_status(
            predicted_activity=pred_name,
            probabilities=y_proba[i],
            confidence_threshold=CONF_THRESHOLD,
        )
        reasons[dec.decision_reason] += 1
        if dec.decision_status == "automatic" and dec.final_activity != true_name:
            incorrect_auto_by_conf[_conf_bucket_auto(dec.confidence)] += 1
            incorrect_auto_pairs[f"{true_name} -> {dec.final_activity}"] += 1

    # Old unaligned review_rate (max_prob < 0.60 over ALL rows) for honest before/after comparison
    max_probs = np.max(y_proba, axis=1)
    old_unaligned_review_rate = round(float(1.0 - np.mean(max_probs >= CONF_THRESHOLD)), 4)
    old_high_mask = max_probs >= CONF_THRESHOLD
    old_high_conf_acc = (
        round(float(np.mean(y_pred[old_high_mask] == y_ev[old_high_mask])), 4)
        if np.any(old_high_mask)
        else None
    )
    old_hc_incorrect = int(np.sum((y_pred != y_ev) & old_high_mask))

    return {
        "classification_metrics": {
            "accuracy": aligned["accuracy"],
            "macro_f1": aligned["macro_f1"],
            "weighted_f1": aligned["weighted_f1"],
            "per_class": aligned["per_class"],
            "confusion_matrix": aligned["confusion_matrix"],
            "labels": aligned["labels"],
        },
        "decision_metrics": {
            **aligned["decision_metrics"],
            "decision_reason_counts": dict(reasons),
            "incorrect_automatic_by_confidence_range": dict(sorted(incorrect_auto_by_conf.items())),
            "incorrect_automatic_error_pairs": dict(incorrect_auto_pairs.most_common(15)),
        },
        "confidence_metrics": {
            "log_loss": aligned["log_loss"],
            "brier_score": aligned["brier_score"],
            "ece": aligned["ece"],
            "confidence_distribution": {
                "min": round(float(np.min(max_probs)), 4),
                "p10": round(float(np.percentile(max_probs, 10)), 4),
                "p25": round(float(np.percentile(max_probs, 25)), 4),
                "median": round(float(np.median(max_probs)), 4),
                "p75": round(float(np.percentile(max_probs, 75)), 4),
                "p90": round(float(np.percentile(max_probs, 90)), 4),
                "max": round(float(np.max(max_probs)), 4),
                "mean": round(float(np.mean(max_probs)), 4),
            },
            "calibration_bins": _calibration_bins(y_ev, y_proba, n_bins=10),
        },
        "old_unaligned_comparison": {
            "old_review_rate_all_rows_lt_060": old_unaligned_review_rate,
            "old_high_conf_accuracy_all_rows_ge_060": old_high_conf_acc,
            "old_high_conf_incorrect_all_rows_ge_060": old_hc_incorrect,
            "delta_review_rate_new_minus_old": round(
                aligned["decision_metrics"]["review_rate"] - old_unaligned_review_rate, 4
            ),
            "delta_high_conf_incorrect_new_minus_old": (
                aligned["decision_metrics"]["high_conf_incorrect_automatic"] - old_hc_incorrect
            ),
        },
    }


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    sha_before = _sha256(V1_PIPELINE_PATH)
    active_before = ACTIVE_JSON_PATH.read_text(encoding="utf-8")
    assert sha_before == EXPECTED_V1_SHA256, f"Unexpected v1 hash: {sha_before}"

    full_df = pd.read_parquet(PROCESSED_DIR / "bootstrap_activities.parquet")
    train_df = pd.read_parquet(SPLITS_DIR / "bootstrap_train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "bootstrap_val.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "bootstrap_test.parquet")
    ua_tr, ua_ho = unseen_app_split(full_df, HOLDOUT_APPS)

    splits = {
        "validation": (train_df, val_df),
        "session_grouped_test": (train_df, test_df),
        "unseen_app_holdout": (ua_tr, ua_ho),
    }

    output_splits: dict[str, Any] = {}
    for sname, (tr_d, ev_d) in splits.items():
        base_res = _evaluate_config(tr_d, ev_d, remove_domain_text=False)
        exp_res = _evaluate_config(tr_d, ev_d, remove_domain_text=True)
        output_splits[sname] = {
            "train_rows": int(len(tr_d)),
            "eval_rows": int(len(ev_d)),
            "exp3_baseline": base_res,
            "exp_domain_text_removed_v1": exp_res,
        }

    sha_after = _sha256(V1_PIPELINE_PATH)
    active_after = ACTIVE_JSON_PATH.read_text(encoding="utf-8")
    assert sha_after == sha_before == EXPECTED_V1_SHA256
    assert active_after == active_before

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "shared_contract": "backend.policy.decision_engine.decide_activity_status",
        "confidence_threshold": CONF_THRESHOLD,
        "retrain_explanation": (
            "In-memory deterministic refit with identical LogReg(C=3.0, class_weight='balanced', "
            "max_iter=1000, random_state=42) was used because exp_domain_text_removed_v1 and the "
            "unseen-app holdout model were never saved as disk artifacts. desktop_general_v1 was "
            "NOT overwritten and no candidate model was saved or promoted."
        ),
        "integrity_verification": {
            "v1_sha256_before": sha_before,
            "v1_sha256_after": sha_after,
            "v1_sha256_unchanged": True,
            "active_json_unchanged": True,
            "promoted_or_deployed": False,
        },
        "splits": output_splits,
    }

    out_path = EVAL_DIR / "review_decision_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {out_path} ({out_path.stat().st_size} bytes)")
    for sname in ["validation", "session_grouped_test", "unseen_app_holdout"]:
        print(f"\n=== {sname} ===")
        for cfg in ["exp3_baseline", "exp_domain_text_removed_v1"]:
            r = output_splits[sname][cfg]
            cm = r["classification_metrics"]
            dm = r["decision_metrics"]
            old = r["old_unaligned_comparison"]
            print(
                f"  {cfg:26s} | acc={cm['accuracy']:.4f} mf1={cm['macro_f1']:.4f} "
                f"| auto_cov={dm['automatic_coverage']:.4f} rev={dm['review_rate']:.4f} (old={old['old_review_rate_all_rows_lt_060']:.4f}) "
                f"| excl={dm['excluded_count']} unc={dm['uncertain_or_mixed_predicted_count']} "
                f"| auto_acc={dm['automatic_accuracy']} auto_err={dm['high_conf_incorrect_automatic']} (old={old['old_high_conf_incorrect_all_rows_ge_060']}) "
                f"| rev_prec={dm['review_precision']}"
            )
            print(f"     reasons={dm['decision_reason_counts']} auto_err_bins={dm['incorrect_automatic_by_confidence_range']}")


if __name__ == "__main__":
    main()
