"""
Controlled Single-Variable Experiment: exp_domain_text_removed_v1

Objective:
  Test whether removing ONLY raw `domain` text (`domain: <domain>`) from the
  TF-IDF text document — while keeping `url_path`, `window_title`, `page_title`,
  `domain_category`, `app_category`, `prev_app_category`, `duration_log`,
  `hour_sin`, and `hour_cos` 100% unchanged — improves unseen-app
  generalization and confidence calibration.

Strict non-destructive guarantees:
  - Does NOT modify backend/ml/features.py, backend/ml/train.py, or any existing model.
  - Does NOT overwrite models/general/desktop_general_v1/ or models/general/active.json.
  - Does NOT overwrite any existing file in evaluation/.
  - Does NOT promote or deploy any model.
  - Writes ONLY evaluation/exp_domain_text_removed_v1.json.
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
from backend.ml.evaluate import ALL_LABELS, ALL_NAMES, compute_metrics
from backend.ml.features import (
    CATEGORICAL_COLS,
    FORBIDDEN_FEATURE_COLUMNS,
    NUMERIC_COLS,
    build_feature_dataframe,
    build_preprocessor,
    build_text_document,
)
from backend.ml.splits import unseen_app_split

SPLITS_DIR = ROOT / "data" / "splits"
PROCESSED_DIR = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "evaluation"
V1_PIPELINE_PATH = ROOT / "models" / "general" / "desktop_general_v1" / "pipeline.joblib"
ACTIVE_JSON_PATH = ROOT / "models" / "general" / "active.json"
EXPECTED_V1_SHA256 = "af3fe5864c2d9b24cce0b66dbfce658468c6ca55a793b63a6e9b7595bdad8c09"

EXPERIMENT_ID = "exp_domain_text_removed_v1"
HOLDOUT_APPS = ["Cursor.exe", "Obsidian.exe", "brave.exe"]
RANDOM_STATE = 42
CONF_THRESHOLD = 0.60
LOGREG_PARAMS = {
    "C": 3.0,
    "class_weight": "balanced",
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_text_without_domain(row: dict[str, Any] | pd.Series) -> str:
    """Identical to backend.ml.features.build_text_document except raw `domain:` part is omitted."""
    parts = [
        f"window: {row.get('window_title') or ''}",
        # Intentionally removed ONLY raw domain text:
        # f"domain: {row.get('domain') or ''}",
        f"page: {row.get('page_title') or ''}",
        f"path: {str(row.get('url_path') or '').replace('/', ' ')}",
    ]
    return " ".join(p.strip() for p in parts if p).lower()


def build_feature_df_no_domain_text(df: pd.DataFrame) -> pd.DataFrame:
    """Exact clone of build_feature_dataframe with only `domain:` removed from `text`."""
    base = build_feature_dataframe(df)
    out = base.copy()
    out["text"] = [build_text_without_domain(row) for _, row in df.iterrows()]
    return out


def verify_single_feature_diff(df: pd.DataFrame, split_name: str) -> dict[str, Any]:
    """Assert programmatically that ONLY raw `domain:` text differs between baseline and experiment."""
    X_base = build_feature_dataframe(df)
    X_exp = build_feature_df_no_domain_text(df)

    assert list(X_base.columns) == list(X_exp.columns), "Column mismatch!"
    assert "domain_category" in X_exp.columns, "domain_category missing!"
    for col in CATEGORICAL_COLS + NUMERIC_COLS:
        pd.testing.assert_series_equal(X_base[col], X_exp[col], check_exact=True)

    changed_rows = 0
    rows_with_nonempty_domain = 0
    for i in range(len(df)):
        row = df.iloc[i]
        dom_val = str(row.get("domain") or "").strip().lower()
        if dom_val:
            rows_with_nonempty_domain += 1
        expected_base = (
            f"window: {row.get('window_title') or ''}".strip()
            + " "
            + f"domain: {row.get('domain') or ''}".strip()
            + " "
            + f"page: {row.get('page_title') or ''}".strip()
            + " "
            + f"path: {str(row.get('url_path') or '').replace('/', ' ')}".strip()
        ).lower()
        expected_exp = (
            f"window: {row.get('window_title') or ''}".strip()
            + " "
            + f"page: {row.get('page_title') or ''}".strip()
            + " "
            + f"path: {str(row.get('url_path') or '').replace('/', ' ')}".strip()
        ).lower()
        assert X_base.iloc[i]["text"] == expected_base, f"Base text mismatch at {split_name}[{i}]"
        assert X_exp.iloc[i]["text"] == expected_exp, f"Exp text mismatch at {split_name}[{i}]"
        if X_base.iloc[i]["text"] != X_exp.iloc[i]["text"]:
            changed_rows += 1

    # Confirm url_path is strictly retained in both
    path_present_rows = int((df["url_path"].fillna("").astype(str).str.strip() != "").sum())
    dom_cat_unique = sorted(X_exp["domain_category"].unique().tolist())

    return {
        "split": split_name,
        "rows": int(len(df)),
        "columns_identical": True,
        "structured_columns_bit_identical": CATEGORICAL_COLS + NUMERIC_COLS,
        "domain_category_present": True,
        "domain_category_unique_values": dom_cat_unique,
        "rows_with_nonempty_domain": rows_with_nonempty_domain,
        "rows_with_nonempty_url_path_retained": path_present_rows,
        "rows_where_text_changed": changed_rows,
        "only_raw_domain_segment_removed": True,
    }


def _fresh_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "prep",
                build_preprocessor(
                    include_structured=True,
                    text_mode="word_char",
                    word_ngrams=(1, 2),
                    char_ngrams=(3, 4),
                    min_df=2,
                    max_df=0.95,
                ),
            ),
            ("clf", LogisticRegression(**LOGREG_PARAMS)),
        ]
    )


def _calibration_bins(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    confs = np.max(y_proba, axis=1)
    preds = np.argmax(y_proba, axis=1)
    accs = (preds == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_c = float(np.mean(confs[mask]))
        mean_a = float(np.mean(accs[mask]))
        bins.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_confidence": round(mean_c, 4),
                "empirical_accuracy": round(mean_a, 4),
                "abs_gap": round(abs(mean_a - mean_c), 4),
            }
        )
    return bins


def _high_conf_error_stats(
    eval_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = CONF_THRESHOLD,
) -> dict[str, Any]:
    confs = np.max(y_proba, axis=1)
    wrong = y_true != y_pred
    high = confs >= threshold
    high_wrong = wrong & high
    low_wrong = wrong & (~high)

    by_app_total: Counter = Counter()
    by_app_errors: Counter = Counter()
    by_app_hc_errors: Counter = Counter()
    hc_pairs: Counter = Counter()
    for i in range(len(eval_df)):
        app = str(eval_df.iloc[i].get("process_name") or "Unknown")
        by_app_total[app] += 1
        if wrong[i]:
            by_app_errors[app] += 1
        if high_wrong[i]:
            by_app_hc_errors[app] += 1
            hc_pairs[f"{ACTIVITY_CLASSES[int(y_true[i])]} -> {ACTIVITY_CLASSES[int(y_pred[i])]}"] += 1

    return {
        "total_rows": int(len(eval_df)),
        "total_errors": int(np.sum(wrong)),
        "high_conf_count": int(np.sum(high)),
        "high_conf_correct": int(np.sum((~wrong) & high)),
        "high_conf_incorrect": int(np.sum(high_wrong)),
        "low_conf_incorrect_caught": int(np.sum(low_wrong)),
        "high_conf_incorrect_rate_of_all_rows": round(float(np.mean(high_wrong)), 4),
        "high_conf_incorrect_rate_of_errors": round(float(np.sum(high_wrong) / max(1, int(np.sum(wrong)))), 4),
        "mean_confidence_on_correct": round(float(np.mean(confs[~wrong])), 4) if np.any(~wrong) else None,
        "mean_confidence_on_errors": round(float(np.mean(confs[wrong])), 4) if np.any(wrong) else None,
        "by_app": {
            app: {
                "total": int(by_app_total[app]),
                "errors": int(by_app_errors[app]),
                "accuracy": round(1.0 - (by_app_errors[app] / max(1, by_app_total[app])), 4),
                "high_conf_incorrect": int(by_app_hc_errors[app]),
            }
            for app in sorted(by_app_total.keys())
        },
        "top_high_conf_error_pairs": dict(hc_pairs.most_common(15)),
        "calibration_bins": _calibration_bins(y_true, y_proba),
    }


def fit_and_evaluate(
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

    # Confirm fitted OneHotEncoder actually contains domain_category
    ohe = pipe.named_steps["prep"].named_transformers_["cat"]
    cat_names = list(ohe.feature_names_in_)
    assert "domain_category" in cat_names, "Fitted OHE missing domain_category!"

    # Count text vocabulary sizes
    text_union = pipe.named_steps["prep"].named_transformers_["text"]
    vocab_word = len(text_union.transformer_list[0][1].vocabulary_)
    vocab_char = len(text_union.transformer_list[1][1].vocabulary_)

    metrics = compute_metrics(y_ev, y_pred, y_proba, confidence_threshold=CONF_THRESHOLD)
    diagnostics = _high_conf_error_stats(eval_df, y_ev, y_pred, y_proba, threshold=CONF_THRESHOLD)

    return {
        "metrics": metrics,
        "diagnostics": diagnostics,
        "fitted_feature_metadata": {
            "categorical_features_in": cat_names,
            "domain_category_n_categories": int(len(ohe.categories_[cat_names.index("domain_category")])),
            "numeric_features_in": list(pipe.named_steps["prep"].named_transformers_["num"].feature_names_in_),
            "tfidf_word_vocab_size": vocab_word,
            "tfidf_char_vocab_size": vocab_char,
            "total_matrix_features": int(pipe.named_steps["prep"].transform(X_tr[:1]).shape[1]),
        },
        "_y_true": y_ev,
        "_y_pred": y_pred,
        "_y_proba": y_proba,
    }


def _strip_internal(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def _delta_summary(base_m: dict[str, Any], exp_m: dict[str, Any], base_d: dict[str, Any], exp_d: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "log_loss",
        "brier_score",
        "ece",
        "review_rate",
        "high_conf_accuracy",
    ]
    deltas = {}
    for k in keys:
        bv, ev = base_m.get(k), exp_m.get(k)
        deltas[k] = round(ev - bv, 4) if (bv is not None and ev is not None) else None
    deltas["total_errors"] = exp_d["total_errors"] - base_d["total_errors"]
    deltas["high_conf_incorrect"] = exp_d["high_conf_incorrect"] - base_d["high_conf_incorrect"]
    deltas["low_conf_incorrect_caught"] = exp_d["low_conf_incorrect_caught"] - base_d["low_conf_incorrect_caught"]

    per_class_f1_delta = {}
    for cls_name in ALL_NAMES:
        bf1 = base_m["per_class"][cls_name]["f1"]
        ef1 = exp_m["per_class"][cls_name]["f1"]
        sup = exp_m["per_class"][cls_name]["support"]
        per_class_f1_delta[cls_name] = {
            "support": sup,
            "baseline_f1": bf1,
            "experiment_f1": ef1,
            "delta_f1": round(ef1 - bf1, 4),
            "baseline_precision": base_m["per_class"][cls_name]["precision"],
            "experiment_precision": exp_m["per_class"][cls_name]["precision"],
            "baseline_recall": base_m["per_class"][cls_name]["recall"],
            "experiment_recall": exp_m["per_class"][cls_name]["recall"],
        }
    return {"metric_deltas_exp_minus_base": deltas, "per_class_comparison": per_class_f1_delta}


def _row_level_flips(eval_df: pd.DataFrame, base_res: dict[str, Any], exp_res: dict[str, Any]) -> dict[str, Any]:
    yt = base_res["_y_true"]
    bp = base_res["_y_pred"]
    ep = exp_res["_y_pred"]
    b_conf = np.max(base_res["_y_proba"], axis=1)
    e_conf = np.max(exp_res["_y_proba"], axis=1)

    fixed = []
    regressed = []
    for i in range(len(eval_df)):
        b_ok = bool(bp[i] == yt[i])
        e_ok = bool(ep[i] == yt[i])
        if (not b_ok) and e_ok:
            fixed.append(
                {
                    "sample_id": str(eval_df.iloc[i]["sample_id"]),
                    "app": str(eval_df.iloc[i]["process_name"]),
                    "domain": eval_df.iloc[i]["domain"],
                    "true": ACTIVITY_CLASSES[int(yt[i])],
                    "base_pred": ACTIVITY_CLASSES[int(bp[i])],
                    "base_conf": round(float(b_conf[i]), 4),
                    "exp_conf": round(float(e_conf[i]), 4),
                }
            )
        elif b_ok and (not e_ok):
            regressed.append(
                {
                    "sample_id": str(eval_df.iloc[i]["sample_id"]),
                    "app": str(eval_df.iloc[i]["process_name"]),
                    "domain": eval_df.iloc[i]["domain"],
                    "true": ACTIVITY_CLASSES[int(yt[i])],
                    "exp_pred": ACTIVITY_CLASSES[int(ep[i])],
                    "base_conf": round(float(b_conf[i]), 4),
                    "exp_conf": round(float(e_conf[i]), 4),
                }
            )
    return {
        "fixed_count": len(fixed),
        "regressed_count": len(regressed),
        "net_accuracy_gain_rows": len(fixed) - len(regressed),
        "fixed_samples": fixed,
        "regressed_samples": regressed,
    }


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / f"{EXPERIMENT_ID}.json"
    assert not out_path.exists(), f"Refusing to overwrite existing output: {out_path}"

    # 0. Pre-flight integrity check
    sha_before = _sha256(V1_PIPELINE_PATH)
    active_before = ACTIVE_JSON_PATH.read_text(encoding="utf-8")
    assert sha_before == EXPECTED_V1_SHA256, f"Unexpected v1 SHA256 before run: {sha_before}"

    # 1. Load exact same datasets & splits
    full_df = pd.read_parquet(PROCESSED_DIR / "bootstrap_activities.parquet")
    train_df = pd.read_parquet(SPLITS_DIR / "bootstrap_train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "bootstrap_val.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "bootstrap_test.parquet")
    ua_tr, ua_ho = unseen_app_split(full_df, HOLDOUT_APPS)

    # 2. Verify exact single-variable feature diff on every split
    diff_checks = [
        verify_single_feature_diff(train_df, "train"),
        verify_single_feature_diff(val_df, "val"),
        verify_single_feature_diff(test_df, "session_grouped_test"),
        verify_single_feature_diff(ua_tr, "unseen_app_train"),
        verify_single_feature_diff(ua_ho, "unseen_app_holdout"),
    ]

    # 3. Also load historical Phase D feature_ablation.json for transparent discrepancy note
    hist_ablation = json.loads((EVAL_DIR / "feature_ablation.json").read_text(encoding="utf-8"))
    hist_exp3 = next(r for r in hist_ablation["experiments"] if r["experiment"] == "exp3_text_plus_structured")
    hist_phase_d_remove_domain = next(
        r for r in hist_ablation["experiments"] if r["experiment"] == "ablate_remove_domain_text"
    )

    # 4. Run Baseline (exp3 exact clone of backend.ml.features) & Experiment (only domain: text removed)
    splits = {
        "validation": (train_df, val_df),
        "session_grouped_test": (train_df, test_df),
        "unseen_app_holdout": (ua_tr, ua_ho),
    }

    results: dict[str, Any] = {}
    for split_name, (tr_d, ev_d) in splits.items():
        base_r = fit_and_evaluate(tr_d, ev_d, remove_domain_text=False)
        exp_r = fit_and_evaluate(tr_d, ev_d, remove_domain_text=True)
        results[split_name] = {
            "train_rows": int(len(tr_d)),
            "eval_rows": int(len(ev_d)),
            "baseline_exp3_exact_v1": _strip_internal(base_r),
            "experiment_domain_text_removed_v1": _strip_internal(exp_r),
            "comparison": _delta_summary(
                base_r["metrics"], exp_r["metrics"], base_r["diagnostics"], exp_r["diagnostics"]
            ),
            "row_level_flips": _row_level_flips(ev_d, base_r, exp_r),
        }

    # 5. Post-run integrity check
    sha_after = _sha256(V1_PIPELINE_PATH)
    active_after = ACTIVE_JSON_PATH.read_text(encoding="utf-8")
    assert sha_after == sha_before == EXPECTED_V1_SHA256, "v1 pipeline hash changed!"
    assert active_after == active_before, "active.json changed!"

    payload = {
        "experiment_id": EXPERIMENT_ID,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "promoted_or_deployed": False,
        "model_saved": False,
        "objective": "Remove ONLY raw `domain` text token (`domain: <domain>`) from TF-IDF text document while retaining `domain_category`, `url_path`, `window_title`, `page_title`, and all other features unchanged.",
        "important_clarification_vs_phase_d_audit": (
            "In scripts/run_generalization_audit.py (Phase D), `ablate_remove_domain_text` toggled "
            "`use_domain=False` which removed BOTH `domain:` AND `path:` (`url_path`) from text, and "
            "ordered text segments as `window, page, domain, path`. This experiment strictly follows "
            "backend/ml/features.py (`window, domain, page, path`) and removes ONLY the raw `domain:` segment, "
            "keeping `url_path` (`path:`) intact."
        ),
        "configuration": {
            "dataset_provenance": "synthetic_bootstrap_v1",
            "splits": {
                "train": "data/splits/bootstrap_train.parquet",
                "validation": "data/splits/bootstrap_val.parquet",
                "session_grouped_test": "data/splits/bootstrap_test.parquet",
                "unseen_app_holdout_apps": HOLDOUT_APPS,
            },
            "classifier": "LogisticRegression",
            "hyperparameters": LOGREG_PARAMS,
            "tfidf": {
                "text_mode": "word_char",
                "word_ngrams": [1, 2],
                "char_ngrams": [3, 4],
                "min_df": 2,
                "max_df": 0.95,
                "sublinear_tf": True,
                "lowercase": True,
            },
            "categorical_features": CATEGORICAL_COLS,
            "numeric_features": NUMERIC_COLS,
            "forbidden_columns_excluded": sorted(FORBIDDEN_FEATURE_COLUMNS),
            "confidence_threshold": CONF_THRESHOLD,
            "random_state": RANDOM_STATE,
        },
        "feature_diff_verification": diff_checks,
        "integrity_verification": {
            "v1_pipeline_path": str(V1_PIPELINE_PATH),
            "v1_sha256_before": sha_before,
            "v1_sha256_after": sha_after,
            "v1_sha256_unchanged": sha_before == sha_after == EXPECTED_V1_SHA256,
            "active_json_unchanged": active_before == active_after,
        },
        "historical_phase_d_reference": {
            "note": "Read-only reference from evaluation/feature_ablation.json (where `ablate_remove_domain_text` removed BOTH domain AND url_path).",
            "exp3_text_plus_structured": hist_exp3,
            "ablate_remove_domain_and_path_text": hist_phase_d_remove_domain,
        },
        "splits": results,
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {out_path} ({out_path.stat().st_size} bytes)")
    print(f"     v1 SHA256 unchanged: {payload['integrity_verification']['v1_sha256_unchanged']} ({sha_after})")

    for sname in ["validation", "session_grouped_test", "unseen_app_holdout"]:
        sr = results[sname]
        bm = sr["baseline_exp3_exact_v1"]["metrics"]
        em = sr["experiment_domain_text_removed_v1"]["metrics"]
        bd = sr["baseline_exp3_exact_v1"]["diagnostics"]
        ed = sr["experiment_domain_text_removed_v1"]["diagnostics"]
        print(f"\n=== {sname} (n={sr['eval_rows']}) ===")
        print(f"  BASE exp3 : acc={bm['accuracy']:.4f} mf1={bm['macro_f1']:.4f} wf1={bm['weighted_f1']:.4f} ll={bm['log_loss']:.4f} brier={bm['brier_score']:.4f} ece={bm['ece']:.4f} rev={bm['review_rate']:.4f} hca={bm['high_conf_accuracy']} hc_err={bd['high_conf_incorrect']}/{bd['total_errors']}")
        print(f"  EXP  -dom : acc={em['accuracy']:.4f} mf1={em['macro_f1']:.4f} wf1={em['weighted_f1']:.4f} ll={em['log_loss']:.4f} brier={em['brier_score']:.4f} ece={em['ece']:.4f} rev={em['review_rate']:.4f} hca={em['high_conf_accuracy']} hc_err={ed['high_conf_incorrect']}/{ed['total_errors']}")
        print(f"  FLIPS     : fixed={sr['row_level_flips']['fixed_count']} regressed={sr['row_level_flips']['regressed_count']}")


if __name__ == "__main__":
    main()
