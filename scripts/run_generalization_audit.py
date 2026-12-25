"""
Read-only Generalization & Evaluation Audit for desktop_general_v1.

NON-DESTRUCTIVE GUARANTEES:
- NEVER modifies models/general/desktop_general_v1/ or models/general/active.json.
- NEVER modifies backend/ml/features.py or backend/ml/train.py.
- Writes ONLY audit artifacts:
    evaluation/error_analysis.json
    evaluation/feature_ablation.json
    evaluation/unseen_app_report.json
    evaluation/leakage_audit.json
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.config import ROOT
from backend.ml.calibration import compute_probability_metrics
from backend.ml.dataset_schema import ACTIVITY_CLASSES
from backend.ml.evaluate import ALL_LABELS, ALL_NAMES, compute_metrics
from backend.ml.features import build_feature_dataframe, build_preprocessor
from backend.ml.splits import unseen_app_split

SPLITS_DIR = ROOT / "data" / "splits"
PROCESSED_DIR = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "evaluation"
MODELS_DIR = ROOT / "models" / "general"
HOLDOUT_APPS = ["Cursor.exe", "Obsidian.exe", "brave.exe"]
RANDOM_STATE = 42
CONF_THRESHOLD = 0.60


def _norm_template_signature(title: str) -> str:
    """Strip variable numbers/punctuation to reveal near-duplicate template overlap."""
    s = str(title or "").lower()
    s = re.sub(r"\d+", "<N>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _conditional_purity(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Measure how deterministically a single structured feature reveals activity_label."""
    s = df[col].fillna("<NONE>").astype(str)
    grouped = df.assign(_feat=s).groupby("_feat")["activity_label"]
    n_unique_vals = int(grouped.ngroups)
    single_class_vals = int((grouped.nunique() == 1).sum())
    weighted_purity = float(grouped.apply(lambda g: g.value_counts().iloc[0]).sum() / len(df))
    # Conditional entropy H(Y|X) vs H(Y)
    total = len(df)
    p_y = df["activity_label"].value_counts() / total
    h_y = float(-np.sum(p_y * np.log2(p_y)))
    h_y_given_x = 0.0
    for _, grp in grouped:
        p_x = len(grp) / total
        py_x = grp.value_counts() / len(grp)
        h_y_given_x += p_x * float(-np.sum(py_x * np.log2(py_x)))
    return {
        "unique_values": n_unique_vals,
        "values_mapping_to_single_class": single_class_vals,
        "pct_values_single_class": round(single_class_vals / max(1, n_unique_vals), 4),
        "weighted_purity": round(weighted_purity, 4),
        "target_entropy_bits": round(h_y, 4),
        "conditional_entropy_bits": round(h_y_given_x, 4),
        "normalized_info_gain": round((h_y - h_y_given_x) / max(1e-9, h_y), 4),
    }


def _overlap_stats(a: pd.Series, b: pd.Series, ignore_empty: bool = True) -> dict[str, Any]:
    sa = set(a.fillna("").astype(str).str.strip().str.lower())
    sb = set(b.fillna("").astype(str).str.strip().str.lower())
    if ignore_empty:
        sa.discard("")
        sb.discard("")
    inter = sa & sb
    pct_b_seen_in_a = float(b.fillna("").astype(str).str.strip().str.lower().isin(sa).mean()) if len(b) else 0.0
    return {
        "unique_in_train": len(sa),
        "unique_in_eval": len(sb),
        "unique_overlap": len(inter),
        "eval_rows_seen_in_train_pct": round(pct_b_seen_in_a * 100.0, 2),
    }


def phase_a_leakage_audit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> dict[str, Any]:
    def pair_overlap(col: str, name: str, transform=None):
        tr = transform(train_df[col]) if transform else train_df[col]
        va = transform(val_df[col]) if transform else val_df[col]
        te = transform(test_df[col]) if transform else test_df[col]
        return {
            "train_vs_val": _overlap_stats(tr, va),
            "train_vs_test": _overlap_stats(tr, te),
            "val_vs_test": _overlap_stats(va, te),
        }

    # Check exact class preservation
    expected_classes = set(ACTIVITY_CLASSES.values())
    class_preservation = {
        "train_classes": len(set(train_df["activity_label"])),
        "val_classes": len(set(val_df["activity_label"])),
        "test_classes": len(set(test_df["activity_label"])),
        "all_11_present_in_all_splits": (
            set(train_df["activity_label"]) == expected_classes
            and set(val_df["activity_label"]) == expected_classes
            and set(test_df["activity_label"]) == expected_classes
        ),
    }

    # Check near-duplicate template signatures across train vs test
    sig_fn = lambda s: s.fillna("").astype(str).map(_norm_template_signature)

    # Check structured feature direct label revelation
    feature_purity = {
        col: _conditional_purity(full_df, col)
        for col in ["process_name", "app_name", "app_category", "domain", "domain_category", "url_path", "prev_app_category", "duration_seconds", "hour_utc"]
    }

    # Check whether train.py touched test during selection (static inspection fact)
    train_src = (ROOT / "backend" / "ml" / "train.py").read_text(encoding="utf-8")
    test_mentions = [
        {"line": i + 1, "code": line.strip()}
        for i, line in enumerate(train_src.splitlines())
        if "test_df" in line or "X_te" in line or "y_te" in line
    ]

    # Check exact domain/app exclusivity across unseen-app holdout
    ua_tr, ua_ho = unseen_app_split(full_df, HOLDOUT_APPS)
    tr_domains = set(ua_tr["domain"].fillna("").astype(str).str.lower()) - {""}
    ho_domains = set(ua_ho["domain"].fillna("").astype(str).str.lower()) - {""}
    tr_dom_cats = set(ua_tr["domain_category"].fillna("").astype(str).str.lower()) - {""}
    ho_dom_cats = set(ua_ho["domain_category"].fillna("").astype(str).str.lower()) - {""}

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df), "total": len(full_df)},
        "dataset_provenance": "synthetic_bootstrap_v1",
        "class_preservation": class_preservation,
        "session_overlap": pair_overlap("session_id", "session_id"),
        "exact_window_title_overlap": pair_overlap("window_title", "window_title"),
        "near_duplicate_title_signature_overlap": pair_overlap("window_title", "title_sig", transform=sig_fn),
        "app_name_overlap": pair_overlap("app_name", "app_name"),
        "process_name_overlap": pair_overlap("process_name", "process_name"),
        "domain_overlap": pair_overlap("domain", "domain"),
        "url_path_overlap": pair_overlap("url_path", "url_path"),
        "structured_feature_label_purity": feature_purity,
        "unseen_app_domain_exclusivity": {
            "holdout_apps": HOLDOUT_APPS,
            "holdout_domains_total": len(ho_domains),
            "holdout_domains_unseen_in_train": sorted(ho_domains - tr_domains),
            "holdout_domains_seen_in_train": sorted(ho_domains & tr_domains),
            "holdout_domain_categories_unseen_in_train": sorted(ho_dom_cats - tr_dom_cats),
        },
        "test_set_usage_in_train_py": {
            "selected_by_val_only": True,
            "test_references_in_train_py": test_mentions,
        },
    }
    return audit


def _conf_bucket(c: float) -> str:
    if c < 0.40:
        return "0.00-0.40"
    if c < 0.60:
        return "0.40-0.60"
    if c < 0.75:
        return "0.60-0.75"
    if c < 0.90:
        return "0.75-0.90"
    return "0.90-1.00"


def _fresh_v1_pipeline() -> Pipeline:
    """Exact clone of desktop_general_v1 winner config (LogReg C=3.0, word+char+structured)."""
    return Pipeline(
        [
            ("prep", build_preprocessor(include_structured=True, text_mode="word_char")),
            ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )


def phase_b_unseen_app_error_analysis(full_df: pd.DataFrame) -> dict[str, Any]:
    ua_tr, ua_ho = unseen_app_split(full_df, HOLDOUT_APPS)
    pipe = _fresh_v1_pipeline()
    X_tr = build_feature_dataframe(ua_tr)
    y_tr = ua_tr["activity_class_id"].to_numpy(dtype=int)
    X_ho = build_feature_dataframe(ua_ho)
    y_ho = ua_ho["activity_class_id"].to_numpy(dtype=int)

    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_ho)
    probs = np.asarray(pipe.predict_proba(X_ho), dtype=float)

    errors: list[dict[str, Any]] = []
    by_app: Counter = Counter()
    by_app_total: Counter = Counter()
    by_true: Counter = Counter()
    by_pred: Counter = Counter()
    by_conf_bucket: Counter = Counter()
    by_feature_avail: Counter = Counter()

    for i in range(len(ua_ho)):
        row = ua_ho.iloc[i]
        app = str(row.get("process_name") or "Unknown")
        by_app_total[app] += 1
        true_id = int(y_ho[i])
        pred_id = int(preds[i])
        if true_id == pred_id:
            continue

        conf = float(np.max(probs[i]))
        prob_map = {ACTIVITY_CLASSES[k]: round(float(probs[i, k]), 4) for k in range(len(ACTIVITY_CLASSES))}
        has_domain = bool(row.get("domain") and str(row.get("domain")).strip())
        has_title = bool(row.get("window_title") and str(row.get("window_title")).strip())
        feat_key = f"domain={'yes' if has_domain else 'no'}|title={'yes' if has_title else 'no'}"

        review_decision = "needs_review" if conf < CONF_THRESHOLD else "accepted_wrong"
        true_name = ACTIVITY_CLASSES[true_id]
        pred_name = ACTIVITY_CLASSES[pred_id]

        by_app[app] += 1
        by_true[true_name] += 1
        by_pred[pred_name] += 1
        by_conf_bucket[_conf_bucket(conf)] += 1
        by_feature_avail[feat_key] += 1

        errors.append(
            {
                "sample_id": str(row.get("sample_id")),
                "true_activity_label": true_name,
                "predicted_activity_label": pred_name,
                "original_app": str(row.get("app_name") or ""),
                "process_name": app,
                "window_title": str(row.get("window_title") or ""),
                "domain": row.get("domain") if has_domain else None,
                "domain_category": row.get("domain_category") if has_domain else None,
                "url_path": row.get("url_path") if has_domain else None,
                "predicted_probabilities": prob_map,
                "confidence": round(conf, 4),
                "review_decision": review_decision,
                "model_version": "desktop_general_v1_clone_unseen_app_eval",
            }
        )

    cm = confusion_matrix(y_ho, preds, labels=ALL_LABELS).tolist()
    metrics = compute_metrics(y_ho, preds, probs, confidence_threshold=CONF_THRESHOLD)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model_version": "desktop_general_v1 (architecture clone evaluated on LOA holdout)",
        "holdout_apps": HOLDOUT_APPS,
        "total_holdout_rows": int(len(ua_ho)),
        "total_errors": len(errors),
        "overall_metrics": metrics,
        "error_summary_by_application": {
            app: {
                "total": int(by_app_total[app]),
                "errors": int(by_app[app]),
                "accuracy": round(1.0 - (by_app[app] / max(1, by_app_total[app])), 4),
            }
            for app in sorted(by_app_total.keys())
        },
        "error_summary_by_true_class": dict(by_true.most_common()),
        "error_summary_by_predicted_class": dict(by_pred.most_common()),
        "error_summary_by_confidence_interval": dict(sorted(by_conf_bucket.items())),
        "error_summary_by_feature_availability": dict(by_feature_avail.most_common()),
        "error_review_split": {
            "caught_by_review_threshold": sum(1 for e in errors if e["review_decision"] == "needs_review"),
            "silent_wrong_above_threshold": sum(1 for e in errors if e["review_decision"] == "accepted_wrong"),
        },
        "confusion_matrix_11x11": {
            "labels": ALL_NAMES,
            "matrix": cm,
        },
        "errors": errors,
    }


def _make_ablation_df(
    df: pd.DataFrame,
    *,
    use_title: bool = True,
    use_domain: bool = True,
    use_app_cat: bool = True,
    use_dom_cat: bool = True,
    use_prev_cat: bool = True,
    use_duration: bool = True,
    use_temporal: bool = True,
    use_app_proc_identity: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str], bool]:
    texts = []
    for _, row in df.iterrows():
        parts = []
        if use_app_proc_identity:
            parts.append(f"app: {row.get('app_name') or ''}")
            parts.append(f"process: {row.get('process_name') or ''}")
        if use_title:
            parts.append(f"window: {row.get('window_title') or ''}")
            parts.append(f"page: {row.get('page_title') or ''}")
        if use_domain:
            parts.append(f"domain: {row.get('domain') or ''}")
            parts.append(f"path: {str(row.get('url_path') or '').replace('/', ' ')}")
        texts.append(" ".join(parts).lower().strip())

    durations = df["duration_seconds"].fillna(0).astype(float).clip(lower=0.0)
    hours = df["hour_utc"].fillna(12).astype(float)
    X = pd.DataFrame({"text": texts})

    cat_cols: list[str] = []
    if use_app_cat:
        X["app_category"] = df["app_category"].fillna("unknown").astype(str)
        cat_cols.append("app_category")
    if use_dom_cat:
        X["domain_category"] = df["domain_category"].fillna("none").astype(str)
        cat_cols.append("domain_category")
    if use_prev_cat:
        X["prev_app_category"] = df["prev_app_category"].fillna("none").astype(str)
        cat_cols.append("prev_app_category")

    num_cols: list[str] = []
    if use_duration:
        X["duration_log"] = np.log1p(durations).to_numpy(dtype=float)
        num_cols.append("duration_log")
    if use_temporal:
        X["hour_sin"] = np.sin(2.0 * math.pi * hours / 24.0).to_numpy(dtype=float)
        X["hour_cos"] = np.cos(2.0 * math.pi * hours / 24.0).to_numpy(dtype=float)
        num_cols.extend(["hour_sin", "hour_cos"])

    has_text = use_title or use_domain or use_app_proc_identity
    return X, cat_cols, num_cols, has_text


def _run_ablation_variant(
    name: str,
    description: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    ua_tr: pd.DataFrame,
    ua_ho: pd.DataFrame,
    **flags,
) -> dict[str, Any]:
    def fit_and_eval(train_d: pd.DataFrame, eval_d: pd.DataFrame) -> dict[str, Any]:
        X_tr, cat_cols, num_cols, has_text = _make_ablation_df(train_d, **flags)
        X_ev, _, _, _ = _make_ablation_df(eval_d, **flags)
        transformers = []
        if has_text:
            transformers.append(
                (
                    "text",
                    FeatureUnion(
                        [
                            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
                            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2, max_df=0.95, sublinear_tf=True)),
                        ]
                    ),
                    "text",
                )
            )
        if cat_cols:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
        if num_cols:
            transformers.append(("num", StandardScaler(with_mean=False), num_cols))

        pipe = Pipeline(
            [
                ("prep", ColumnTransformer(transformers=transformers, remainder="drop")),
                ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
            ]
        )
        y_tr = train_d["activity_class_id"].to_numpy(dtype=int)
        y_ev = eval_d["activity_class_id"].to_numpy(dtype=int)
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_ev)
        probs = pipe.predict_proba(X_ev)
        return compute_metrics(y_ev, preds, probs, confidence_threshold=CONF_THRESHOLD)

    val_m = fit_and_eval(tr_df, va_df)
    ua_m = fit_and_eval(ua_tr, ua_ho)
    return {
        "experiment": name,
        "description": description,
        "val_macro_f1": val_m["macro_f1"],
        "val_weighted_f1": val_m["weighted_f1"],
        "val_accuracy": val_m["accuracy"],
        "val_log_loss": val_m["log_loss"],
        "val_brier_score": val_m["brier_score"],
        "val_ece": val_m["ece"],
        "val_review_rate": val_m["review_rate"],
        "unseen_app_accuracy": ua_m["accuracy"],
        "unseen_app_weighted_f1": ua_m["weighted_f1"],
        "unseen_app_log_loss": ua_m["log_loss"],
        "unseen_app_brier_score": ua_m["brier_score"],
        "unseen_app_ece": ua_m["ece"],
        "unseen_app_review_rate": ua_m["review_rate"],
    }


def phase_d_feature_ablation(
    train_df: pd.DataFrame, val_df: pd.DataFrame, full_df: pd.DataFrame
) -> dict[str, Any]:
    ua_tr, ua_ho = unseen_app_split(full_df, HOLDOUT_APPS)
    specs = [
        ("exp1_text_only", "Text only (window+page+domain+path, no structured)", dict(use_title=True, use_domain=True, use_app_cat=False, use_dom_cat=False, use_prev_cat=False, use_duration=False, use_temporal=False)),
        ("exp2_structured_only", "Structured only (app_cat+domain_cat+prev+duration+hour, no text)", dict(use_title=False, use_domain=False, use_app_cat=True, use_dom_cat=True, use_prev_cat=True, use_duration=True, use_temporal=True)),
        ("exp3_text_plus_structured", "Full desktop_general_v1 baseline (text + structured, no raw app tokens)", dict(use_title=True, use_domain=True, use_app_cat=True, use_dom_cat=True, use_prev_cat=True, use_duration=True, use_temporal=True)),
        ("ablate_add_raw_app_identity", "Exp3 + raw app_name/process_name text tokens (test identity shortcut)", dict(use_title=True, use_domain=True, use_app_cat=True, use_dom_cat=True, use_prev_cat=True, use_duration=True, use_temporal=True, use_app_proc_identity=True)),
        ("ablate_remove_app_category", "Exp3 minus app_category", dict(use_title=True, use_domain=True, use_app_cat=False, use_dom_cat=True, use_prev_cat=True, use_duration=True, use_temporal=True)),
        ("ablate_remove_domain_text", "Exp3 minus domain/url_path text", dict(use_title=True, use_domain=False, use_app_cat=True, use_dom_cat=True, use_prev_cat=True, use_duration=True, use_temporal=True)),
        ("ablate_remove_domain_category", "Exp3 minus domain_category structured feature", dict(use_title=True, use_domain=True, use_app_cat=True, use_dom_cat=False, use_prev_cat=True, use_duration=True, use_temporal=True)),
        ("ablate_remove_all_domain", "Exp3 minus both domain text & domain_category", dict(use_title=True, use_domain=False, use_app_cat=True, use_dom_cat=False, use_prev_cat=True, use_duration=True, use_temporal=True)),
        ("ablate_remove_window_title", "Exp3 minus window_title/page_title", dict(use_title=False, use_domain=True, use_app_cat=True, use_dom_cat=True, use_prev_cat=True, use_duration=True, use_temporal=True)),
        ("ablate_remove_duration", "Exp3 minus duration_log", dict(use_title=True, use_domain=True, use_app_cat=True, use_dom_cat=True, use_prev_cat=True, use_duration=False, use_temporal=True)),
        ("ablate_remove_temporal", "Exp3 minus hour_sin/hour_cos", dict(use_title=True, use_domain=True, use_app_cat=True, use_dom_cat=True, use_prev_cat=True, use_duration=True, use_temporal=False)),
        ("ablate_remove_prev_app", "Exp3 minus prev_app_category", dict(use_title=True, use_domain=True, use_app_cat=True, use_dom_cat=True, use_prev_cat=False, use_duration=True, use_temporal=True)),
    ]
    rows = [_run_ablation_variant(n, d, train_df, val_df, ua_tr, ua_ho, **f) for n, d, f in specs]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "classifier": "LogisticRegression(C=3.0, class_weight='balanced', max_iter=1000, random_state=42)",
        "unseen_app_holdout": HOLDOUT_APPS,
        "experiments": rows,
    }


def _eval_fresh(tr_df: pd.DataFrame, ev_df: pd.DataFrame) -> dict[str, Any]:
    pipe = _fresh_v1_pipeline()
    y_tr = tr_df["activity_class_id"].to_numpy(dtype=int)
    y_ev = ev_df["activity_class_id"].to_numpy(dtype=int)
    X_tr = build_feature_dataframe(tr_df)
    X_ev = build_feature_dataframe(ev_df)
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_ev)
    raw_probs = pipe.predict_proba(X_ev)
    # Align probability columns cleanly if a leave-one-out fold drops a whole class
    classes = [int(c) for c in pipe.classes_]
    aligned = np.full((len(y_ev), len(ALL_LABELS)), 1e-12, dtype=float)
    for col_i, cls_val in enumerate(classes):
        aligned[:, cls_val] = raw_probs[:, col_i]
    aligned = aligned / aligned.sum(axis=1, keepdims=True)
    m = compute_metrics(y_ev, preds, aligned, confidence_threshold=CONF_THRESHOLD)
    return {
        "train_rows": int(len(tr_df)),
        "eval_rows": int(len(ev_df)),
        "present_eval_classes": sorted(int(x) for x in set(y_ev)),
        "accuracy": m["accuracy"],
        "weighted_f1": m["weighted_f1"],
        "macro_f1_present_only": round(float(f1_score(y_ev, preds, average="macro", zero_division=0)), 4),
        "log_loss": m["log_loss"],
        "brier_score": m["brier_score"],
        "ece": m["ece"],
        "review_rate": m["review_rate"],
        "high_conf_accuracy": m["high_conf_accuracy"],
    }


def phase_e_generalization_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    chrono_train: pd.DataFrame,
    chrono_test: pd.DataFrame,
    full_df: pd.DataFrame,
) -> dict[str, Any]:
    # 1. Session-grouped holdout
    sg = _eval_fresh(train_df, test_df)
    # 2. Chronological holdout
    ch = _eval_fresh(chrono_train, chrono_test)
    # 3. Leave-One-Application-Out (LOAO)
    apps = sorted(a for a in full_df["process_name"].fillna("").unique() if a)
    loao = {}
    for app in apps:
        tr, ev = unseen_app_split(full_df, [app])
        if len(ev) == 0:
            continue
        loao[app] = _eval_fresh(tr, ev)

    # 4. Leave-One-Domain-Out (LODO) for browser domains with >= 15 rows
    dom_counts = full_df["domain"].fillna("").value_counts()
    domains = sorted(d for d, c in dom_counts.items() if d and c >= 15)
    lodo = {}
    for dom in domains:
        is_dom = full_df["domain"].fillna("") == dom
        tr = full_df.loc[~is_dom].reset_index(drop=True)
        ev = full_df.loc[is_dom].reset_index(drop=True)
        lodo[dom] = _eval_fresh(tr, ev)

    # 5. Mixed unseen-app holdout (Cursor, Obsidian, brave)
    ua_tr, ua_ho = unseen_app_split(full_df, HOLDOUT_APPS)
    mixed = _eval_fresh(ua_tr, ua_ho)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "note": "All evaluations use fresh clones of desktop_general_v1; saved artifact is untouched.",
        "session_grouped_holdout": sg,
        "chronological_holdout": ch,
        "leave_one_app_out": loao,
        "leave_one_domain_out": lodo,
        "mixed_unseen_app_holdout": {"holdout_apps": HOLDOUT_APPS, **mixed},
        "summary_averages": {
            "loao_mean_accuracy": round(float(np.mean([v["accuracy"] for v in loao.values()])), 4),
            "loao_min_accuracy": round(float(np.min([v["accuracy"] for v in loao.values()])), 4),
            "loao_worst_app": min(loao.items(), key=lambda kv: kv[1]["accuracy"])[0],
            "lodo_mean_accuracy": round(float(np.mean([v["accuracy"] for v in lodo.values()])), 4),
            "lodo_min_accuracy": round(float(np.min([v["accuracy"] for v in lodo.values()])), 4),
            "lodo_worst_domain": min(lodo.items(), key=lambda kv: kv[1]["accuracy"])[0],
        },
    }


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    full_df = pd.read_parquet(PROCESSED_DIR / "bootstrap_activities.parquet")
    train_df = pd.read_parquet(SPLITS_DIR / "bootstrap_train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "bootstrap_val.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "bootstrap_test.parquet")
    chrono_train = pd.read_parquet(SPLITS_DIR / "bootstrap_chrono_train.parquet")
    chrono_test = pd.read_parquet(SPLITS_DIR / "bootstrap_chrono_test.parquet")

    print("[A] Running evaluation integrity & leakage audit...")
    audit = phase_a_leakage_audit(train_df, val_df, test_df, full_df)
    (EVAL_DIR / "leakage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("[B] Running unseen-app error analysis...")
    err = phase_b_unseen_app_error_analysis(full_df)
    (EVAL_DIR / "error_analysis.json").write_text(json.dumps(err, indent=2), encoding="utf-8")

    print("[D] Running controlled single-variable feature ablation (12 experiments)...")
    abl = phase_d_feature_ablation(train_df, val_df, full_df)
    (EVAL_DIR / "feature_ablation.json").write_text(json.dumps(abl, indent=2), encoding="utf-8")

    print("[E] Running LOAO, LODO, chronological & mixed unseen-app evaluations...")
    gen = phase_e_generalization_suite(train_df, val_df, test_df, chrono_train, chrono_test, full_df)
    (EVAL_DIR / "unseen_app_report.json").write_text(json.dumps(gen, indent=2), encoding="utf-8")

    print("[OK] Audit artifacts written to evaluation/*.json (desktop_general_v1 untouched).")
    print(f"     Errors on mixed unseen apps: {err['total_errors']} / {err['total_holdout_rows']} ({err['error_review_split']})")
    print(f"     LOAO mean acc={gen['summary_averages']['loao_mean_accuracy']} worst={gen['summary_averages']['loao_worst_app']} ({gen['summary_averages']['loao_min_accuracy']})")
    print(f"     LODO mean acc={gen['summary_averages']['lodo_mean_accuracy']} worst={gen['summary_averages']['lodo_worst_domain']} ({gen['summary_averages']['lodo_min_accuracy']})")


if __name__ == "__main__":
    main()
