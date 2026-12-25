# Aligned Review Decision Evaluation (Phase 3)

> **Shared Contract:** `backend.policy.decision_engine.decide_activity_status` (`confidence_threshold = 0.60`, unrounded comparison).  
> **Structured Output:** [`evaluation/review_decision_metrics.json`](../evaluation/review_decision_metrics.json)  
> **Runner Script:** [`scripts/run_review_decision_evaluation.py`](../scripts/run_review_decision_evaluation.py)  
> **Model Integrity:** `desktop_general_v1` SHA256 verified **unchanged** (`af3fe5864c2d9b24cce0b66dbfce658468c6ca55a793b63a6e9b7595bdad8c09`); `active.json` verified **unchanged**; **no model promoted or deployed**.  
> **Note on Retraining:** In-memory deterministic refits using the identical `LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)` configuration were used because neither `exp_domain_text_removed_v1` nor the unseen-app holdout model was saved to `models/general/`.

---

## 1. Separated Metrics — `exp3` Baseline vs `exp_domain_text_removed_v1`

### A. Overall Classification Metrics (Computed on **ALL** Rows — Never Filtered to Automatic)
| Split | Config | Rows | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|
| Validation | `exp3_baseline` | `166` | `1.0000` | `1.0000` | `1.0000` |
| Validation | `exp_domain_text_removed_v1` | `166` | `1.0000` | `1.0000` | `1.0000` |
| Session-grouped Test | `exp3_baseline` | `166` | `1.0000` | `1.0000` | `1.0000` |
| Session-grouped Test | `exp_domain_text_removed_v1` | `166` | `1.0000` | `1.0000` | `1.0000` |
| Unseen Apps (`Cursor`, `Obsidian`, `brave`) | `exp3_baseline` | `311` | `0.7138` | `0.5990` | `0.6666` |
| Unseen Apps (`Cursor`, `Obsidian`, `brave`) | `exp_domain_text_removed_v1` | `311` | `0.7042` | `0.5959` | `0.6591` |

*(Full per-class P/R/F1 and 11×11 confusion matrices are stored in `evaluation/review_decision_metrics.json`.)*

---

### B. Runtime-Aligned Decision Metrics (`decide_activity_status`)
> `review_rate = needs_review / (automatic + needs_review + user_confirmed)`  
> `automatic_coverage = automatic / non_excluded_rows`

| Split | Config | Non-Excl / Excl | Auto Cov (Over Total) | **Aligned Review Rate** (Over Total) | `uncertain_or_mixed` Pred | Auto Accuracy (Conditional) | Auto Error Rate | **High-Conf Incorrect Auto** | Review Precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | `exp3_baseline` | `154` / `12` | `0.9221` (`0.8554`) | **`0.0779`** (`0.0723`) | `12` | `1.0000` | `0.0000` | `0` | `1.0000` |
| Validation | `exp_domain_text_removed_v1` | `154` / `12` | `0.9221` (`0.8554`) | **`0.0779`** (`0.0723`) | `12` | `1.0000` | `0.0000` | `0` | `1.0000` |
| Session-grouped Test | `exp3_baseline` | `151` / `15` | `0.9007` (`0.8193`) | **`0.0993`** (`0.0904`) | `15` | `1.0000` | `0.0000` | `0` | `1.0000` |
| Session-grouped Test | `exp_domain_text_removed_v1` | `151` / `15` | `0.9007` (`0.8193`) | **`0.0993`** (`0.0904`) | `15` | `1.0000` | `0.0000` | `0` | `1.0000` |
| Unseen Apps | `exp3_baseline` | `311` / `0` | **`0.6334`** (`0.6334`) | **`0.3666`** (`0.3666`) | `20` | `0.7259` | `0.2741` | **`54`** | `0.4825` |
| Unseen Apps | `exp_domain_text_removed_v1` | `311` / `0` | **`0.5723`** (`0.5723`) | **`0.4277`** (`0.4277`) | `19` | **`0.8258`** | **`0.1742`** | **`31`** | **`0.6015`** |

*(In all splits without ground-truth overrides supplied, `user_confirmed_coverage = 0.0`.)*

### Decision Reason Breakdown
- **Validation (both configs):** `high_confidence_automatic=142`, `uncertain_or_mixed=12`, `idle_excluded=12`.
- **Session-grouped Test (both configs):** `high_confidence_automatic=136`, `uncertain_or_mixed=15`, `idle_excluded=15`.
- **Unseen Apps (`exp3_baseline`):** `high_confidence_automatic=197`, `low_confidence=94`, `uncertain_or_mixed=20`.
- **Unseen Apps (`exp_domain_text_removed_v1`):** `high_confidence_automatic=178`, `low_confidence=114`, `uncertain_or_mixed=19`.

### Old Unaligned vs New Aligned `review_rate`
| Split | Config | Old Unaligned `review_rate` | New Aligned `review_rate` | Why It Changed |
|---|---|---:|---:|---|
| Validation | Both | `0.0000` | **`0.0779`** | `12` high-conf `uncertain_or_mixed` rows are now routed to review, and `12` `system_and_idle` rows are excluded from the denominator |
| Session-grouped Test | Both | `0.0000` | **`0.0993`** | `15` high-conf `uncertain_or_mixed` rows are now routed to review, and `15` `system_and_idle` rows are excluded |
| Unseen Apps | `exp3_baseline` | `0.3666` | `0.3666` | All `20` predicted `uncertain_or_mixed` rows were already `< 0.60` (reclassified from `low_confidence` to `uncertain_or_mixed`) |
| Unseen Apps | `exp_domain_text_removed_v1` | `0.4277` | `0.4277` | All `19` predicted `uncertain_or_mixed` rows were already `< 0.60` |

---

### C. Confidence & Calibration Metrics
| Split | Config | Log Loss | Brier | ECE | Conf Mean / Median / Min / Max | Incorrect Auto by Conf Range |
|---|---|---:|---:|---:|---|---|
| Validation | `exp3_baseline` | `0.0569` | `0.0065` | `0.0538` | `0.9462 / 0.9605 / 0.6051 / 0.9833` | None (`0`) |
| Validation | `exp_domain_text_removed_v1` | `0.0567` | `0.0064` | `0.0536` | `0.9464 / 0.9603 / 0.6066 / 0.9838` | None (`0`) |
| Session-grouped Test | `exp3_baseline` | `0.0645` | `0.0080` | `0.0607` | `0.9393 / 0.9548 / 0.6661 / 0.9838` | None (`0`) |
| Session-grouped Test | `exp_domain_text_removed_v1` | `0.0642` | `0.0079` | `0.0605` | `0.9395 / 0.9546 / 0.6618 / 0.9831` | None (`0`) |
| Unseen Apps | `exp3_baseline` | `1.2945` | `0.5090` | `0.2324` | `0.6429 / 0.7310 / 0.1941 / 0.9659` | `0.60-0.70: 15`, `0.70-0.80: 38`, `0.80-0.90: 1` |
| Unseen Apps | `exp_domain_text_removed_v1` | **`1.2123`** | **`0.4731`** | **`0.1482`** | `0.6223 / 0.6627 / 0.1729 / 0.9672` | `0.60-0.70: 18`, `0.70-0.80: 13`, **`0.80-0.90: 0`** |

*(Full 10-bin reliability tables and percentiles `p10/p25/p75/p90` are stored in `evaluation/review_decision_metrics.json`.)*
