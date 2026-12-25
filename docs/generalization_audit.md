# Generalization & Evaluation Audit — `desktop_general_v1`

> **Audit Scope:** Strictly read-only diagnostic audit (`scripts/run_generalization_audit.py`).  
> **Model Integrity Check:** `models/general/desktop_general_v1/pipeline.joblib` SHA256 verified **unchanged** (`af3fe5864c2d9b24...`). No replacement model trained or promoted.  
> **Generated Artifacts:** `evaluation/leakage_audit.json`, `evaluation/error_analysis.json`, `evaluation/feature_ablation.json`, `evaluation/unseen_app_report.json`.

---

## Executive Summary

`desktop_general_v1` achieved `1.0000` on validation and session-grouped test splits **not because the model achieved perfect real-world understanding**, but because:
1. **`74.1%`** of session-grouped test rows share an **exact** `window_title` with training (**`80.7%`** match a near-duplicate template signature `\d+ -> <N>`).
2. **`100.0%`** of test `app_name` values and **`95.8%`** of test `process_name` values were seen in training.
3. Structured categorical columns (`url_path`, `domain`, `domain_category`) carry very high single-class purity (`normIG = 0.54–0.58`), creating **shortcut mappings** inside the synthetic template data.
4. On the **mixed unseen-app holdout** (`Cursor.exe`, `Obsidian.exe`, `brave.exe`), **`13 / 15` browser domains** and the entire **`professional_social`** domain category (`linkedin.com`) were **completely absent from training** — causing **`89 / 311` errors (`71.38%` accuracy)**.

---

## Phase A — Evaluation Integrity & Leakage Audit (`evaluation/leakage_audit.json`)

| Check | Result | Verdict |
|---|---|---|
| Train / Val / Test split sizes | `768` / `166` / `166` (`1,100` total) | Clean |
| All 11 taxonomy classes in every split | `11` / `11` / `11` | Pass |
| Cross-split `session_id` overlap | `0` (`0.0%` of test rows) | Pass |
| Test set used during model selection (`train.py`) | Only referenced once at line `280` for final eval | Pass |
| Exact `window_title` overlap (`train → test`) | `63` unique / **`74.1%` of test rows** | **Template leak** |
| Near-duplicate title signature (`train → test`) | `74` unique / **`80.7%` of test rows** | **Template leak** |
| `app_name` / `process_name` overlap (`train → test`) | **`100.0%`** / **`95.8%`** of test rows | Expected for ID split, hides app overfitting |
| `domain` / `url_path` overlap (`train → test`) | `51.2%` / `41.6%` of test rows | High shortcut exposure |

### Structured Feature Label Purity (Full `1,100` Rows)

| Feature | Unique Values | Single-Class Values | Weighted Purity | Normalized Info Gain |
|---|---:|---:|---:|---:|
| `url_path` | `155` | `152` | `0.5900` | **`0.5776`** |
| `domain` | `33` | `28` | `0.5545` | **`0.5552`** |
| `domain_category` | `16` | `11` | `0.5364` | **`0.5387`** |
| `process_name` / `app_name` | `22` | `13` | `0.4418` | `0.4499` |
| `app_category` | `15` | `8` | `0.4318` | `0.4176` |
| `hour_utc` | `24` | `0` | `0.1409` | `0.0217` (noise) |
| `prev_app_category` | `7` | `0` | `0.1355` | `0.0140` (noise) |
| `duration_seconds` | `8` | `0` | `0.1282` | `0.0125` (noise) |

---

## Phase B — Unseen-App Error Analysis (`evaluation/error_analysis.json`)

**Holdout:** `['Cursor.exe', 'Obsidian.exe', 'brave.exe']` (`311` rows, **`89` total errors**, `222` correct).

### By Application
| Application | Total | Errors | Accuracy |
|---|---:|---:|---:|
| `Cursor.exe` | `13` | `0` | **`1.0000`** |
| `Obsidian.exe` | `23` | `10` | `0.5652` *(all 10: `writing_and_planning → academic_study`)* |
| `brave.exe` | `275` | `79` | `0.7127` *(13/15 domains unseen in train!)* |

### By True Class (Errors Only)
- `shopping_and_browsing`: **`27`**
- `research_and_reading`: **`19`**
- `communication`: **`19`**
- `uncertain_or_mixed`: **`14`**
- `writing_and_planning`: **`10`**

### By Predicted Class (Errors Only)
- `social_media`: **`38`**
- `technical_learning`: **`33`**
- `academic_study`: **`10`**
- `software_development`: **`8`**

### By Confidence Interval & Review Gate (`threshold = 0.60`)
| Interval | Errors | Review Decision |
|---|---:|---|
| `0.00–0.40` | `24` | `needs_review` (caught ✅) |
| `0.40–0.60` | `11` | `needs_review` (caught ✅) |
| `0.60–0.75` | `36` | **`accepted_wrong` (silent error ⚠️)** |
| `0.75–0.90` | `18` | **`accepted_wrong` (silent error ⚠️)** |
| `0.90–1.00` | `0` | — |

- **Caught by review threshold (`< 0.60`):** `35 / 89` (`39.3%`)
- **Silent wrong above threshold (`>= 0.60`):** **`54 / 89`** (`60.7%`)
- **By feature availability:** `domain=yes | title=yes`: `79` errors | `domain=no | title=yes`: `10` errors.
- Full **11×11 confusion matrix** and every individual error record are stored in `evaluation/error_analysis.json`.

---

## Phase C — `review_rate` Implementation Audit

Exact implementation in `backend/ml/evaluate.py:64-71`:
```python
confs = np.max(probs, axis=1)
high_mask = confs >= confidence_threshold  # default 0.60
metrics["review_rate"] = round(float(1.0 - np.mean(high_mask)), 4)
metrics["high_conf_accuracy"] = (
    round(float(accuracy_score(yt[high_mask], yp[high_mask])), 4)
    if np.any(high_mask) else None
)
```

1. **Formula:** Fraction of samples whose **maximum predicted class probability** is strictly below `0.60`.
2. **Is `uncertain_or_mixed` included?** **NO** in `evaluate.py`! A prediction of `uncertain_or_mixed` with `prob = 0.85` counts as *NOT needing review* in `review_rate` — whereas at runtime `backend/policy/decision_engine.py:106-111` **does** route `uncertain_or_mixed` to `needs_review`. These two definitions differ!
3. **Are low-confidence predictions rejected?** **NO** in offline evaluation — `accuracy`, `macro_f1`, and `log_loss` include ALL rows (only `high_conf_accuracy` filters to `confs >= 0.60`). Runtime routing happens separately inside `decision_engine.py`.
4. **Why review rates differ wildly (`0.0` vs `0.3666`):** On the session-grouped test set, `80.7%` near-duplicate template overlap pushed `max(prob)` well above `0.60` for **every row (`review_rate = 0.0`)**. On unseen apps, `13/15` browser domains were missing from training, pulling `114 / 311` (`36.66%`) predictions below `0.60`.

---

## Phase D — Controlled Single-Variable Feature Ablation (`evaluation/feature_ablation.json`)

Classifier fixed across ALL 12 runs: `LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)`.

| Experiment | Val Macro F1 | Val Log Loss | Unseen-App Acc | Unseen-App WF1 | Unseen-App LL | Unseen-App ECE | Unseen Review Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp1_text_only` | `1.0000` | `0.0876` | `0.4277` | `0.3609` | `1.8630` | `0.1958` | `0.9260` |
| `exp2_structured_only` | `0.7975` | `0.4621` | `0.6270` | `0.6008` | `1.5798` | `0.1971` | `0.1929` |
| **`exp3_text_plus_structured` (v1)** | **`1.0000`** | `0.0569` | **`0.7138`** | **`0.6666`** | `1.2945` | `0.2324` | `0.3666` |
| `ablate_add_raw_app_identity` | `1.0000` | `0.0643` | `0.6849` *(−2.9%)* | `0.6403` | `1.3005` | `0.1900` | `0.3633` |
| `ablate_remove_app_category` | `1.0000` | `0.0749` | `0.7074` | `0.6642` | `1.3023` | `0.2050` | `0.4116` |
| **`ablate_remove_domain_text`** | **`1.0000`** | **`0.0569`** | `0.7074` | `0.6625` | **`1.2349`** | **`0.1306` (−44%!)** | `0.4244` |
| `ablate_remove_domain_category` | `1.0000` | `0.0751` | **`0.4695` (−24.4%!)** | `0.3342` | `1.7505` | `0.1767` | `0.9164` |
| `ablate_remove_all_domain` | `1.0000` | `0.0764` | `0.4662` | `0.4265` | `1.8010` | `0.2006` | `0.9389` |
| `ablate_remove_window_title` | **`0.8399`** | `0.3401` | `0.6077` *(−10.6%)* | `0.5631` | `1.6784` | `0.1545` | `0.4277` |
| `ablate_remove_duration` | `1.0000` | `0.0558` | `0.7138` | `0.6663` | `1.2885` | `0.2198` | `0.3666` |
| `ablate_remove_temporal` | `1.0000` | `0.0561` | `0.7138` | `0.6659` | `1.2797` | `0.2329` | `0.3537` |
| `ablate_remove_prev_app` | `1.0000` | **`0.0536`** | `0.7138` | `0.6663` | `1.2896` | `0.2283` | `0.3569` |

---

## Phase E — Multi-Angle Generalization Suite (`evaluation/unseen_app_report.json`)

- **LOAO (Leave-One-Application-Out):** mean accuracy = **`0.6303`**, worst = `notepad.exe` (`0.0000`), `steam.exe` (`0.0000`), `valorant.exe` (`0.0000`), `WindowsTerminal.exe` (`0.1667`), `Code.exe` (`0.1818`). Best = `explorer.exe`, `settings.exe`, `slack.exe`, `teams.exe` (`1.0000`).
- **LODO (Leave-One-Domain-Out, ≥15 rows):** mean accuracy = **`0.6461`**, worst = `docs.google.com` (`0.0000`), `perplexity.ai` (`0.0000`), `wikipedia.org` (`0.0000`), `reddit.com` (`0.0638`), `chatgpt.com` (`0.3333`).
- **Note on LOAO/LODO:** Many classes in the bootstrap dataset are represented by **only 1–2 apps or domains**, so holding out that single app removes the entire vocabulary/category signature for that class!

---

## Root Cause Explanation (Hinglish)

> **Asli root cause do cheezon ka mix hai:**
> 1. **Session-grouped test inflated tha (Template Leak):** `bootstrap_activities.parquet` mein `74.1%` test titles *exact* aur `80.7%` near-duplicate templates train mein pehle se मौजूद the — isliye `1.0000` F1 sirf **data repetition** tha, true generalization nahi!
> 2. **Synthetic App/Domain Coupling:** `brave.exe` holdout karte hi **`15` mein se `13` domains** (aur poora `professional_social` category!) train se gayab ho gaye. Upar se `duration_log`, `hour_sin/cos`, `prev_app_category` random noise the (`normIG ≈ 0.01–0.02`), aur raw `domain` string ne calibration kharab kiya (**removing raw `domain_text` while keeping `domain_category` ne unseen-app ECE `0.2324 → 0.1306` aadha kar diya!**).

## Recommended Next Single Experiment

**Do ONE experiment next (before touching architecture or retraining v2):**
1. **Replace/augment the bootstrap set with real multi-app, multi-domain `user_confirmed` sessions** (or, strictly for testing, run **`ablate_remove_domain_text` + drop zero-signal columns `duration/hour/prev_app`** *after* collecting diverse real sessions where multiple apps share categories — e.g., VS Code + Cursor + Antigravity all coding; Chrome + Brave both visiting docs, GitHub, Reddit, Netflix).
2. **If testing one code-only change on existing data first:** test **dropping raw `domain` text tokens while keeping `domain_category`** (our Phase D single-variable ablation showed ECE drops **`-44%`**, `0.2324 → 0.1306`, and Log Loss improves `1.2945 → 1.2349`, at only `-0.6%` accuracy cost — directly reducing those `54` silent wrong high-confidence predictions!).
