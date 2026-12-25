# Phase 0 Audit: Review Decision & Evaluation Alignment

> **Audit Mode:** Strictly **READ-ONLY** inspection of runtime, policy, and evaluation code.  
> **Code / Model / Config Changes Made:** **None.** `desktop_general_v1`, `active.json`, and all historical evaluation artifacts remain untouched.  
> **Status:** Awaiting user approval before starting Phase 1 (Shared Decision Contract).

---

## 1. Inspected Files

- `backend/ml/evaluate.py` (lines 1–72)
- `backend/ml/calibration.py` (lines 1–60)
- `backend/ml/predict.py` (lines 1–118)
- `backend/policy/decision_engine.py` (lines 1–139)
- `backend/policy/productivity_rules.py` (lines 1–130)
- `backend/api/activity.py` (lines 1–125)
- `backend/api/analytics.py` (lines 1–65)
- `config/taxonomy_and_policy.json` (lines 1–147)
- `scripts/run_generalization_audit.py` (lines 1–564)
- `scripts/run_exp_domain_text_removed_v1.py`
- `models/general/desktop_general_v1/evaluation_report.json`

---

## 2. Exact Current Runtime Prediction Flow

### Path A — Live Classification (`POST /api/v1/activity/classify`)
1. `backend/api/activity.py:58-70` builds the normalized feature dict (`app_category`, `domain_category`, sanitized text fields, duration, hour).
2. `backend/ml/predict.py:86-111` (`DesktopActivityPredictor.predict`):
   - Runs `pipe.predict_proba(X)[0]`.
   - Clips to `[0.0, 1.0]` and renormalizes **only if `total > 0`**. (No explicit `NaN`/`Inf`/zero-sum/shape-mismatch guard.)
   - Picks `pred_id = int(np.argmax(probs))`.
   - Rounds **before** comparing: `conf = round(float(probs[pred_id]), 4)`.
   - Reads `confidence_threshold` from `config/taxonomy_and_policy.json` (default `0.60`).
   - Returns `DesktopActivityPrediction(..., needs_review = conf < threshold)` — **does NOT check `uncertain_or_mixed` or exclusion.**
3. `backend/api/activity.py:76-85` fetches `user_override = get_latest_feedback_for_session(req.session_id)` and calls `decide_productivity(...)`:
   - Passes `is_idle = (pred.activity_class == "system_and_idle")`
   - **Does NOT pass `is_excluded`.**
   - Passes `personal_model_fn` hook.
4. `backend/policy/decision_engine.py:34-139` (`decide_productivity`) evaluates strict precedence:
   1. `is_idle or activity_class == "system_and_idle"` → `("excluded", "idle_excluded")`
   2. `is_excluded` → `("excluded", "privacy_excluded")`
   3. `user_override` with valid `personal_productivity` → `(override, "user_override")`
   4. SQLite `domain_rules` match (`get_domain_rule`, checks exact then parent domain) → `(rule, "domain_rule")`
   5. SQLite `application_rules` match (`get_application_rule`) → `(rule, "application_rule")`
   6. Optional personal binary ML model hook (`conf >= threshold`) → `(label, "personal_model")`
   7. `activity_confidence < threshold` → `("needs_review", "low_confidence")`
   8. Policy defaults from `config/taxonomy_and_policy.json`:
      - `always_productive`: `software_development`, `technical_learning`, `academic_study` → `"productive"`
      - `always_unproductive`: `entertainment`, `social_media`, `shopping_and_browsing` → `"unproductive"`
      - `excluded`: `system_and_idle` → `"excluded"`
      - **Fallthrough (lines 135–139):** anything else (currently `research_and_reading`, `writing_and_planning`, `communication`, **`uncertain_or_mixed`**) → `("needs_review", "policy_engine")`
5. `backend/api/activity.py:122` sets API response field `needs_review = (decision.personal_productivity == "needs_review")` — **this can disagree with `pred.needs_review` from `predict.py:110`!**

### Path B — Analytics Aggregation (`backend/api/analytics.py:21-46`)
1. Short-circuits early: `is_idle` → `("system_and_idle", "excluded", 1.0)`; `is_excluded` → `("excluded", "excluded", 1.0)`.
2. Calls `get_desktop_predictor().predict(sess)` even when a `user_override` exists, and on `ModelUnavailableError` line 34 falls back to `act_cls = sess.get("app_category") or "uncertain_or_mixed"` (conflating `app_category` with `activity_class`!).
3. Passes `is_excluded=bool(sess.get("is_excluded"))` to `decide_productivity(...)`, unlike `activity.py`.
4. Returns `act_cls` from the model (line 46), **not** the user-confirmed activity label from `override`.

---

## 3. Exact Current Offline Evaluation Flow

`backend/ml/evaluate.py:26-72` (`compute_metrics`):
- Computes overall `accuracy`, `macro_f1`, `weighted_f1`, `per_class`, `confusion_matrix` across **all** rows (including `system_and_idle` and `uncertain_or_mixed`).
- Calls `compute_probability_metrics` (`backend/ml/calibration.py:36-60`) for `log_loss`, `brier_score`, `ece` (`n_bins=10`).
- Computes `review_rate` and `high_conf_accuracy` (lines 64–71):
  ```python
  confs = np.max(probs, axis=1)
  high_mask = confs >= confidence_threshold  # default 0.60
  metrics["review_rate"] = round(float(1.0 - np.mean(high_mask)), 4)
  metrics["high_conf_accuracy"] = (
      round(float(accuracy_score(yt[high_mask], yp[high_mask])), 4)
      if np.any(high_mask) else None
  )
  ```
- **Current `review_rate` definition:** strictly the fraction of evaluation rows with **unrounded** `max(y_proba) < 0.60`.

### Historical `review_rate` Values Reported (Unaligned)
| Artifact / Split | Rows | Old `review_rate` | Note |
|---|---:|---:|---|
| `desktop_general_v1` — Validation | `166` | `0.0000` | Includes `system_and_idle` & `uncertain_or_mixed` as ordinary rows |
| `desktop_general_v1` — Session-grouped Test | `166` | `0.0000` | `15` `system_and_idle` + `15` `uncertain_or_mixed` NOT treated per runtime policy! |
| `desktop_general_v1` — Chronological Test | `220` | `0.0000` | `20` `system_and_idle` + `20` `uncertain_or_mixed` NOT treated per runtime policy! |
| `desktop_general_v1` (`exp3`) — Unseen Apps | `311` | `0.3666` | `20` `uncertain_or_mixed` predicted at `>=0.60`? Actually `8` silent wrong + `20` correct `uncertain_or_mixed`! |
| `exp_domain_text_removed_v1` — Unseen Apps | `311` | `0.4277` | Exact same unaligned formula (`max(prob) < 0.60`) |

---

## 4. Runtime vs Offline Evaluation Comparison Table

| Dimension | `predict.py` (Runtime Predictor) | `decision_engine.py` (Runtime Policy) | `activity.py` / `analytics.py` (API) | `evaluate.py` (Offline Eval) |
|---|---|---|---|---|
| Confidence source | `round(max(probs), 4)` | Receives pre-rounded `activity_confidence` | Uses `pred.activity_confidence` | **Unrounded** `np.max(probs, axis=1)` |
| Threshold comparison | `conf < 0.60` (strict `<`) | `activity_confidence < 0.60` | Inherits from `decide_productivity` | `confs >= 0.60` (strict `<` for review) |
| `uncertain_or_mixed` at `>= 0.60` | **`needs_review=False`** ❌ | `needs_review` (only via fallthrough line 135!) | `needs_review=True` | **Counted as NOT needing review** ❌ |
| `system_and_idle` / `is_idle` | `needs_review = conf < 0.60` ❌ | `excluded` (`idle_excluded`) | `activity.py`: `is_idle` only from class; `analytics.py`: early return | **Counted as ordinary row in `review_rate` & `high_conf_accuracy`** ❌ |
| Privacy `is_excluded` | Not handled | `excluded` (`privacy_excluded`) | `activity.py`: **never passed** ❌; `analytics.py`: passed | Not handled |
| `user_override` / `user_confirmed` | Not handled | Highest priority after exclusions (line 62) | `activity.py`: passed; `analytics.py`: ignores override activity label ❌ | Not handled |
| Malformed / `NaN` / zero-sum probs | Clips & renormalizes if `sum>0`; **no `NaN`/`Inf`/zero-sum guard** ❌ | Assumes float | Assumes predictor output | Assumes `(n, 11)` valid probs (`calibration.py` checks shape only) |
| Automatic decision vs review status | Only boolean `needs_review` | Mixed into `personal_productivity` (`productive`/`unproductive`/`needs_review`/`excluded`) | Returns `needs_review` bool + `personal_productivity` | Only `high_conf_accuracy` & `review_rate` |
| Domain / app rules & personal model | Not applied | Lines 75–106 **bypass** `activity_confidence < 0.60` | Applied | Not applied |

---

## 5. Identified Inconsistencies (Summary)

1. **`uncertain_or_mixed` is handled inconsistently in 3 places:**
   - `evaluate.py` treats `uncertain_or_mixed` with `prob >= 0.60` as **accepted / not needing review**.
   - `predict.py` sets `needs_review=False` whenever `conf >= 0.60`, even if `activity_class == "uncertain_or_mixed"`.
   - `decision_engine.py` routes `uncertain_or_mixed` to `needs_review` only via an implicit fallthrough at lines 135–139 (alongside `research_and_reading`, `writing_and_planning`, `communication`), not via an explicit review guard.
2. **Pre-rounding boundary mismatch:** `predict.py:101` rounds `conf` to 4 decimals before `< 0.60`, whereas `evaluate.py:64-65` compares raw unrounded floats (`0.59996` behaves differently!).
3. **`system_and_idle` / excluded sessions leak into offline `review_rate` and `high_conf_accuracy`:** runtime excludes them (`idle_excluded` / `privacy_excluded`), whereas `evaluate.py` counts them as normal predictions.
4. **Missing `is_excluded` wiring in `backend/api/activity.py:77-85`:** `decide_productivity` supports `is_excluded`, `analytics.py` passes it, `activity.py` omits it.
5. **No fail-closed guard for malformed / missing / `NaN` / `Inf` / zero-sum probabilities:** `predict.py:95-100` can silently emit class index `0` (`software_development`) on an all-zero vector; `evaluate.py` does not route malformed probabilities to `needs_review`.
6. **Duplicated, drifting policy rules across `predict.py`, `decision_engine.py`, and `evaluate.py`:** there is currently **no single shared activity-level decision function** decoupled from personal productivity labels (`productive` / `unproductive`).
7. **Conflation of activity review vs personal productivity:** `decide_productivity` mixes activity confidence gating with SQLite domain/app rules and personal binary ML hooks, and has no explicit `decision_status` (`automatic` / `needs_review` / `user_confirmed` / `excluded`).
8. **Minor `analytics.py` findings (documented for awareness, out of scope unless approved):** line 34 assigns `app_category` as `act_cls` on `ModelUnavailableError`, and line 46 returns model `act_cls` instead of the user-confirmed activity override.

---

## 6. Proposed Shared Decision Contract (For Phase 1 Approval)

Introduce **one pure, SQLite-free shared function** (e.g. `decide_activity_status(...)` in `backend/policy/decision_engine.py`) returning a frozen dataclass `ActivityDecision`:

```python
@dataclass(frozen=True)
class ActivityDecision:
    predicted_activity: str | None
    final_activity: str | None
    decision_status: str      # "automatic" | "needs_review" | "user_confirmed" | "excluded"
    confidence: float         # 0.0 when missing/malformed
    requires_review: bool
    decision_reason: str
```

### Proposed Strict Precedence Order (Pure Activity-Level — NO Personal Productivity Inference)
1. **Explicit exclusion** (`is_excluded=True` or matching `excluded_apps` / `excluded_domains` if provided)  
   → `decision_status="excluded"`, `final_activity=None`, `requires_review=False`, `decision_reason="privacy_excluded"`
2. **Idle / system screen** (`is_idle=True` or `predicted_activity == "system_and_idle"`)  
   → `decision_status="excluded"`, `final_activity="system_and_idle"`, `requires_review=False`, `decision_reason="idle_excluded"`
3. **User-confirmed override** (`user_override` containing a confirmed `activity_label` / `activity_class`)  
   → `decision_status="user_confirmed"`, `final_activity=<override_activity>`, `requires_review=False`, `decision_reason="user_confirmed"` *(never overwritten by model prediction)*
4. **Missing or malformed probabilities** (`None`, wrong length/empty, non-numeric, `NaN`, `Inf`, negative-after-validation or zero sum)  
   → `decision_status="needs_review"`, `final_activity=None`, `confidence=0.0`, `requires_review=True`, `decision_reason="invalid_probabilities"`
5. **`uncertain_or_mixed` prediction** (regardless of confidence — even `0.95`!)  
   → `decision_status="needs_review"`, `final_activity=predicted_activity`, `requires_review=True`, `decision_reason="uncertain_or_mixed"`
6. **Low confidence** (unrounded float `confidence < threshold`, default `0.60`; exact `0.60` is **accepted** as `automatic`)  
   → `decision_status="needs_review"`, `final_activity=predicted_activity`, `requires_review=True`, `decision_reason="low_confidence"`
7. **Otherwise**  
   → `decision_status="automatic"`, `final_activity=predicted_activity`, `requires_review=False`, `decision_reason="high_confidence_automatic"`

### Key Design Clarifications to Confirm Before Phase 1/2
1. **Policy-default review classes (`research_and_reading`, `writing_and_planning`, `communication`):**  
   In `config/taxonomy_and_policy.json`, those 3 classes are under `policy_defaults.needs_review` for **personal productivity** (whether a research/writing/chat session is productive or unproductive for the user). Under the new **activity-level** contract, should ONLY `uncertain_or_mixed` (plus low confidence / invalid probs) force `decision_status="needs_review"` — while personal productivity policy continues to decide whether `research_and_reading` / `writing_and_planning` / `communication` need personal confirmation? *(Recommended: **Yes** — keeps activity classification review strictly separate from personal productivity policy!)*
2. **`review_rate` denominator in offline evaluation:**  
   Should `review_rate` be computed over **non-excluded rows** (`needs_review / (automatic + needs_review + user_confirmed)`), while also explicitly reporting `excluded_count` and raw fraction over `total_rows`? *(Recommended: **Yes** — report both clearly so nothing is hidden!)*
3. **Threshold comparison:** compare **unrounded** confidence (`float < 0.60`) inside the shared function, and round only for display/serialization (`round(conf, 4)`).

---

**STOP — Phase 0 complete.** No code, models, configs, or evaluation JSONs have been modified. Please confirm approval of the proposed contract (and the 2 clarification defaults above) to proceed to Phases 1–4.
