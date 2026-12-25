# Shared Activity Decision Contract (Phase 1)

> **Status:** Approved by user for Phase 2 implementation.  
> **Scope:** Pure, SQLite-free **activity-level** decision contract shared identically across runtime prediction (`backend/ml/predict.py`), runtime policy (`backend/policy/decision_engine.py`), API (`backend/api/activity.py`), and offline evaluation (`backend/ml/evaluate.py`).  
> **Strict Separation:** Does **NOT** infer `productive` / `unproductive` personal productivity labels.

---

## 1. Function Signature & Return Type

Location: `backend/policy/decision_engine.py`

```python
@dataclass(frozen=True)
class ActivityDecision:
    predicted_activity: str | None
    final_activity: str | None
    decision_status: str      # "automatic" | "needs_review" | "user_confirmed" | "excluded"
    confidence: float         # Unrounded float in [0.0, 1.0]; 0.0 if missing/malformed
    requires_review: bool
    decision_reason: str


def decide_activity_status(
    *,
    predicted_activity: str | None = None,
    probabilities: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    confidence_threshold: float = 0.60,
    user_override: Mapping[str, Any] | str | None = None,
    is_idle: bool = False,
    is_excluded: bool = False,
    process_name: str | None = None,
    domain: str | None = None,
    excluded_apps: Collection[str] | None = None,
    excluded_domains: Collection[str] | None = None,
) -> ActivityDecision:
```

### Valid `decision_status` Values
| Status | Meaning | `requires_review` |
|---|---|---|
| `automatic` | Model prediction accepted automatically (valid probs, not `uncertain_or_mixed`, not excluded/idle, unrounded `confidence >= threshold`) | `False` |
| `needs_review` | Sent to manual review (`invalid_probabilities`, `uncertain_or_mixed`, or `confidence < threshold`) | `True` |
| `user_confirmed` | Explicit user-confirmed activity label / override takes precedence over model prediction | `False` |
| `excluded` | Privacy-excluded app/domain or idle/lock/`system_and_idle` screen | `False` |

---

## 2. Deterministic Precedence Rules

1. **Privacy exclusion (`excluded`)**  
   If `is_excluded=True`, OR `process_name` matches `excluded_apps` (case-insensitive), OR `domain` matches/is a subdomain of `excluded_domains` (case-insensitive, stripping `www.`).  
   → `predicted_activity=predicted_activity`, `final_activity=None`, `decision_status="excluded"`, `confidence=0.0` (or validated prob if present), `requires_review=False`, `decision_reason="privacy_excluded"`.

2. **Idle / system screen (`excluded`)**  
   If `is_idle=True` OR `predicted_activity == "system_and_idle"`.  
   → `final_activity="system_and_idle"`, `decision_status="excluded"`, `requires_review=False`, `decision_reason="idle_excluded"`.

3. **User-confirmed override (`user_confirmed`)**  
   If `user_override` is a non-empty string OR a mapping with a confirmed activity label (`activity_label` / `activity_class` / `final_activity`, optionally gated by `label_status` not equal to `"rejected"`):  
   → `final_activity=<override_activity>`, `decision_status="user_confirmed"`, `requires_review=False`, `decision_reason="user_confirmed"`.  
   *(Model prediction never overwrites a user-confirmed activity label!)*

4. **Probability validation (fail-closed → `needs_review`)**  
   Accepts either a `dict[class_name -> prob]` or a 1D numeric sequence / `ndarray`. Rejects as malformed if:
   - `probabilities is None`
   - empty / not 1D / non-numeric / bool elements
   - any value is `NaN`, `Inf`, `-Inf`, or `< 0.0`
   - sum of values is `<= 0.0`
   Normalizes valid non-zero vector so `sum == 1.0` and extracts:
   - For mapping: confidence = probability of `predicted_activity` if provided (else `max` value; and sets `predicted_activity` to argmax key if missing). Wait: if `predicted_activity` is provided and missing from mapping, fail-closed as `invalid_probabilities`!
   - For sequence/array: confidence = `float(np.max(norm_probs))` (or if `predicted_activity` is `None`, still fail-closed only if unresolvable; otherwise use `max`).
   - If invalid → `final_activity=None`, `decision_status="needs_review"`, `confidence=0.0`, `requires_review=True`, `decision_reason="invalid_probabilities"`.

5. **Explicit `uncertain_or_mixed` policy (`needs_review`)**  
   If `predicted_activity == "uncertain_or_mixed"` (at **any** confidence — including `0.95` or `1.00`):  
   → `final_activity="uncertain_or_mixed"`, `decision_status="needs_review"`, `confidence=<unrounded>`, `requires_review=True`, `decision_reason="uncertain_or_mixed"`.

6. **Confidence threshold gate (`needs_review` vs `automatic`)**  
   Compare **unrounded** `confidence < confidence_threshold` (default `0.60`):
   - If `confidence < threshold` (e.g. `0.5999` or `0.59999`): `decision_status="needs_review"`, `requires_review=True`, `decision_reason="low_confidence"`.
   - If `confidence >= threshold` (including **exact `0.60`**): `decision_status="automatic"`, `requires_review=False`, `decision_reason="high_confidence_automatic"`.

---

## 3. Interaction with Existing Runtime & Offline Evaluation

- **`backend/ml/predict.py`:** Calls `decide_activity_status(...)` on the raw unrounded `probs` dict; sets `DesktopActivityPrediction.needs_review = decision.requires_review`, `activity_confidence = round(decision.confidence, 4)`. Keeps all existing fields intact (adds optional default fields `decision_status` and `decision_reason` for callers that want them).
- **`backend/policy/decision_engine.py` (`decide_productivity`):** Preserves its exact public signature & personal productivity precedence (`domain_rule`, `application_rule`, `personal_model`, `policy_defaults`), while delegating idle/exclusion, `uncertain_or_mixed`, and confidence threshold checks to `decide_activity_status(...)` (accepting optional `probabilities` so exact unrounded threshold comparison works seamlessly when supplied).
  - Note: Personal productivity policy defaults (`research_and_reading`, `writing_and_planning`, `communication`) remain under `policy_defaults.needs_review` for *personal productivity confirmation*, strictly separate from *activity classification review*.
- **`backend/api/activity.py`:** Checks privacy exclusions from `config/taxonomy_and_policy.json` (`excluded_apps`, `excluded_domains`) and passes `is_excluded` + raw `probabilities` to `decide_productivity`, plus includes `decision_status` and `final_activity` in the response (preserving every existing field).
- **`backend/ml/evaluate.py` (`compute_metrics`):** Calls `decide_activity_status(...)` row-by-row to compute aligned **decision metrics** separately from overall classification metrics:
  - `decision_counts`: `{automatic, needs_review, user_confirmed, excluded}`
  - `automatic_coverage` (over non-excluded rows) & `automatic_coverage_over_total`
  - `review_rate` (aligned: `needs_review / non_excluded_rows`) & `review_rate_over_total`
  - `user_confirmed_coverage`
  - `excluded_count`
  - `uncertain_or_mixed_predicted_count` & `uncertain_or_mixed_predicted_rate`
  - `automatic_accuracy`, `automatic_error_rate`, `high_conf_incorrect_automatic`
  - `review_precision` (fraction of `needs_review` rows where the model's predicted class was incorrect OR truly `uncertain_or_mixed`)
  - `high_conf_accuracy` (preserved for backward compatibility, now explicitly documented as conditional on `automatic` acceptance)

> **Non-conflation guarantee:** Overall `accuracy`, `macro_f1`, `weighted_f1`, `per_class`, and `confusion_matrix` are **always** computed over all evaluation rows — never silently filtered to `automatic` decisions.
