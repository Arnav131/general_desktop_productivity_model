# ML Experimentation & Ablation Report (`desktop_general_v1`)

> **Provenance Warning:** `desktop_general_v1` was trained and evaluated on **`synthetic_bootstrap_v1`** (`1,100` rows, `550` grouped sessions, `0` cross-split session overlap) to validate the feature pipeline, regularization, calibration, and unseen-app generalization. It is **not** real user-confirmed accuracy; real performance will be tracked once you collect `300–500+` real `user_confirmed` sessions via Phase 6–7.

Total models evaluated across Stages 1–3: **`95`** (`52` Stage 1 + `34` Stage 2 + `9` Stage 3).

---

## Selected Model (`desktop_general_v1`)

- **Model:** `LogReg(C=3.0) | word(1,2) + char_wb(3,4) + structured`
- **Artifact:** `models/general/desktop_general_v1/pipeline.joblib` (**`403,937` bytes / `394 KB`**)
- **Strict leakage denylist:** `sample_id`, `session_id`, `timestamp`, `reviewed_at`, `activity_label`, `activity_class_id`, `personal_productivity`, `label_status`, `source`, `notes`
- **Text features:** `window_title`, `domain`, `page_title`, `url_path` (**raw `app_name` / `process_name` intentionally excluded from text**)
- **Structured features:** `OneHotEncoder(handle_unknown="ignore")` on `[app_category, domain_category, prev_app_category]` + `StandardScaler` on `[duration_log, hour_sin, hour_cos]`

---

## Multi-Angle Evaluation Results (`desktop_general_v1`)

| Evaluation Split | Rows | Accuracy | Macro / Weighted F1 | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Validation (session-grouped) | `166` | `1.0000` | `1.0000` (Macro) | `0.0569` | — | `0.0538` |
| Untouched Test (session-grouped) | `166` | `1.0000` | `1.0000` (Macro) | `0.0645` | `0.0080` | `0.0607` |
| Chronological Holdout | `220` | `1.0000` | `1.0000` (Macro) | `0.0470` | — | — |
| **Unseen Apps (`Cursor.exe`, `Obsidian.exe`, `brave.exe`)** | **`311`** | **`0.7138`** | **`0.6666` (Weighted)** | **`1.2945`** | — | — |

---

## Key Scientific Finding — Unseen-App Generalization Ablation

On held-out applications **never seen in training** (`Cursor.exe`, `Obsidian.exe`, `brave.exe`), raw text-only models memorized app names and collapsed:

| Configuration | Unseen-App Acc | Unseen-App Weighted F1 | Unseen-App Log Loss |
|---|---:|---:|---:|
| `app_tokens=True, structured=False` (`CalLSVC(C=1.0, isotonic)`) | `0.3601` | `0.2989` | `5.3285` ❌ |
| `app_tokens=True, structured=False` (`CalLSVC(C=0.3, sigmoid)`) | `0.3537` | `0.2967` | `1.8200` |
| `app_tokens=False, structured=False` (`LogReg(C=1.0)`) | `0.3826` | `0.3129` | `1.9212` |
| `app_tokens=False, structured=True` (`CalLSVC(C=0.3, sigmoid)`) | `0.6495` | `0.6174` | **`1.2076`** |
| **`app_tokens=False, structured=True` (`LogReg(C=1.0)`)** | **`0.7138`** | **`0.6661`** | `1.2835` |
| **`app_tokens=False, structured=True` (`LogReg(C=3.0)`, exported)** | **`0.7138`** | **`0.6666`** | `1.2945` |

## Hinglish Explanation

> **Sabse important ML lesson jo yahan pakda gaya:** Agar sirf `app_name` / `process_name` aur text se train karo, toh jab koi bilkul **naya app** aaye (jaise `brave.exe` ya `Obsidian.exe`), model sirf **`36%`** sahi hota hai aur `isotonic` calibration `5.33` Log Loss deta hai (overconfident galat predictions!).
>
> Jaise hi humne **raw app tokens hataye** aur **neutral structured categories** (`app_category` + `domain_category`) add kiye, **unseen-app accuracy double hokar `71.4%`** ho gayi aur Log Loss **`4×` improve** hua (`5.33 → 1.29`) — **aur model size sirf `403 KB`** hai! Same-app contrast (`Code.exe` coding vs Color Themes Marketplace; `chrome.exe` PyTorch vs Netflix) bhi `100%` pass hua.

---

## Follow-Up Generalization & Leakage Audit (New — Separate from Original Results)

See full report: [`docs/generalization_audit.md`](generalization_audit.md) (`desktop_general_v1` artifact verified **unchanged**).

- **Phase A (Leakage):** `0%` session overlap & `test` touched only once in `train.py`, **but** `74.1%` exact title overlap (`80.7%` near-duplicate template signature overlap) inflated the bootstrap `1.0000` test F1.
- **Phase B (Unseen-App Errors):** `89 / 311` errors (`Cursor.exe=0`, `Obsidian.exe=10`, `brave.exe=79`). `35` caught by `<0.60` review threshold; **`54` silent wrong** in `0.60–0.90`.
- **Phase C (`review_rate`):** Measures strictly `max(prob) < 0.60` in `evaluate.py` (does NOT include `uncertain_or_mixed`, unlike `decision_engine.py`, and does NOT exclude rows from headline accuracy/F1).
- **Phase D (Single-Variable Ablation):** Removing `domain_category` crashes unseen-app accuracy **`0.7138 → 0.4695` (`-24.4%`)**; removing raw `domain` text (keeping `domain_category`) cuts unseen-app ECE **`0.2324 → 0.1306` (`-44%`)**; `duration`/`temporal`/`prev_app` carry near-zero info gain (`0.012–0.022`) in bootstrap data.
- **Phase E (LOAO / LODO):** LOAO mean acc = **`0.6303`** (worst: `notepad.exe`/`steam.exe`/`valorant.exe` `0.0000`); LODO mean acc = **`0.6461`** (worst: `docs.google.com`/`perplexity.ai`/`wikipedia.org` `0.0000`).

---

## Controlled Experiment: `exp_domain_text_removed_v1` (New — Not Promoted)

See full report: [`docs/domain_text_ablation.md`](domain_text_ablation.md) | JSON: [`evaluation/exp_domain_text_removed_v1.json`](../evaluation/exp_domain_text_removed_v1.json).  
`desktop_general_v1` SHA256 verified **unchanged** (`af3fe5864c2d9b24...`).

- **Single change vs `exp3` baseline:** removed **only** raw `domain: <domain>` text token; kept `domain_category`, `url_path`, `window_title`, `page_title`, all structured features, dataset, splits, `LogReg(C=3.0)`, and `random_state=42` identical. *(Clarification: Phase D's `ablate_remove_domain_text` had toggled off both `domain:` and `path:`.)*
- **Validation & session-grouped test:** Accuracy / Macro F1 / Weighted F1 stayed **`1.0000`**, Log Loss / Brier / ECE slightly improved (`val LL 0.0569 → 0.0567`, `test LL 0.0645 → 0.0642`).
- **Unseen-app holdout (`n = 311`):**
  - Accuracy `0.7138 → 0.7042` (`-3` rows, **all 3** at `~0.20` confidence → already `needs_review`), Macro F1 `0.5990 → 0.5959`, Weighted F1 `0.6666 → 0.6591`.
  - **Calibration improved sharply:** Log Loss **`1.2945 → 1.2123`**, Brier **`0.5090 → 0.4731`**, ECE **`0.2324 → 0.1482` (`-36.2%`)**.
  - **High-confidence safety:** High-Conf Accuracy **`0.7259 → 0.8258` (`+10.0 pts`)**, high-conf incorrect **`54 → 31` (`-42.6%`)**, review rate `0.3666 → 0.4277`.
- **Per-class shift:** `software_development` `+0.0327`, `social_media` `+0.0195`, `technical_learning` `-0.0595`, `uncertain_or_mixed` `-0.0237`.
- **Decision:** Retain as a **strong candidate feature spec** for future `v2` training on real `user_confirmed` data. Not promoted or deployed.

---

## Review Decision & Evaluation Alignment (Historical Audit — No Model Changes)

See full docs: [`docs/review_decision_audit.md`](review_decision_audit.md) | [`docs/review_decision_contract.md`](review_decision_contract.md) | [`docs/review_decision_evaluation.md`](review_decision_evaluation.md) | JSON: [`evaluation/review_decision_metrics.json`](../evaluation/review_decision_metrics.json).

- **Shared contract introduced:** `backend.policy.decision_engine.decide_activity_status` now drives `predict.py`, `decision_engine.py`, `activity.py`, and `evaluate.py` identically (`automatic` / `needs_review` / `user_confirmed` / `excluded`; fail-closed on malformed probabilities; explicit `uncertain_or_mixed` review policy; unrounded `< 0.60` threshold).
- **Honest `review_rate` shift:** `validation` `0.0000 → 0.0779` (`12` `uncertain_or_mixed` routed to review, `12` `idle_excluded`); `session_grouped_test` `0.0000 → 0.0993` (`15` `uncertain_or_mixed`, `15` `idle_excluded`).
- **Unseen-app holdout under identical policy:**
  - `exp3_baseline`: `auto_cov=0.6334`, `rev=0.3666`, `auto_acc=0.7259`, `auto_err=54` (`0.80-0.90: 1`), `rev_prec=0.4825`.
  - `exp_domain_text_removed_v1`: `auto_cov=0.5723`, `rev=0.4277`, **`auto_acc=0.8258`**, **`auto_err=31`** (`0.80-0.90: 0`), **`rev_prec=0.6015`**.
- **Tests:** `37 passed, 2 warnings` (including `10` new shared-contract unit tests in `tests/policy/test_decision_engine.py`).
- **Integrity:** `desktop_general_v1` SHA256 & `active.json` verified **unchanged**; no model promoted or deployed.
