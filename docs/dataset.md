# Dataset Strategy & Verified External Dataset Audit

## 1. Verified External Dataset Findings

| Dataset | Availability | License | What It Contains | Role in This Project |
|---|---|---|---|---|
| **CSSAD** (*Rochefort 2021*) | Not available as a standard public package on GitHub / Zenodo / Hugging Face under that acronym | Unverified | Paper describes ActivityWatch events for one student | Reference schema inspiration only (do not assume downloadable) |
| **BEHACOM** (*Mendeley Data*) | Available on Mendeley Data | **CC BY 4.0** | 12 users × 55 days: 1-min windows of CPU/RAM, app stats, **keystroke/mouse kinematics** | Optional future behavioural study only — **no semantic productivity labels**, and our privacy spec forbids keystroke logging |

> Honesty rule: external datasets are never fabricated or mixed silently with personal `user_confirmed` labels.

## 2. Two Separate Data Tracks

1. **Bootstrap Synthetic Dataset (`data/processed/bootstrap_activities.parquet`, gitignored):**
   - Explicitly tagged **`label_status="synthetic_bootstrap"`** (`source="synthetic_bootstrap_v1"`).
   - `1,100` rows (`100` per class across all `11` activity classes, `550` grouped sessions).
   - Deliberately includes **same-app contrasting cases** (e.g., `Code.exe` writing code vs browsing Color Themes Marketplace; `chrome.exe` reading PyTorch docs vs Netflix/Instagram; `Notion.exe` DSA notes vs idle blank page; `brave.exe` `music.youtube.com` vs `github.com`).
   - Used strictly to validate & tune the Phase 5 ML pipeline, regularization, calibration, and unseen-app evaluation before real reviewed volume accumulates.
2. **Real Reviewed Dataset (`data/reviewed/reviewed_activities.jsonl`, gitignored):**
   - Dual-labeled (`activity_label` + `personal_productivity`) directly from your live SQLite `activity_sessions` via `backend/ml/annotation.py`.
   - Tagged **`label_status="user_confirmed"`**.
   - Target milestones: `300–500` reviewed sessions (v1 personal), expanding toward `1,000–2,000`.
3. **Untouched Golden Holdout (`evaluation/golden_test.jsonl`, gitignored):**
   - Fixed, manually reviewed test set — strictly excluded from every training split via `exclude_golden_holdout()`.

## 3. Leakage-Free Split Strategies (`backend/ml/splits.py`)

- **Session-grouped split (`GroupShuffleSplit` on `session_id`):** zero cross-split session overlap (`train_val=0`, `train_test=0`, `val_test=0`).
- **Chronological holdout:** trains on earlier days, tests on latest future days (`max(train.ts) <= min(test.ts)`).
- **Unseen-app holdout:** holds out entire applications (`process_name`) to prove the classifier learns activity context, not just app identity.
