# Real-World Dataset Versioning Guide

> **Module:** [`backend/ml/dataset_builder.py`](../backend/ml/dataset_builder.py)  
> **Output Root:** `data/datasets/<version>/` (gitignored — never committed with private user data).

---

## 1. Version Naming & Immutability

- Use sequential versions: `real_world_v1`, `real_world_v2`, `real_world_v3`, ...
- **Overwrite protection:** `build_real_world_dataset(version)` raises `FileExistsError` if `data/datasets/<version>/` already exists. Never create a new version unless the underlying reviewed data actually changed.

## 2. Exported Snapshot Layout

```text
data/datasets/real_world_v1/
├── confirmed.jsonl        # user_confirmed AND NOT excluded (latest review per session_id)
├── confirmed.parquet      # typed Parquet table for ML training
├── excluded.jsonl         # excluded by user or privacy/session exclusion (NEVER in training)
├── unreviewed.jsonl       # sessions not yet annotated
├── splits/                # created automatically when >= min_split_sessions unique sessions exist
│   ├── train.parquet      # session-grouped train split
│   ├── val.parquet        # session-grouped validation split
│   ├── test.parquet       # session-grouped test split
│   ├── chrono_train.parquet
│   └── chrono_test.parquet
└── manifest.json          # version, UTC timestamp, SHA256 hashes, counts, duplicates, class distributions
```

## 3. Built-In Quality & Leakage Safeguards

1. **Dual-label separation:** Stores both `activity_label` and `personal_productivity` distributions separately in `manifest.json`.
2. **Exclusion enforcement:** Records with `personal_productivity == "excluded"` or `label_status == "excluded"` never enter `confirmed.jsonl` or `confirmed.parquet`.
3. **Provenance preservation:** Every record keeps `session_id`, `sample_id`, `source`, `annotation_action`, `original_predicted_activity`, `original_prediction_confidence`, `original_model_version`, `activity_source`, and `reviewed_at`.
4. **Golden-test contamination guard:** Any `session_id` or `sample_id` matching `evaluation/golden_test.jsonl` is automatically blocked and counted in `manifest.json -> counts.golden_contamination_blocked`.
5. **Duplicate & near-duplicate reporting:** Counts exact `(app, domain, title)` and near-duplicate `(app, domain, \d+ -> <N> title_sig)` rows in `manifest.json -> duplicate_analysis_confirmed`.

## 4. Usage Example

```python
from backend.ml.dataset_builder import build_real_world_dataset

manifest = build_real_world_dataset("real_world_v1")
print(manifest["counts"])
```
