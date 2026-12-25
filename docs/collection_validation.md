# Collection Pipeline Validation Report (Phase 4)

> **Validation Report JSON:** [`evaluation/collection_quality_report.json`](../evaluation/collection_quality_report.json)  
> **Companion Guides:** [`docs/real_world_collection_audit.md`](real_world_collection_audit.md) | [`docs/annotation_guide.md`](annotation_guide.md) | [`docs/dataset_versioning.md`](dataset_versioning.md)  
> **Model Integrity:** `desktop_general_v1` SHA256 verified **unchanged** (`af3fe5864c2d9b24cce0b66dbfce658468c6ca55a793b63a6e9b7595bdad8c09`); `active.json` verified **unchanged**. No model retrained or promoted.

---

## 1. Key Fixes Implemented from Phase 0 Audit

1. **Windows Collector (`collectors/windows/collector.py`):**
   - Added optional `--api-url` HTTP poster (`urllib.request`, zero new deps) with bounded 300-event offline FIFO retry queue.
   - **Chronological recovery fix:** drains older queued events **before** posting the newest event (caught directly by `test_windows_collector_http_sender_and_offline_recovery`!).
   - Added `try/except` recovery inside `run()` loop.
2. **Chrome / Brave MV3 Extension (`collectors/chrome-extension/`):**
   - Added client-side `sanitizeTitle()` (redacts user paths, emails, tokens, UUIDs, long hex IDs before POSTing).
   - Added 5-second duplicate burst suppression in `background.js`.
   - Verified focused window state in `chrome.tabs.onActivated`.
3. **Session Quality & Storage (`backend/storage/database.py`, `backend/sessions/builder.py`):**
   - Non-destructive `ALTER TABLE` migration adds `duration_seconds`, `activity_source`, `predicted_activity`, `prediction_confidence`, `decision_status`, `user_confirmed_activity`, `personal_productivity_label`, `label_status`, `model_version` to `activity_sessions`.
   - Added immutable `annotation_history` table (never overwrites original predictions or raw events).
   - Fixed standalone browser `process_name` hardcoding (`"brave"` → `"brave.exe"`).
   - Fixed `monitoring_paused` to clear `_last_browser_context` and tag `app_category="monitoring_paused"`.
   - Added out-of-order stale event guard so delayed offline events never corrupt historical sessions.
4. **Human Annotation & Privacy Controls (`backend/api/feedback.py`, `backend/ml/annotation.py`, `backend/api/activity.py`):**
   - Fixed `list_sessions(limit=200)` bug via direct `get_session_by_id()`.
   - Enriched `GET /api/v1/feedback/review-queue` with `predicted_activity`, `prediction_confidence`, `decision_status`, `decision_reason`, `model_version`.
   - Added explicit actions: `confirm`, `correct` (preserves original prediction!), `mark_uncertain`, `exclude`, `skip`.
   - Added `GET /api/v1/feedback/history`, `DELETE /api/v1/sessions/{session_id}`, and `GET /api/v1/privacy/export`.
5. **Dataset Versioning (`backend/ml/dataset_builder.py`):**
   - Exports `confirmed.jsonl`/`.parquet`, `excluded.jsonl`, `unreviewed.jsonl`, deterministic splits, duplicate/near-duplicate stats, golden-test contamination count, and SHA256 `manifest.json`. Refuses silent overwrites (`FileExistsError`).

---

## 2. Controlled Validation Checks (`evaluation/collection_quality_report.json`)

| Check | Result |
|---|---|
| Duplicate `event_id` ignored | **PASS** (`true`) |
| No double-counting across desktop + browser (`120s` exact) | **PASS** (`true`) |
| Standalone Brave `process_name == "brave.exe"` | **PASS** (`true`) |
| Browser enrichment sets `activity_source == "desktop+browser"` | **PASS** (`true`) |
| Email redacted in `page_title` | **PASS** (`true`) |
| Original prediction preserved when user corrects label | **PASS** (`true`) |
| Excluded session isolated from `real_world_v1` training export | **PASS** (`true`) |
| Simulated backend restart preserves annotations & predictions | **PASS** (`true`) |
| `desktop_general_v1` SHA256 & `active.json` unchanged | **PASS** (`true`) |

---

## 3. Verified Automated Test Summary

- **Browser Extension (`node --check` + `node --test`):** `5 pass, 0 fail`
- **Full Python suite (`pytest -q`):** `39 passed, 2 warnings` (including `tests/integration/test_real_world_collection_pipeline.py` with chronological offline-queue drain verification!)
