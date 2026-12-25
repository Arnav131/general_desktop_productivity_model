# Phase 0 Read-Only Audit: Real-World Collection Readiness

> **Mode:** Strictly **READ-ONLY** audit. Zero code, database, model, config, or historical evaluation files were modified.  
> **Model Integrity:** `desktop_general_v1` and `active.json` untouched.  
> **Status:** Awaiting user approval before starting Phases 1–4.

---

## 1. Inspected Components

- **Windows Collector:** `collectors/windows/{collector,foreground,idle_detector,process_info,sanitizer}.py`
- **Browser Extension (MV3):** `collectors/chrome-extension/{manifest.json,background.js,tab_tracker.js,event_sender.js,popup.js}`
- **Backend Ingestion & Storage:** `backend/config.py`, `backend/schemas/events.py`, `backend/ingestion/normalizer.py`, `backend/sessions/builder.py`, `backend/storage/database.py`
- **Backend API & Policy:** `backend/api/{desktop,browser,feedback}.py`, `backend/policy/decision_engine.py`
- **ML Annotation & Schema:** `backend/ml/{annotation,dataset_schema}.py`
- **Existing Data Directory (Read-Only):** `data/desktop_productivity.sqlite3`, `data/raw/{desktop_events,raw_events}.jsonl`

---

## 2. Verification Matrix — Existing & Verified Functionality

### A. Windows Collector (`collectors/windows/`)
| Check | Status | Evidence |
|---|---|---|
| Foreground app detection | **PASS** | `foreground.py:30-45` (`win32gui.GetForegroundWindow` + `GetWindowThreadProcessId` + `psutil.Process.name`) |
| Process name & window title | **PASS** | `foreground.py:42-53` + `sanitizer.py:62-83` (strips user home paths, emails, secrets, UUIDs, hex IDs) |
| Idle detection (wrap-safe) | **PASS** | `idle_detector.py:23-46` (`GetTickCount64` + 32-bit unsigned modulo math) |
| Focus transition handling | **PASS** | `collector.py:164-177` emits immediately when `(event_type, process_name, app_name, window_title)` changes |
| Duplicate event prevention | **PASS (local)** | `collector.py:171-174` suppresses unchanged polls until `heartbeat_seconds=30` |
| Timestamp consistency | **PASS** | `collector.py:34-35` UTC ISO-8601 `'Z'` everywhere |
| Lock / unlock behavior | **PASS** | `idle_detector.py:13,49-52` detects `lockapp.exe` / `logonui.exe`, clears title |
| Collector recovery & backend send | **GAP** | **Does NOT POST to `127.0.0.1:8001/api/v1/desktop/event`**; only writes `data/raw/desktop_events.jsonl`. No `try/except` recovery inside `run()` loop (`collector.py:184-195`). |

### B. Chrome / Brave Extension (`collectors/chrome-extension/`)
| Check | Status | Evidence |
|---|---|---|
| Active tab detection | **PASS** | `background.js:73-87` (`onActivated`, `onUpdated` with `if (!tab.active) return;`) |
| Tab activation & navigation events | **PASS** | `background.js:73-87` |
| Browser window focus | **PARTIAL** | `background.js:98-112` handles `onFocusChanged`, **but** `stateMachine.windowFocused` defaults to `true` before first check, and `onActivated` doesn't check whether `tab.windowId` is focused |
| Background-tab exclusion | **PASS** | `background.js:83` + `tab_tracker.js:169` + `builder.py:68` |
| Incognito exclusion | **PASS** | `tab_tracker.js:102` (`if (incognito) return null;`) |
| URL sanitization (query + fragment) | **PASS** | `tab_tracker.js:36-47,79-84` (drops `?query` & `#fragment`, redacts UUID/hex/6+ digit/32+ char token path segments) |
| Domain & page-title collection | **PARTIAL** | `tab_tracker.js:131-132` (domain normalized, **`page_title` NOT sanitized client-side** — backend `normalizer.py:132` sanitizes defense-in-depth) |
| Local backend communication | **PASS** | `event_sender.js:15-59` (localhost-only `127.0.0.1:8001`, 4s timeout, 300-event offline queue) |
| Duplicate event prevention | **GAP** | `background.js:49-71` emits duplicate `navigation` events with fresh `event_id`s whenever `onUpdated` fires for both `changeInfo.url` and `status === "complete"` — backend `INSERT OR IGNORE` on `event_id` cannot dedupe them |
| MV3 service worker restart safety | **GAP** | `background.js:12` keeps `ActiveTabStateMachine` in memory only (reset whenever Chrome/Brave suspends the worker) |

### C. Session Construction & Storage (`backend/sessions/`, `backend/storage/`)
| Check | Status | Evidence |
|---|---|---|
| Desktop + browser enrichment | **PASS** | `builder.py:79-108` enriches active browser session without creating duplicate overlapping session |
| Inactive tabs ignored | **PASS** | `builder.py:68-69` returns `None` for `!tab_active`, `!window_focused`, `tab_leave`, `window_blur` |
| Switching apps closes previous | **PASS** | `builder.py:177-181,239-243` advances previous session's `end_time` to transition timestamp |
| Idle / lock excluded | **PASS** | `builder.py:206-207` creates `is_idle=True` session, closing prior active session |
| Duration accuracy across gaps | **PARTIAL** | `_delta_seconds(..., max_gap=120)` caps `active_seconds` while `end_time` jumps to full event timestamp — divergence possible after sleep/outage |
| Non-overlapping sessions | **PASS (in-order)** | In-order events transition cleanly; **out-of-order queued events** only compare against `get_latest_session()` (`builder.py:79,169,213`) |
| Standalone browser process name | **BUG** | `builder.py:151` hardcodes `process_name = "chrome.exe"` even when `browser == "brave"` |
| `monitoring_paused` handling | **BUG** | `builder.py:206-207` marks `monitoring_paused` as `is_idle=True` and doesn't clear `_last_browser_context` |
| Immutable raw events | **PASS** | `activity_events` uses `INSERT OR IGNORE` + append-only `data/raw/raw_events.jsonl` |
| Required session schema fields | **GAP** | `activity_sessions` (`database.py:41-58`) lacks `activity_source`, `predicted_activity`, `prediction_confidence`, `decision_status`, `user_confirmed_activity`, `personal_productivity_label`, `label_status`, `model_version` |

### D. Privacy Verification
| Check | Status | Evidence |
|---|---|---|
| Keystrokes / passwords / clipboard / form values | **NOT COLLECTED** | Verified across all files in `collectors/windows/` and `collectors/chrome-extension/` |
| Screenshots / page DOM contents | **NOT COLLECTED** | MV3 manifest permissions strictly `["tabs", "storage"]`; no `scripting`, `activeTab` DOM injection, or `desktopCapture` |
| Private / incognito browsing | **NOT COLLECTED** | `tab_tracker.js:102` |
| Default exclusion lists | **PASS** | `keepass.exe`, `1password.exe`, `bitwarden.exe`, `accounts.google.com`, `mail.google.com`, `login.microsoftonline.com` |
| Browser pause/resume & domain exclusion UI | **PASS** | `popup.js:64-78` |
| Windows collector pause/resume control | **PARTIAL** | `pause()`/`resume()` methods exist on class (`collector.py:84-114`), but no CLI/signal/API control |
| Data deletion & privacy export controls | **MISSING** | No API endpoint to delete a session, purge local data, or export user data |

---

## 3. Missing Functionality (Human Annotation & Dataset Versioning)

1. **Human annotation workflow gaps (`backend/api/feedback.py`, `backend/ml/annotation.py`):**
   - `GET /api/v1/feedback/review-queue` returns raw sessions **without** `predicted_activity`, `prediction_confidence`, `decision_status`, `decision_reason`, or `model_version`.
   - No **confirm vs corrected** tracking (original model prediction is not preserved alongside the user's correction).
   - No **skip / defer** action (sessions can't be postponed cleanly).
   - `submit_feedback` (`feedback.py:91`) scans only `list_sessions(limit=200)` — older sessions silently fail to export to JSONL!
   - `save_annotated_session` (`annotation.py:106`) tags `label_status="user_confirmed"` even when `personal_productivity="excluded"` or `"needs_review"`.
   - `load_reviewed_records` does NOT exclude `personal_productivity == "excluded"` records from training exports.
   - No immutable `annotation_history` table (corrections are append-only in JSONL, and `user_feedback` is append-only in SQLite, but no link to original prediction ID/version or explicit `annotation_action` = `confirmed | corrected | skipped | excluded`).
2. **Dataset versioning gaps (`backend/ml/`):**
   - No `real_world_v1` / `v2` / `v3` dataset preparation & manifest builder exists (only `bootstrap_dataset.py` for `synthetic_bootstrap_v1`).
   - Missing: separate export of `user_confirmed` vs unreviewed vs `excluded`, near-duplicate session detection, class distribution summary, SHA256 manifest, golden-test contamination check, deterministic session-grouped + chronological splits, and overwrite protection.
3. **End-to-end validation suite missing:** no controlled dual-collector test verifying simultaneous Windows + Brave ingestion, duplicate suppression, user correction persistence, excluded session isolation, and backend restart durability.

---

## 4. Read-Only Test Results (Executed Today)

- **Browser Extension Node tests:** `node --test collectors/chrome-extension/tests/browser_collector.test.js` → **`5 pass, 0 fail (170.7ms)`**
- **Collector / Session / API / Policy pytest:** `tests/collectors`, `tests/sessions`, `test_backend_api.py`, `test_policy_and_feedback.py` → **`12 passed, 2 warnings (6.24s)`**
- **Existing local `data/` directory:** `data/desktop_productivity.sqlite3`, `data/raw/desktop_events.jsonl`, `data/raw/raw_events.jsonl` exist intact from earlier live smoke tests.

---

## 5. Recommended Implementation Order (After Approval)

1. **Phase 1 — Session Data Quality (minimal surgical fixes):**
   - Add non-destructive columns/migration helper on `activity_sessions` (via `ALTER TABLE` if missing) + view/enrich helper returning all required session fields (`duration_seconds`, `activity_source`, `predicted_activity`, `prediction_confidence`, `decision_status`, `user_confirmed_activity`, `personal_productivity_label`, `label_status`, `model_version`).
   - Fix `builder.py:151` hardcoded `"chrome.exe"` (map `browser` → `brave.exe`/`msedge.exe`/`firefox.exe`/`chrome.exe`), clear `_last_browser_context` on `monitoring_paused`, and add safe out-of-order guard (never corrupting historical `end_time`).
   - Add optional `--api-url` HTTP poster + bounded retry queue + `try/except` recovery to `collectors/windows/collector.py` (keep JSONL writing intact — do not break offline mode!).
   - Add small dedupe window in `collectors/chrome-extension/background.js` (suppress identical `(tab_id, domain, url_path, title)` bursts) + client-side `page_title` sanitizer reuse.
2. **Phase 2 — Human Annotation Pipeline:**
   - Enrich `/api/v1/feedback/review-queue` with latest prediction + `decision_status` + `decision_reason` + `model_version` (using shared `decide_activity_status`).
   - Add `annotation_history` support: explicit actions `confirm`, `correct`, `mark_uncertain`, `exclude`, `skip`; keep original prediction untouched; fix `feedback.py:91` `limit=200` lookup (direct `get_session_by_id`).
   - Add dual-dimension separation (`activity_label` vs `personal_productivity`) in API & offline annotation UI/CLI — never auto-infer productivity.
   - Add privacy endpoints for safe session deletion / local export (`docs/annotation_guide.md`).
3. **Phase 3 — Reproducible Dataset Versioning (`backend/ml/dataset_builder.py`):**
   - Build versioned export (`real_world_v1`, never overwriting existing versions unless new data exists & new version requested).
   - Separate `user_confirmed` vs unreviewed vs `excluded`; exclude `excluded` from training; preserve `session_id` provenance; detect duplicate/near-duplicate titles/sessions; block golden-test contamination; generate `manifest.json` with SHA256, class counts, provenance, and session-grouped + chronological splits (`docs/dataset_versioning.md`).
4. **Phase 4 — Controlled Local Collection Validation:**
   - Run automated end-to-end test covering both collectors, dedupe, non-overlap, user correction persistence, excluded isolation, restart recovery, and versioned export.
   - Generate `docs/collection_validation.md` and `evaluation/collection_quality_report.json`.

---

**STOP — Phase 0 complete.** No code, models, DB, or configs have been modified. Please approve to begin Phases 1–4.
