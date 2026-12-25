# Phase 9: Unified Productivity Intelligence (Desktop + YouTube Ensemble)

> **Schema Version:** `1.0`  
> **Modules:** [`backend/integration/youtube_client.py`](../backend/integration/youtube_client.py) | [`backend/integration/ensemble.py`](../backend/integration/ensemble.py) | [`backend/api/unified.py`](../backend/api/unified.py)  
> **Tests:** [`tests/integration/test_phase9_unified_ensemble.py`](../tests/integration/test_phase9_unified_ensemble.py)

---

## 1. Architecture

```mermaid
flowchart LR
    W["Windows Collector + Browser Extension"] --> D["Desktop API (:8001)"]
    D --> G["Hard Guard: Idle / Excluded / User Override"]
    G --> R{"Foreground host?"}
    R -->|"youtube.com or m.youtube.com (/watch, /shorts, /live)"| Y["YouTube Specialist (:8000)"]
    R -->|"Everything else (incl. music.youtube.com)"| DM["Desktop General Model"]
    Y -->|"Conf >= 0.60"| F["Unified Decision Contract (schema_version: 1.0)"]
    Y -->|"Outage / Timeout"| DM
    Y -->|"Conf < 0.60"| S["Soft Confidence Fusion / needs_review"]
    DM --> F
    S --> F
```

## 2. Hard Precedence Rules

1. **Idle / lock / privacy-excluded** → `excluded` (`requires_review=False`)
2. **User-confirmed override** → `user_confirmed` / `user_override` (always wins over both models)
3. **Explicit domain / app rules** → SQLite personal productivity override
4. **Specialist routing (`youtube.com` video pages ONLY):**
   - Strictly matches `youtube.com` / `m.youtube.com` with path prefix `/watch`, `/shorts`, or `/live`.
   - **Explicitly excludes `music.youtube.com`, `studio.youtube.com`, `/results`, and homepage.**
   - Maps YouTube classes (`tech → technical_learning`, `other_edu → academic_study`, `ent → entertainment`).
   - Falls back gracefully to Desktop (`fallback_used=true`) if `:8000` is offline or times out.
5. **All other apps & websites** → Desktop General classifier leads.

## 3. Anti-Double-Counting Guarantee

`merge_unified_timeline(desktop_sessions, youtube_events)` attaches overlapping YouTube watch records to the single foreground browser session (`linked_youtube_events`) without summing durations twice.

## 4. API Endpoints

- `GET /api/v1/unified/status` — health of both Desktop & YouTube models + routing rule
- `POST /api/v1/unified/classify` — fused classification response (`schema_version: "1.0"`)
- `GET /api/v1/unified/timeline` — non-overlapping unified timeline with `leading_model` & `decision_status`
