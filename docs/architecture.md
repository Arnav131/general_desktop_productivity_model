# Architecture — Desktop Productivity Classifier

## 1. Overall System & Standalone ML Boundary

This system runs **100% independently without any LLM API dependency**. An optional free-tier LLM orchestrator can sit above the unified decision layer later, but all classification, calibration, session accounting, and feedback loops must work reliably on local traditional ML alone.

```mermaid
flowchart LR
    subgraph COLLECT["Data Collection (Local)"]
        WIN["Windows Collector<br/>Foreground + Title + Idle/Lock"]
        BR["Browser MV3 Extension<br/>Active Tab + Domain + Path"]
    end

    subgraph INGEST["Ingestion & Session Engine (127.0.0.1:8001)"]
        API["FastAPI Backend<br/>Auth Token + Validation + Dedup"]
        SB["Session Builder<br/>1s real time = 1 session"]
        DB[("SQLite + Append-Only JSONL")]
    end

    subgraph ML["Two-Layer ML Intelligence"]
        FEAT["Feature Builder<br/>Text TF-IDF + App/Domain/Duration"]
        ACT["General Activity Model<br/>(11-class schema, v1 core classes)"]
        POL["Personal Policy & Binary Model<br/>(productive / unproductive / review / excluded)"]
    end

    subgraph ENS["Phase 9: Ensemble Fusion"]
        YT["YouTube Productivity API<br/>(127.0.0.1:8000, v1 contract)"]
        META["Unified Ensemble Engine<br/>Hard Rules -> Primary Model -> Soft Vote"]
        LLM["Optional Future LLM Orchestrator<br/>(deferred — never required)"]
    end

    WIN --> API
    BR --> API
    API --> SB
    SB --> DB
    SB --> FEAT
    FEAT --> ACT
    ACT --> POL
    POL --> META
    YT -.->|"When foreground domain = youtube.com"| META
    LLM -.->|"Optional future layer"| META
```

## 2. Timestamp & Port Standards

- **Desktop API port:** `127.0.0.1:8001` (never `0.0.0.0`)
- **YouTube API port:** `127.0.0.1:8000`
- **Event storage timezone:** UTC ISO-8601 (`Z`)
- **Analytics day-bucket timezone:** Local timezone (`IST / +05:30`)

## 3. Session-Building & Double-Count Prevention

```mermaid
flowchart TD
    E["Incoming Event (Desktop or Browser)"] --> V{"Valid & Not Excluded?"}
    V -- No --> DROP["Drop / Log Exclusion Counter"]
    V -- Yes --> I{"Idle or LockScreen?"}
    I -- Yes --> PAUSE["Pause Active Session (excluded)"]
    I -- No --> B{"Browser Foreground?"}
    B -- Yes --> MERGE["Enrich Session with Active Tab Domain + Sanitized Path"]
    B -- No --> APP["Use Desktop Process + Window Title"]
    MERGE --> CHK{"Same Activity Context?"}
    APP --> CHK
    CHK -- Yes --> EXTEND["Extend Active Duration (UTC Delta)"]
    CHK -- No --> SPLIT["Close Previous Session & Start New"]
```

## 4. Phase 9 Ensemble Fusion Hierarchy (Desktop + YouTube)

1. **Hard rules:** `idle / locked → excluded`, explicit `user_override → confirmed label`, explicit allow/block domain/app rules.
2. **YouTube active in foreground browser (`/watch`, `/shorts`, `/live`):** YouTube model (`general_v1` + `personal_vN`) leads content/productivity; desktop signals (dwell time, focus, rapid switch to IDE/notes) modulate confidence.
3. **All other desktop/browser activities:** Desktop model (`desktop_general_v1` + `desktop_personal_vN`) leads prediction.
4. **Borderline (`confidence < 0.60`):** Weighted soft-voting / stacking meta-model combining calibrated `p_desktop`, `p_youtube` (when present), and workflow signals (`session_duration`, `idle_ratio`, `prev_app → curr_app` transition).
