# Desktop Productivity Classifier

A **local-first Machine Learning system** that understands *what you are actually doing* on your computer — classifying desktop and browser activity context rather than blindly labeling apps productive or unproductive.

Designed to work **100% standalone** (no LLM dependency required) and integrate cleanly with the companion **YouTube Productivity Intelligence System** (`http://127.0.0.1:8000`) via an explicit ensemble decision contract. An optional free-tier LLM orchestrator can sit above this engine later without changing any core ML boundary.

---

## Core Design Principles

1. **Context over app name:** `Code.exe` writing Python ≠ browsing random extensions; `chrome.exe` reading PyTorch docs ≠ watching entertainment.
2. **Two separate layers:**
   - **Layer 1 — General Activity Classifier (11-class schema):** Objective activity category (`software_development`, `technical_learning`, `academic_study`, `research_and_reading`, `writing_and_planning`, `communication`, `entertainment`, `social_media`, `shopping_and_browsing`, `system_and_idle`, `uncertain_or_mixed`).
   - **Layer 2 — Personal Productivity Policy & Binary Model:** Subjective decision (`productive`, `unproductive`, `needs_review`, `excluded`).
3. **Standalone ML resilience:** Fast, calibrated traditional ML (`TF-IDF Word+Char + Structured Features + LogisticRegression`) runs locally with zero API/LLM reliance.
4. **Local-first privacy:** No screenshots, no keystrokes, no clipboard, no passwords, no incognito, URL queries/fragments stripped, bound strictly to `127.0.0.1:8001`.
5. **No double-counting:** One second of real foreground computer time maps to exactly one active session.

---

## Development Roadmap

| Phase | Scope | Status |
|---|---|---|
| Phase 0 | Repo scaffold, `.venv`, config, privacy & architecture docs, smoke tests | Completed |
| Phase 1 | Windows collector (foreground app, title, process, idle w/ `GetTickCount64`, lock detect) | Completed |
| Phase 2 | Browser MV3 extension (active tab, domain, sanitized path, focus/visibility, incognito exclusion) | Completed |
| Phase 3 | FastAPI (`127.0.0.1:8001`) + `sqlite3` + session builder (1s = 1 session) | Completed |
| Phase 4 | Dataset exploration (CSSAD / BEHACOM) + local annotation & golden test set | Completed |
| Phase 5 | Multi-stage ML experimentation (NB, LogReg, Ridge, SGD, LinearSVC, calibration, structured features) | Completed |
| Phase 6 | Personal productivity policy engine + review queue + binary personal model | Completed |
| Phase 7 | Controlled retraining, regression gate, version registry & rollback | Completed |
| Phase 8 | Local analytics dashboard (`/dashboard`) & live demo (`/demo`) | Completed |
| Phase 9 | Ensemble fusion with YouTube Productivity Intelligence System (`:8000`) | Completed |

---

## Documentation

- [Architecture & Ensemble Design](docs/architecture.md)
- [Unified Ensemble Fusion (Phase 9)](docs/unified_ensemble.md)
- [Privacy & Security Specification](docs/privacy.md)
- [Generalization Audit (`desktop_general_v1`)](docs/generalization_audit.md)
- [Domain-Text Ablation (`exp_domain_text_removed_v1`)](docs/domain_text_ablation.md)
- [Review Decision Contract & Evaluation Alignment](docs/review_decision_evaluation.md)
- [Real-World Collection Audit & Validation](docs/collection_validation.md)
- [Human Annotation Guide](docs/annotation_guide.md)
- [Dataset Versioning Guide](docs/dataset_versioning.md)
- [Labeling Guide](docs/labeling_guide.md)
- [Dataset Strategy](docs/dataset.md)
- [ML Experiment & Regularization Plan](docs/ml_experiments.md)
- [Development Log & Task Tracker](docs/development_log.md)
