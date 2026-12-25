# Development Log & Phase Checklist

| Phase | Scope | Status | Notes |
|---|---|---|---|
| Phase 0 | Repo scaffold, standalone `.git`, `.venv`, config, privacy/arch/ML docs, smoke tests | Completed | `5 passed, 1 warning in 18.88s` (exit `0`); `pywin32==312`, `psutil==7.2.2`, `sklearn==1.6.1`, `fastapi==0.162.5` installed |
| Phase 1 | Windows activity collector (foreground, process, sanitized title, `GetTickCount64` idle, lock detect) | Completed | `11 passed` (`test_windows_collector.py` + `test_smoke.py`); live Windows idle probe verified |
| Phase 2 | Chrome / Brave MV3 browser collector | Completed | Min perms (`tabs`, `storage`), incognito/query/ID redaction, subdomain exclusion, focus/blur state machine, offline queue (`300`); `5/5` Node + `11/11` pytest passed |
| Phase 3 | FastAPI (`127.0.0.1:8001`) + `sqlite3` + session builder (1s = 1 session) | Completed | `15/15` pytest passed (`5/5` Node still green); fixed idle/excluded boundary closing bug; exact `150s` timeline test passed |
| Phase 4 | Dataset schema, CSSAD/BEHACOM audit, annotation, leakage-free splits & bootstrap data | Completed | Verified CSSAD unavailable as std pkg & BEHACOM lacks semantic labels (CC BY 4.0); built `dataset_schema.py`, `annotation.py`, `splits.py`, tagged `synthetic_bootstrap` (`1,100` rows, `0` session overlap) |
| Phase 5 | Multi-stage general activity classifier + calibration + evaluation | Completed | `95` runs; winner `LogReg(C=3.0)\|word+char+struct` (`403 KB`, bootstrap provenance flagged); unseen-app ablation jumped `36.0% -> 71.4%`; `22/22` pytest passed |
| Phase 6 | Personal productivity policy engine + review queue + rules API | Completed | `productivity_rules.py`, `decision_engine.py`, `feedback.py` wired into `/api/v1/activity/classify`; `24/24` pytest passed |
| Phase 7 | Controlled retraining, regression gate, version registry & rollback | Completed | `registry.py` + `/api/v1/training/{retrain,rollback,history}`; SQLite `model_versions`/`training_runs` sync; `25/25` pytest passed |
| Phase 8 | Local analytics dashboard & live demo UI | Completed | `/api/v1/analytics/{daily,weekly}`, offline `/dashboard`, `/demo` same-app playground; `27/27` pytest + JS checks passed |
| Phase 9 | Ensemble fusion with YouTube Productivity Intelligence System (`:8000`) | Pending | — |

## Log

### 2026-12-25 (IST) — Phase 0
- Reviewed master `plan.md` (1,732 lines) and noted key upgrades: `GetTickCount64()` idle wrap fix, lock-screen detection, lightweight `sqlite3` MVP storage, UTC storage + IST analytics boundaries, staged hyperparameter/regularization sweeps, and explicit Phase 9 ensemble hierarchy.
- Initialized standalone Git repository (`main`) inside `general_desktop_productivity_model/` with zero legacy branding.
- Created folder structure, `.gitignore` (protecting raw/reviewed/split data, SQLite DBs, golden test set, and personal models), `LICENSE`, `requirements.txt`, `requirements-optional.txt`, `config/taxonomy_and_policy.json`, `README.md`, and complete Phase 0 documentation.
