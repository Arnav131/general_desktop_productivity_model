"""
Phase 3: Reproducible Real-World Dataset Versioning Builder.

Guarantees:
1. Exports user-confirmed sessions separately from unreviewed & excluded sessions.
2. Strictly excludes `excluded` and `skipped` records from training exports.
3. Preserves `session_id`, `sample_id`, `source`, original prediction metadata & provenance.
4. Detects exact and near-duplicate sessions (`\\d+ -> <N>` title signature).
5. Blocks golden-test contamination (`evaluation/golden_test.jsonl`).
6. Generates deterministic session-grouped and chronological splits when enough data exists.
7. Writes `manifest.json` with SHA256 hashes and class distributions.
8. NEVER silently overwrites an existing dataset version directory.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import get_data_dir
from backend.ml.annotation import golden_test_path, read_jsonl, reviewed_path
from backend.ml.splits import chronological_split, session_grouped_split
from backend.storage.database import list_sessions


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _title_sig(title: str | None) -> str:
    s = str(title or "").lower()
    s = re.sub(r"\d+", "<N>", s)
    return re.sub(r"\s+", " ", s).strip()


def _duplicate_stats(rows: list[dict[str, Any]]) -> dict[str, int]:
    seen_exact: set[tuple] = set()
    seen_near: set[tuple] = set()
    exact_dupes = 0
    near_dupes = 0
    for r in rows:
        app = str(r.get("process_name") or r.get("app_name") or "").lower()
        dom = str(r.get("domain") or "").lower()
        raw_t = str(r.get("window_title") or "").lower().strip()
        sig_t = _title_sig(raw_t)
        ek = (app, dom, raw_t)
        nk = (app, dom, sig_t)
        if ek in seen_exact:
            exact_dupes += 1
        else:
            seen_exact.add(ek)
        if nk in seen_near:
            near_dupes += 1
        else:
            seen_near.add(nk)
    return {
        "exact_duplicate_context_rows": exact_dupes,
        "near_duplicate_context_rows": near_dupes,
    }


def build_real_world_dataset(
    version: str,
    *,
    output_root: Path | None = None,
    reviewed_jsonl: Path | None = None,
    golden_jsonl: Path | None = None,
    all_sessions: list[dict[str, Any]] | None = None,
    min_split_sessions: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Build an immutable versioned dataset snapshot under `data/datasets/<version>/`.
    Raises FileExistsError if that version already exists (no silent overwrites).
    """
    if not re.fullmatch(r"[a-zA-Z0-9_\-\.]+", version):
        raise ValueError(f"Invalid dataset version name: {version!r}")

    base = output_root or (get_data_dir() / "datasets")
    out_dir = base / version
    if out_dir.exists():
        raise FileExistsError(
            f"Dataset version '{version}' already exists at {out_dir}. "
            "Use a new version name (e.g. real_world_v2) instead of overwriting."
        )

    raw_reviewed = read_jsonl(reviewed_jsonl or reviewed_path())
    golden_rows = read_jsonl(golden_jsonl or golden_test_path())
    golden_sids = {str(r.get("session_id")) for r in golden_rows if r.get("session_id")}
    golden_sample_ids = {str(r.get("sample_id")) for r in golden_rows if r.get("sample_id")}

    # Latest review per session_id wins; append-only JSONL history stays intact
    latest_by_session: dict[str, dict[str, Any]] = {}
    for r in raw_reviewed:
        sid = r.get("session_id")
        if sid:
            latest_by_session[str(sid)] = r

    confirmed: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    golden_blocked = 0

    for sid, rec in sorted(latest_by_session.items()):
        if sid in golden_sids or str(rec.get("sample_id") or "") in golden_sample_ids:
            golden_blocked += 1
            continue
        if rec.get("personal_productivity") == "excluded" or rec.get("label_status") == "excluded":
            excluded.append(rec)
            continue
        if rec.get("label_status") == "user_confirmed":
            confirmed.append(rec)

    if all_sessions is None:
        _, all_sessions = list_sessions(limit=5000, offset=0)

    reviewed_sids = set(latest_by_session.keys())
    unreviewed: list[dict[str, Any]] = []
    for s in all_sessions:
        sid = str(s.get("session_id") or "")
        if not sid or sid in reviewed_sids or sid in golden_sids:
            continue
        if s.get("is_excluded"):
            excluded.append(
                {
                    "session_id": sid,
                    "timestamp": s.get("start_time"),
                    "app_name": s.get("app_name"),
                    "process_name": s.get("process_name"),
                    "personal_productivity": "excluded",
                    "label_status": "excluded",
                    "source": "session_excluded",
                }
            )
            continue
        unreviewed.append(s)

    out_dir.mkdir(parents=True, exist_ok=False)
    confirmed_jsonl = out_dir / "confirmed.jsonl"
    excluded_jsonl = out_dir / "excluded.jsonl"
    unreviewed_jsonl = out_dir / "unreviewed.jsonl"
    _write_jsonl(confirmed_jsonl, confirmed)
    _write_jsonl(excluded_jsonl, excluded)
    _write_jsonl(unreviewed_jsonl, unreviewed)

    file_hashes: dict[str, str] = {
        "confirmed.jsonl": _sha256_file(confirmed_jsonl),
        "excluded.jsonl": _sha256_file(excluded_jsonl),
        "unreviewed.jsonl": _sha256_file(unreviewed_jsonl),
    }

    split_sizes: dict[str, int] = {}
    if confirmed:
        df = pd.DataFrame(confirmed)
        confirmed_parquet = out_dir / "confirmed.parquet"
        df.to_parquet(confirmed_parquet, index=False)
        file_hashes["confirmed.parquet"] = _sha256_file(confirmed_parquet)

        if df["session_id"].nunique() >= min_split_sessions:
            tr, va, te = session_grouped_split(df, val_ratio=0.15, test_ratio=0.15, random_state=random_state)
            ct, ce = chronological_split(df, test_ratio=0.20)
            splits_dir = out_dir / "splits"
            splits_dir.mkdir(parents=True, exist_ok=True)
            for name, sdf in [
                ("train", tr),
                ("val", va),
                ("test", te),
                ("chrono_train", ct),
                ("chrono_test", ce),
            ]:
                p = splits_dir / f"{name}.parquet"
                sdf.to_parquet(p, index=False)
                split_sizes[name] = int(len(sdf))
                file_hashes[f"splits/{name}.parquet"] = _sha256_file(p)

    act_counts = Counter(str(r.get("activity_label")) for r in confirmed)
    pers_counts = Counter(str(r.get("personal_productivity")) for r in confirmed)

    manifest = {
        "dataset_version": version,
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "provenance": "local_reviewed_user_confirmed",
        "output_dir": str(out_dir),
        "counts": {
            "confirmed_training_rows": len(confirmed),
            "unique_confirmed_sessions": len({r["session_id"] for r in confirmed}),
            "excluded_rows": len(excluded),
            "unreviewed_rows": len(unreviewed),
            "golden_contamination_blocked": golden_blocked,
        },
        "duplicate_analysis_confirmed": _duplicate_stats(confirmed),
        "class_distribution_activity": dict(sorted(act_counts.items())),
        "class_distribution_personal": dict(sorted(pers_counts.items())),
        "split_sizes": split_sizes,
        "file_sha256": file_hashes,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
