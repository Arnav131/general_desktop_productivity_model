from pathlib import Path

import pandas as pd
import pytest

from backend.ml.annotation import load_reviewed_records, save_annotated_session
from backend.ml.dataset_schema import validate_sample
from backend.ml.splits import (
    chronological_split,
    exclude_golden_holdout,
    session_grouped_split,
    unseen_app_split,
)


def _sample_df():
    rows = []
    for i in range(40):
        rows.append(
            {
                "sample_id": f"s{i}",
                "session_id": f"sess_{i // 2}",  # 2 rows per session!
                "timestamp": f"2026-12-{1 + (i // 4):02d}T{10 + (i % 10):02d}:00:00Z",
                "process_name": "Code.exe" if i % 4 != 0 else "Cursor.exe",
                "activity_label": "software_development" if i % 2 == 0 else "entertainment",
            }
        )
    return pd.DataFrame(rows)


def test_validate_sample_rejects_bad_labels():
    with pytest.raises(ValueError):
        validate_sample({"sample_id": "1"})
    with pytest.raises(ValueError):
        validate_sample(
            {
                "sample_id": "1",
                "session_id": "s1",
                "app_name": "VS Code",
                "activity_label": "made_up_class",
                "personal_productivity": "productive",
                "label_status": "user_confirmed",
            }
        )


def test_session_grouped_split_has_zero_session_leakage():
    df = _sample_df()
    tr, va, te = session_grouped_split(df, val_ratio=0.2, test_ratio=0.2, random_state=42)
    assert len(tr) + len(va) + len(te) == len(df)
    assert set(tr["session_id"]).isdisjoint(set(va["session_id"]))
    assert set(tr["session_id"]).isdisjoint(set(te["session_id"]))
    assert set(va["session_id"]).isdisjoint(set(te["session_id"]))


def test_chronological_unseen_app_and_golden_exclusion():
    df = _sample_df()
    c_tr, c_te = chronological_split(df, test_ratio=0.25)
    assert c_tr["timestamp"].max() <= c_te["timestamp"].min()

    u_tr, u_hold = unseen_app_split(df, ["Cursor.exe"])
    assert "cursor.exe" not in set(u_tr["process_name"].str.lower())
    assert len(u_hold) > 0

    golden = pd.DataFrame([{"sample_id": "s0", "session_id": "sess_0"}])
    cleaned = exclude_golden_holdout(df, golden)
    assert "sess_0" not in set(cleaned["session_id"])


def test_annotation_saves_dual_labels_and_prevents_golden_dupes(tmp_path: Path):
    rev_file = tmp_path / "reviewed.jsonl"
    gold_file = tmp_path / "golden.jsonl"
    sess = {
        "session_id": "sess_live_1",
        "start_time": "2026-12-25T16:00:00Z",
        "app_name": "Visual Studio Code",
        "process_name": "Code.exe",
        "app_category": "development_environment",
        "window_title": "train.py",
        "active_seconds": 300,
    }
    res = save_annotated_session(
        sess,
        activity_label="software_development",
        personal_productivity="productive",
        target_path=rev_file,
    )
    assert res["status"] == "saved"
    assert res["sample"]["label_status"] == "user_confirmed"
    loaded = load_reviewed_records(rev_file, confirmed_only=True)
    assert len(loaded) == 1

    g1 = save_annotated_session(
        sess,
        activity_label="software_development",
        personal_productivity="productive",
        to_golden=True,
        target_path=gold_file,
    )
    g2 = save_annotated_session(
        sess,
        activity_label="software_development",
        personal_productivity="productive",
        to_golden=True,
        target_path=gold_file,
    )
    assert g1["status"] == "saved"
    assert g2["status"] == "duplicate_ignored"
