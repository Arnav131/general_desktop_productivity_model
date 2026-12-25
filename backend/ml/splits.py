"""
Leakage-free splitting strategies for desktop activity classification:
1. Session-grouped split (GroupShuffleSplit on session_id) — adjacent events
   from the same session NEVER cross train/val/test boundaries.
2. Chronological holdout — simulates predicting future unseen days.
3. Unseen-app / unseen-domain holdout — tests true context generalization
   beyond memorizing application identity.

Always excludes any session_id / sample_id present in golden_test.jsonl.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def exclude_golden_holdout(df: pd.DataFrame, golden_df: pd.DataFrame | None) -> pd.DataFrame:
    if golden_df is None or golden_df.empty:
        return df.reset_index(drop=True)
    bad_sessions = set(golden_df["session_id"].astype(str)) if "session_id" in golden_df.columns else set()
    bad_samples = set(golden_df["sample_id"].astype(str)) if "sample_id" in golden_df.columns else set()
    mask = pd.Series(True, index=df.index)
    if bad_sessions and "session_id" in df.columns:
        mask &= ~df["session_id"].astype(str).isin(bad_sessions)
    if bad_samples and "sample_id" in df.columns:
        mask &= ~df["sample_id"].astype(str).isin(bad_samples)
    return df.loc[mask].reset_index(drop=True)


def session_grouped_split(
    df: pd.DataFrame,
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if df.empty:
        raise ValueError("Cannot split empty DataFrame")
    groups = df["session_id"].astype(str)

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(df, groups=groups))
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    adjusted_val = val_ratio / (1.0 - test_ratio)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=adjusted_val, random_state=random_state)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["session_id"].astype(str)))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
    return train_df, val_df, test_df


def chronological_split(
    df: pd.DataFrame,
    *,
    test_ratio: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        raise ValueError("Cannot split empty DataFrame")
    ordered = df.sort_values(by="timestamp", ascending=True).reset_index(drop=True)
    cutoff = max(1, min(len(ordered) - 1, int(round(len(ordered) * (1.0 - test_ratio)))))
    return ordered.iloc[:cutoff].reset_index(drop=True), ordered.iloc[cutoff:].reset_index(drop=True)


def unseen_app_split(
    df: pd.DataFrame,
    holdout_apps: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lower_set = {a.strip().lower() for a in holdout_apps if a}
    is_holdout = df["process_name"].fillna("").astype(str).str.lower().isin(lower_set)
    return (
        df.loc[~is_holdout].reset_index(drop=True),
        df.loc[is_holdout].reset_index(drop=True),
    )
