from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent


def exclusion_csv_path() -> Path:
    """Locate the staged or package-local exclusion ledger."""
    candidates = [
        ROOT / "data" / "downstream_condition_exclusions.csv",
        ROOT.parent / "design" / "downstream_condition_exclusions.csv",
    ]
    return next((path for path in candidates if path.exists()), candidates[0])


def _load_exclusion_table() -> pd.DataFrame:
    path = exclusion_csv_path()
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _scope_rows(table: pd.DataFrame, scope: str) -> pd.DataFrame:
    if "scope" not in table.columns:
        return table
    scope_values = table["scope"].fillna("").astype(str)
    return table.loc[scope_values.isin({scope, "all_downstream"})]


def load_downstream_exclusions(scope: str = "all_downstream") -> set[str]:
    """Return condition labels that should be omitted from downstream analyses.

    The raw HDF5 remains untouched; this only applies to interpreted summaries,
    hit scoring, and figure-generation layers.
    """
    table = _load_exclusion_table()
    if "condition_label" not in table.columns:
        return set()
    table = _scope_rows(table, scope)
    # Rows with plate/well identifiers are replicate-specific and must not
    # remove the entire condition from downstream analyses.
    if {"plate", "well_id"}.issubset(table.columns):
        table = table.loc[table["plate"].isna() & table["well_id"].isna()]
    return set(table["condition_label"].dropna().astype(str))


def load_downstream_replicate_exclusions(
    scope: str,
) -> set[tuple[str, int, int]]:
    """Return condition/plate/well tuples excluded from one analysis scope."""
    table = _scope_rows(_load_exclusion_table(), scope)
    required = {"condition_label", "plate", "well_id"}
    if not required.issubset(table.columns):
        return set()
    table = table.dropna(subset=list(required)).copy()
    return {
        (str(row.condition_label).lower(), int(row.plate), int(row.well_id))
        for row in table.itertuples(index=False)
    }


def apply_downstream_exclusions(
    df: pd.DataFrame,
    label_col: str = "condition_label",
    scope: str = "all_downstream",
) -> pd.DataFrame:
    """Drop rows whose condition label has been flagged for downstream exclusion."""
    if label_col not in df.columns:
        return df
    excluded = load_downstream_exclusions(scope=scope)
    if not excluded:
        return df
    return df.loc[~df[label_col].astype(str).isin(excluded)].copy()


def exclusion_reason_map(scope: str = "all_downstream") -> dict[str, str]:
    """Map excluded condition labels to human-readable reasons."""
    table = _load_exclusion_table()
    if "condition_label" not in table.columns:
        return {}
    table = _scope_rows(table, scope)
    if {"plate", "well_id"}.issubset(table.columns):
        table = table.loc[table["plate"].isna() & table["well_id"].isna()]
    if "reason" not in table.columns:
        table["reason"] = "downstream exclusion"
    return dict(zip(table["condition_label"].astype(str), table["reason"].fillna("").astype(str)))


def annotate_downstream_exclusions(
    df: pd.DataFrame,
    label_col: str = "condition_label",
    scope: str = "all_downstream",
) -> pd.DataFrame:
    """Add downstream-exclusion metadata columns without dropping rows."""
    if label_col not in df.columns:
        return df
    reasons = exclusion_reason_map(scope=scope)
    if not reasons:
        if "exclude_downstream" not in df.columns:
            df["exclude_downstream"] = False
        if "downstream_exclusion_reason" not in df.columns:
            df["downstream_exclusion_reason"] = ""
        return df
    labels = df[label_col].astype(str)
    df = df.copy()
    df["exclude_downstream"] = labels.isin(reasons)
    df["downstream_exclusion_reason"] = labels.map(reasons).fillna("")
    return df
