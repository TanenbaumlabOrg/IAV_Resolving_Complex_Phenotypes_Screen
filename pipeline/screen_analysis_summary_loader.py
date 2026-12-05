from __future__ import annotations

import os
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
from downstream_exclusions import annotate_downstream_exclusions

RAN_SUPPLEMENT_GROUP = "targeted_insertions/RAN_20260223_condition10"
UPDATED_SUMMARY_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi"


def decode_text_dataset(ds: h5py.Dataset) -> list[str]:
    arr = ds[()]
    if arr.dtype.kind in {"S", "O", "U"}:
        return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in np.ravel(arr)]
    if arr.ndim != 2:
        raise RuntimeError(f"Unexpected text dataset shape {arr.shape} for {ds.name}")
    return ["".join(chr(int(c)) for c in arr[:, i] if int(c) > 0).strip() for i in range(arr.shape[1])]


def load_hdf_table(group: h5py.Group) -> pd.DataFrame:
    cols = decode_text_dataset(group["__column_names__"])
    if not cols:
        return pd.DataFrame()
    data: dict[str, object] = {}
    n_rows: int | None = None
    for col in cols:
        arr = group[col][()]
        if arr.dtype.kind in {"S", "O", "U"}:
            vals = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in np.ravel(arr)]
        elif arr.dtype == np.uint16 and arr.ndim == 2:
            vals = decode_text_dataset(group[col])
        else:
            vals = np.ravel(np.squeeze(arr))
        if n_rows is None:
            n_rows = len(vals)
        elif len(vals) != n_rows:
            raise RuntimeError(f"Column {col} has {len(vals)} rows, expected {n_rows}")
        data[col] = vals
    return pd.DataFrame(data)


def should_include_ran(include_ran: bool | None = None) -> bool:
    if include_ran is not None:
        return bool(include_ran)
    value = os.environ.get("SCREEN_ANALYSIS_INCLUDE_RAN_SUPPLEMENT", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


def load_ran_cell_summary(h5: h5py.File) -> pd.DataFrame:
    if RAN_SUPPLEMENT_GROUP not in h5:
        return pd.DataFrame()
    group = h5[RAN_SUPPLEMENT_GROUP]
    if "cell_summary" not in group:
        return pd.DataFrame()
    ran = load_hdf_table(group["cell_summary"])
    if ran.empty:
        return ran
    ran["source_supplement"] = "RAN_20260223_condition10"
    ran["is_targeted_supplement"] = True
    return ran


def load_summary_df(h5: h5py.File, group_name: str, include_ran: bool | None = None) -> pd.DataFrame:
    base = load_hdf_table(h5[group_name])
    if "source_supplement" not in base.columns:
        base["source_supplement"] = ""
    if "is_targeted_supplement" not in base.columns:
        base["is_targeted_supplement"] = False
    if not should_include_ran(include_ran):
        return annotate_downstream_exclusions(base)
    if group_name != UPDATED_SUMMARY_GROUP:
        return annotate_downstream_exclusions(base)
    ran = load_ran_cell_summary(h5)
    if ran.empty:
        return annotate_downstream_exclusions(base)
    all_cols = list(base.columns)
    for col in ran.columns:
        if col not in all_cols:
            all_cols.append(col)
    return annotate_downstream_exclusions(pd.concat([base.reindex(columns=all_cols), ran.reindex(columns=all_cols)], ignore_index=True, sort=False))


def append_precomputed_supplement_feature_rows(
    feature_cells: pd.DataFrame,
    filtered_summary: pd.DataFrame,
    covariates: Iterable[str],
) -> pd.DataFrame:
    """Append supplement rows whose covariates were precomputed in cell_summary.

    This is used by feature builders that otherwise aggregate observation-level
    covariates from the fixed root HDF5 arrays, where supplemental rows are not
    present.
    """
    if "is_targeted_supplement" not in filtered_summary.columns:
        return feature_cells
    covariates = list(covariates)
    flag = filtered_summary["is_targeted_supplement"].fillna(False)
    if flag.dtype == object:
        flag = flag.astype(str).str.lower().isin({"1", "1.0", "true", "yes"})
    else:
        flag = pd.to_numeric(flag, errors="coerce").fillna(0) != 0
    ran = filtered_summary.loc[flag].copy()
    if ran.empty:
        return feature_cells
    required = ["cell_id", "condition_label", "plate", "well_id", "infected", "upper_time"] + covariates
    optional = [col for col in ["well_frame_cell_count_context"] if col in ran.columns and col not in required]
    missing = [col for col in required if col not in ran.columns]
    if missing:
        raise RuntimeError("RAN supplement is missing precomputed feature columns: " + ", ".join(missing))
    ran_features = ran[required + optional].copy()
    ran_features = ran_features.dropna(subset=covariates)
    if ran_features.empty:
        return feature_cells
    for col in feature_cells.columns:
        if col not in ran_features.columns:
            ran_features[col] = np.nan
    for col in ran_features.columns:
        if col not in feature_cells.columns:
            feature_cells[col] = np.nan
    return pd.concat([feature_cells, ran_features[feature_cells.columns]], ignore_index=True, sort=False)



