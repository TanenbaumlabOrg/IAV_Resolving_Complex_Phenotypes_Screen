from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(r".")
H5_MAIN = ROOT / "data" / "screen_analysis_export_final.h5"
SUMMARY_GROUP = os.environ.get("SCREEN_ANALYSIS_SUMMARY_GROUP", "summary_with_condition_label")
H5_CTX = ROOT / "data" / "population_context_feature_matrix.h5"
H5_CTX2 = ROOT / "data" / "population_context_feature_matrix_additional.h5"
OUT_DIR = ROOT / "data"

OUT_CELLS = OUT_DIR / "export_probability_covariate_screen_nt_wt_selected_cells.csv"
OUT_WELL = OUT_DIR / "export_probability_covariate_screen_nt_wt_well_level.csv"
OUT_SUMMARY = OUT_DIR / "export_probability_covariate_screen_nt_wt_summary.csv"
OUT_PLATE = OUT_DIR / "export_probability_covariate_screen_nt_wt_plate_details.csv"
OUT_MD = OUT_DIR / "EXPORT_PROBABILITY_COVARIATE_SCREEN_NT_WT.md"

CHUNK = 1_000_000
MIN_LIFESPAN = 40
MAX_INF_TP = 8
MIN_TRAIN_CELLS = 120
MIN_WELL_CELLS = 5
CONTROL_LABELS = {"nt", "wt"}
EPS = 1e-6

PHASE_FEATURE = "cell_cycle_phase_intensity2_gmm"
LOAD_FEATURE = "feature43_max_pre9"

MORPH_FEATURES = [
    "area_nucleus",
    "area_bbox_nucleus",
    "equivalent_diameter_area_nucleus",
    "perimeter_nucleus",
    "solidity_nucleus",
    "extent_nucleus",
]
CONTEXT_FEATURES = [
    "nn_distance_context",
    "local_density_k10_context",
    "crowding_count_r50_context",
    "crowding_count_r100_context",
    "crowding_count_r200_context",
    "local_cell_crowding_r100_context",
    "gaussian_density_sigma20_context",
    "gaussian_density_sigma50_context",
    "gaussian_density_sigma100_context",
    "near_edge_40px_context",
]
CONTEXT2_FEATURES = [
    "frame_cell_count_context",
    "local_fraction_r100_context",
]
BASE_COVARS = MORPH_FEATURES + CONTEXT_FEATURES + CONTEXT2_FEATURES


def decode_text(ds) -> list[str]:
    arr = ds[()]
    if arr.ndim != 2:
        raise RuntimeError(f"Unexpected text shape: {arr.shape}")
    return ["".join(chr(int(c)) for c in arr[:, i]).rstrip().replace("\x00", "") for i in range(arr.shape[1])]


def find_variable_name_dataset(h5: h5py.File) -> str:
    for key in h5.keys():
        if "variable_names" in key:
            return key
    raise RuntimeError(f"Could not find variable-name dataset. Keys: {list(h5.keys())}")


def find_feature_data_dataset(h5: h5py.File) -> str:
    for key in h5.keys():
        if "feature_data" in key:
            return key
    raise RuntimeError(f"Could not find feature-data dataset. Keys: {list(h5.keys())}")


def load_summary_df() -> pd.DataFrame:
    with h5py.File(H5_MAIN, "r") as h5:
        grp = h5[SUMMARY_GROUP]
        cols = decode_text(grp["__column_names__"])
        needed = [
            "condition_label",
            "unique_plate_index",
            "unique_condition_index",
            "unique_cell_label_all",
            "infected_ever",
            "replicating_ever",
            "exporting_ever",
            "infected_onset_time",
            "replicating_onset_time",
            "exporting_onset_time",
            "time_rep_minus_inf",
            "time_exp_minus_inf",
            "time_exp_minus_rep",
            "first_time_index",
            "last_time_index",
            LOAD_FEATURE,
            PHASE_FEATURE,
        ]
        missing = [name for name in needed if name not in cols]
        if missing:
            raise RuntimeError(f"Missing expected summary columns: {missing}")
        data = {}
        for col in needed:
            arr = grp[col][()]
            if arr.dtype == np.uint16:
                data[col] = decode_text(grp[col])
            else:
                data[col] = np.squeeze(arr)
    return pd.DataFrame(data)


def add_basic_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["condition_label_lower"] = out["condition_label"].str.lower()
    out["plate"] = pd.to_numeric(out["unique_plate_index"], errors="coerce").astype(np.int64)
    out["well_id"] = pd.to_numeric(out["unique_condition_index"], errors="coerce").astype(np.int64)
    out["cell_id"] = pd.to_numeric(out["unique_cell_label_all"], errors="coerce").astype(np.int64)
    numeric = [
        "infected_ever",
        "replicating_ever",
        "exporting_ever",
        "infected_onset_time",
        "replicating_onset_time",
        "exporting_onset_time",
        "time_rep_minus_inf",
        "time_exp_minus_inf",
        "time_exp_minus_rep",
        "first_time_index",
        "last_time_index",
        LOAD_FEATURE,
        PHASE_FEATURE,
    ]
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["lifespan"] = out["last_time_index"] - out["first_time_index"] + 1
    out["log2_load"] = np.log2(np.maximum(out[LOAD_FEATURE].astype(float), 1.0))
    return out


def add_well_level_covariates(df: pd.DataFrame) -> pd.DataFrame:
    eligible_life = df.loc[df["lifespan"] >= MIN_LIFESPAN].copy()
    infected_pool = eligible_life.loc[
        (eligible_life["infected_ever"] == 1)
        & eligible_life["infected_onset_time"].notna()
        & (eligible_life["infected_onset_time"] <= MAX_INF_TP)
    ].copy()

    infected_fraction = (
        eligible_life.groupby(["plate", "well_id"], as_index=False)
        .agg(well_infected_fraction=("infected_ever", "mean"), well_lifespan_pool_n=("infected_ever", "size"))
    )
    replication_fraction = (
        infected_pool.groupby(["plate", "well_id"], as_index=False)
        .agg(well_replication_fraction=("replicating_ever", "mean"), well_infected_pool_n=("replicating_ever", "size"))
    )
    out = df.merge(infected_fraction, on=["plate", "well_id"], how="left")
    out = out.merge(replication_fraction, on=["plate", "well_id"], how="left")
    return out


def filter_selected_cells(df: pd.DataFrame) -> pd.DataFrame:
    pre_inf_ok = (df["infected_onset_time"] <= 2) | ((df["infected_onset_time"] - df["first_time_index"]) >= 2)
    selected = df.loc[
        df["condition_label_lower"].isin(CONTROL_LABELS)
        & (df["lifespan"] >= MIN_LIFESPAN)
        & (df["infected_ever"] == 1)
        & (df["replicating_ever"] == 1)
        & df["infected_onset_time"].notna()
        & df["replicating_onset_time"].notna()
        & (df["infected_onset_time"] <= MAX_INF_TP)
        & pre_inf_ok
        & df["exporting_ever"].notna()
        & df[LOAD_FEATURE].notna()
    ].copy()
    selected["exporting_ever"] = selected["exporting_ever"].astype(int)
    selected["upper_time"] = selected["infected_onset_time"]
    return selected


def build_preinfection_feature_matrix(summary: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "cell_id",
        "condition_label",
        "condition_label_lower",
        "plate",
        "well_id",
        "upper_time",
        "exporting_ever",
        "log2_load",
        "infected_onset_time",
        "replicating_onset_time",
        "time_rep_minus_inf",
        PHASE_FEATURE,
        "well_infected_fraction",
        "well_replication_fraction",
        "well_lifespan_pool_n",
        "well_infected_pool_n",
    ]
    for optional_col in ["plate_max_time_index", "available_tp_after_replication"]:
        if optional_col in summary.columns:
            keep.append(optional_col)
    selected = summary[keep].drop_duplicates(subset=["cell_id"]).copy()
    selected = selected.sort_values("cell_id").reset_index(drop=True)

    sorted_cell_ids = selected["cell_id"].to_numpy(dtype=np.int64)
    upper_time = selected["upper_time"].to_numpy(dtype=float)

    with h5py.File(H5_MAIN, "r") as h5m, h5py.File(H5_CTX, "r") as h5c, h5py.File(H5_CTX2, "r") as h5c2:
        main_names = decode_text(h5m["variable_names"])
        ctx_names = decode_text(h5c[find_variable_name_dataset(h5c)])
        ctx2_names = decode_text(h5c2[find_variable_name_dataset(h5c2)])
        ctx_key = find_feature_data_dataset(h5c)
        ctx2_key = find_feature_data_dataset(h5c2)
        blocks = [
            (h5m["feature_data"], main_names, MORPH_FEATURES),
            (h5c[ctx_key], ctx_names, CONTEXT_FEATURES),
            (h5c2[ctx2_key], ctx2_names, CONTEXT2_FEATURES),
        ]

        block_rows = []
        feature_order = []
        for _, names, wanted in blocks:
            pairs = sorted((names.index(name), name) for name in wanted)
            block_rows.append(np.array([idx for idx, _ in pairs], dtype=np.int64))
            feature_order.extend([name for _, name in pairs])

        sums = np.zeros((selected.shape[0], len(feature_order)), dtype=np.float64)
        counts = np.zeros(selected.shape[0], dtype=np.int64)
        cell_ds = h5m["unique_cell_label_all"]
        time_ds = h5m["time_index"]
        n_obs = cell_ds.shape[1]

        for start in range(0, n_obs, CHUNK):
            end = min(start + CHUNK, n_obs)
            cell_ids = np.squeeze(cell_ds[:, start:end]).astype(np.int64)
            times = np.squeeze(time_ds[:, start:end]).astype(float)
            idx = np.searchsorted(sorted_cell_ids, cell_ids)
            valid_idx = idx < sorted_cell_ids.size
            matched = np.zeros_like(valid_idx, dtype=bool)
            matched[valid_idx] = sorted_cell_ids[idx[valid_idx]] == cell_ids[valid_idx]
            if not np.any(matched):
                continue

            obs_cols = np.nonzero(matched)[0]
            cell_pos = idx[matched]
            time_ok = times[matched] <= upper_time[cell_pos]
            if not np.any(time_ok):
                continue
            obs_cols = obs_cols[time_ok]
            cell_pos = cell_pos[time_ok]

            feature_blocks = []
            for (ds, _, _), rows in zip(blocks, block_rows):
                feature_blocks.append(ds[rows, start:end].astype(np.float64))
            feat_chunk = np.vstack(feature_blocks)
            good = np.all(np.isfinite(feat_chunk[:, obs_cols]), axis=0)
            if not np.any(good):
                continue
            obs_cols = obs_cols[good]
            cell_pos = cell_pos[good]
            for j in range(len(feature_order)):
                np.add.at(sums[:, j], cell_pos, feat_chunk[j, obs_cols])
            np.add.at(counts, cell_pos, 1)

    valid = counts > 0
    selected = selected.loc[valid].copy().reset_index(drop=True)
    means = sums[valid] / counts[valid, None]
    for j, name in enumerate(feature_order):
        selected[name] = means[:, j]
    return selected


def add_phase_dummies(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    phase = out[PHASE_FEATURE]
    out["phase_g1"] = (phase == 1.0).astype(float)
    out["phase_mid"] = (phase == 1.5).astype(float)
    out["phase_g2"] = (phase == 2.0).astype(float)
    return out


def summarize_well_spans(well: pd.DataFrame, value_col: str) -> tuple[float, float, float]:
    plate_spans = []
    group_spans = []
    group_abs = []
    for _, grp in well.groupby("plate", sort=True):
        if len(grp) > 1:
            plate_spans.append(float(grp[value_col].max() - grp[value_col].min()))
        group_means = grp.groupby("condition_label_lower")[value_col].mean()
        if len(group_means) > 1:
            span = float(group_means.max() - group_means.min())
            group_spans.append(span)
            group_abs.append(abs(float(group_means.get("wt", np.nan) - group_means.get("nt", np.nan))))
    return float(np.nanmean(plate_spans)), float(np.nanmean(group_spans)), float(np.nanmean(group_abs))


def make_raw_well(feature_df: pd.DataFrame) -> pd.DataFrame:
    well = (
        feature_df.groupby(["condition_label", "condition_label_lower", "plate", "well_id"], as_index=False)
        .agg(
            n_cells=("exporting_ever", "size"),
            n_exporting=("exporting_ever", "sum"),
            observed_export_fraction=("exporting_ever", "mean"),
            mean_log2_load=("log2_load", "mean"),
            mean_infection_tp=("infected_onset_time", "mean"),
            mean_replication_tp=("replicating_onset_time", "mean"),
            mean_rep_delay=("time_rep_minus_inf", "mean"),
            mean_well_infected_fraction=("well_infected_fraction", "mean"),
            mean_well_replication_fraction=("well_replication_fraction", "mean"),
        )
    )
    return well.loc[well["n_cells"] >= MIN_WELL_CELLS].copy()


def fit_predict_plate_model(
    feature_df: pd.DataFrame,
    model_name: str,
    predictors: list[str],
    kind: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_frames = []
    plate_rows = []
    for plate, grp in feature_df.groupby("plate", sort=True):
        sub = grp.dropna(subset=predictors + ["exporting_ever"]).copy()
        if len(sub) < MIN_TRAIN_CELLS or sub["exporting_ever"].nunique() < 2:
            plate_rows.append(
                {
                    "model": model_name,
                    "plate": int(plate),
                    "n_train_cells": int(len(sub)),
                    "n_wells": int(grp["well_id"].nunique()),
                    "export_fraction_train": float(sub["exporting_ever"].mean()) if len(sub) else np.nan,
                    "train_score": np.nan,
                    "fit_status": "too_few_cells_or_no_variation",
                }
            )
            continue

        X = sub[predictors].to_numpy(dtype=float)
        y = sub["exporting_ever"].to_numpy(dtype=int)
        if kind == "logistic":
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=0),
            )
        elif kind == "rf":
            model = RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=20,
                random_state=0,
                n_jobs=-1,
            )
        else:
            raise ValueError(f"Unknown model kind: {kind}")
        model.fit(X, y)

        tmp = grp.dropna(subset=predictors).copy()
        if tmp.empty:
            continue
        tmp["predicted_export_probability"] = model.predict_proba(tmp[predictors].to_numpy(dtype=float))[:, 1]
        tmp["model"] = model_name
        tmp["residual_observed_minus_expected"] = tmp["exporting_ever"] - tmp["predicted_export_probability"]
        pred_frames.append(
            tmp[
                [
                    "model",
                    "condition_label",
                    "condition_label_lower",
                    "plate",
                    "well_id",
                    "cell_id",
                    "exporting_ever",
                    "predicted_export_probability",
                    "residual_observed_minus_expected",
                ]
            ]
        )
        plate_rows.append(
            {
                "model": model_name,
                "plate": int(plate),
                "n_train_cells": int(len(sub)),
                "n_wells": int(grp["well_id"].nunique()),
                "export_fraction_train": float(sub["exporting_ever"].mean()),
                "train_score": float(model.score(X, y)),
                "fit_status": "ok",
            }
        )

    if not pred_frames:
        return pd.DataFrame(), pd.DataFrame(plate_rows)
    return pd.concat(pred_frames, ignore_index=True), pd.DataFrame(plate_rows)


def aggregate_model_wells(pred_df: pd.DataFrame) -> pd.DataFrame:
    if pred_df.empty:
        return pd.DataFrame()
    well = (
        pred_df.groupby(["model", "condition_label", "condition_label_lower", "plate", "well_id"], as_index=False)
        .agg(
            n_cells=("exporting_ever", "size"),
            n_exporting=("exporting_ever", "sum"),
            observed_export_fraction=("exporting_ever", "mean"),
            expected_export_fraction=("predicted_export_probability", "mean"),
            residual_observed_minus_expected=("residual_observed_minus_expected", "mean"),
        )
    )
    well = well.loc[well["n_cells"] >= MIN_WELL_CELLS].copy()
    return well


def main() -> None:
    summary = add_basic_columns(load_summary_df())
    summary = add_well_level_covariates(summary)
    selected = filter_selected_cells(summary)
    feature_df = add_phase_dummies(build_preinfection_feature_matrix(selected))
    feature_df.to_csv(OUT_CELLS, index=False)

    raw_well = make_raw_well(feature_df)
    raw_well["model"] = "raw"
    raw_well["expected_export_fraction"] = np.nan
    raw_well["residual_observed_minus_expected"] = raw_well["observed_export_fraction"]

    model_specs = [
        ("load_logistic", ["log2_load"], "logistic"),
        ("infection_timing_logistic", ["infected_onset_time"], "logistic"),
        ("replication_timing_logistic", ["replicating_onset_time", "time_rep_minus_inf"], "logistic"),
        ("cell_cycle_logistic", ["phase_g1", "phase_mid", "phase_g2"], "logistic"),
        ("no_intensity_rf", BASE_COVARS, "rf"),
        ("load_plus_cell_cycle_logistic", ["log2_load", "phase_g1", "phase_mid", "phase_g2"], "logistic"),
        ("load_plus_rep_timing_logistic", ["log2_load", "replicating_onset_time", "time_rep_minus_inf"], "logistic"),
        ("load_plus_phase_plus_rep_timing_logistic", ["log2_load", "phase_g1", "phase_mid", "phase_g2", "replicating_onset_time", "time_rep_minus_inf"], "logistic"),
        ("load_plus_no_intensity_rf", ["log2_load"] + BASE_COVARS, "rf"),
        ("bio_core_plus_no_intensity_rf", ["log2_load", "phase_g1", "phase_mid", "phase_g2", "infected_onset_time", "replicating_onset_time", "time_rep_minus_inf"] + BASE_COVARS, "rf"),
        ("well_level_fractions_logistic", ["well_infected_fraction", "well_replication_fraction"], "logistic"),
        ("bio_core_plus_well_fractions_logistic", ["log2_load", "phase_g1", "phase_mid", "phase_g2", "infected_onset_time", "replicating_onset_time", "time_rep_minus_inf", "well_infected_fraction", "well_replication_fraction"], "logistic"),
    ]

    all_wells = [raw_well]
    all_plate = []
    summary_rows = []

    raw_span, raw_group_span, raw_wt_nt_abs = summarize_well_spans(raw_well, "observed_export_fraction")
    summary_rows.append(
        {
            "model": "raw",
            "predictors": "",
            "kind": "none",
            "n_plates_fit": int(raw_well["plate"].nunique()),
            "mean_well_span": raw_span,
            "mean_group_span": raw_group_span,
            "mean_abs_wt_minus_nt": raw_wt_nt_abs,
            "delta_well_span_vs_raw": 0.0,
            "delta_group_span_vs_raw": 0.0,
            "mean_train_score": np.nan,
            "status": "baseline",
            "risk_note": "uncorrected",
        }
    )

    for model_name, predictors, kind in model_specs:
        pred_df, plate_df = fit_predict_plate_model(feature_df, model_name, predictors, kind)
        all_plate.append(plate_df)
        if pred_df.empty:
            summary_rows.append(
                {
                    "model": model_name,
                    "predictors": ";".join(predictors),
                    "kind": kind,
                    "n_plates_fit": 0,
                    "mean_well_span": np.nan,
                    "mean_group_span": np.nan,
                    "mean_abs_wt_minus_nt": np.nan,
                    "delta_well_span_vs_raw": np.nan,
                    "delta_group_span_vs_raw": np.nan,
                    "mean_train_score": np.nan,
                    "status": "no_fit",
                    "risk_note": "",
                }
            )
            continue
        well = aggregate_model_wells(pred_df)
        all_wells.append(well)
        span, group_span, wt_nt_abs = summarize_well_spans(well, "residual_observed_minus_expected")
        ok_plates = int(plate_df.loc[plate_df["fit_status"] == "ok", "plate"].nunique())
        risk = ""
        if "well_infected_fraction" in predictors or "well_replication_fraction" in predictors:
            risk = "well-level phenotype covariate; useful diagnostic but higher risk of overcorrection"
        elif kind == "rf" and len(predictors) > 8:
            risk = "flexible high-dimensional model; useful diagnostic but less mechanistically clean"
        elif "log2_load" in predictors or "time_rep_minus_inf" in predictors or "phase_g1" in predictors:
            risk = "biologically interpretable"
        summary_rows.append(
            {
                "model": model_name,
                "predictors": ";".join(predictors),
                "kind": kind,
                "n_plates_fit": ok_plates,
                "mean_well_span": span,
                "mean_group_span": group_span,
                "mean_abs_wt_minus_nt": wt_nt_abs,
                "delta_well_span_vs_raw": span - raw_span,
                "delta_group_span_vs_raw": group_span - raw_group_span,
                "mean_train_score": float(plate_df.loc[plate_df["fit_status"] == "ok", "train_score"].mean()),
                "status": "ok" if ok_plates else "no_ok_plates",
                "risk_note": risk,
            }
        )

    well_out = pd.concat(all_wells, ignore_index=True, sort=False)
    well_out.to_csv(OUT_WELL, index=False)
    plate_out = pd.concat(all_plate, ignore_index=True, sort=False) if all_plate else pd.DataFrame()
    plate_out.to_csv(OUT_PLATE, index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(["mean_well_span", "mean_group_span"], na_position="last").reset_index(drop=True)
    summary_df.to_csv(OUT_SUMMARY, index=False)

    top = summary_df.loc[summary_df["model"] != "raw"].head(6)
    pooled = (
        feature_df.groupby("condition_label_lower", as_index=False)
        .agg(n_cells=("exporting_ever", "size"), export_fraction=("exporting_ever", "mean"))
    )
    per_plate_counts = (
        feature_df.groupby(["plate", "condition_label_lower"], as_index=False)
        .agg(n_cells=("exporting_ever", "size"), export_fraction=("exporting_ever", "mean"))
    )

    md = f"""# Export Probability Covariate Screen (`nt`/`wt` controls only)

## Setup

- phenotype: `exporting_ever`
- denominator: cells with reported infection and replication onset, i.e. replicated infected cells eligible for export
- controls used for fitting/evaluation: `nt`, `wt`
- explicitly excluded for this pass: `3xwt`
- filters:
  - lifespan >= `{MIN_LIFESPAN}` time points
  - infected by `TP{MAX_INF_TP}`
  - infection onset and replication onset are both reported
  - cell existed at least 2 TP before infection, except infections at TP1/TP2
- models are fit per plate and applied to the same plate
- spread is reported as well-level residual spread after correction: observed export fraction minus expected export probability

## Selected population

- selected cells: `{len(feature_df)}`
- selected control wells: `{raw_well['well_id'].nunique()}`

### Overall `nt`/`wt`

{pooled.to_string(index=False)}

### Per-plate `nt`/`wt`

{per_plate_counts.to_string(index=False)}

## Best spread reducers

{top[['model', 'kind', 'mean_well_span', 'mean_group_span', 'mean_abs_wt_minus_nt', 'delta_well_span_vs_raw', 'risk_note']].to_string(index=False)}

## Full model comparison

{summary_df[['model', 'kind', 'n_plates_fit', 'mean_well_span', 'mean_group_span', 'mean_abs_wt_minus_nt', 'delta_well_span_vs_raw', 'mean_train_score', 'risk_note']].to_string(index=False)}

## Interpretation guide

- Prefer covariates that reduce `mean_well_span` and `mean_abs_wt_minus_nt` without needing well-level phenotype covariates.
- `log2_load`, cell-cycle phase, infection/replication timing are biologically interpretable candidates.
- no-intensity morphology/context random-forest models are useful as diagnostics, but less attractive if they only modestly outperform simpler biology-first models.
- well infected fraction and well replication fraction are included as stress tests; if they help strongly, that flags confounding but they are riskier to include directly because they can absorb biology.
"""
    OUT_MD.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
