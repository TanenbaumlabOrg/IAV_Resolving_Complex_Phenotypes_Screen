import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from screen_analysis_summary_loader import (
    append_precomputed_supplement_feature_rows,
    load_summary_df as load_summary_df_with_supplement,
)


H5_MAIN = Path(r".\data\screen_analysis_export_final.h5")
SUMMARY_GROUP = os.environ.get("SCREEN_ANALYSIS_SUMMARY_GROUP", "summary_with_condition_label")
H5_CTX = Path(r".\data\population_context_feature_matrix.h5")
H5_CTX2 = Path(r".\data\population_context_feature_matrix_additional.h5")
ENTRY_PRUNED_POOL_WELLS = Path(r".\data\infection_probability_relaxed_nonhits_nt_np_entry_pruned_reference_pool_wells.csv")
OUT_DIR = Path(r".\data")

CHUNK = 1_000_000
MIN_CELLS_PER_WELL = 10
BASELINE_CONTROLS = {"nt", "NP"}
OUTLIER_BASELINE_WELLS = {(7, 262)}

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
COVARIATES = MORPH_FEATURES + CONTEXT_FEATURES + CONTEXT2_FEATURES


def decode_text(ds) -> list[str]:
    arr = ds[()]
    if arr.ndim != 2:
        raise RuntimeError(f"Unexpected text shape: {arr.shape}")
    return ["".join(chr(c) for c in arr[:, i]).rstrip() for i in range(arr.shape[1])]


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


def load_summary_df(h5: h5py.File, group_name: str) -> pd.DataFrame:
    return load_summary_df_with_supplement(h5, group_name)

def filtered_cells(df: pd.DataFrame) -> pd.DataFrame:
    infected = df["infected_ever"].astype(int) == 1
    onset = pd.to_numeric(df["infected_onset_time"], errors="coerce")
    first = pd.to_numeric(df["first_time_index"], errors="coerce")
    last = pd.to_numeric(df["last_time_index"], errors="coerce")
    plate = pd.to_numeric(df["unique_plate_index"], errors="coerce")
    condition = pd.to_numeric(df["unique_condition_index"], errors="coerce")

    # Plate 7 conditions 254-272 were acquired/tracked from TP6 onward.
    # For infection probability only, count tracks that exist before the TP9
    # inhibitor addition and persist through TP20, ignoring onset timing.
    plate7_relaxed = plate.eq(7) & condition.between(254, 272, inclusive="both")

    standard_keep = (
        first.le(1)
        & last.ge(20)
        & ((~infected) | onset.eq(1) | first.le(onset - 1))
    )
    relaxed_keep = plate7_relaxed & first.le(7) & last.ge(20)
    keep = standard_keep | relaxed_keep

    out = df.loc[keep].copy()
    out["cell_id"] = pd.to_numeric(out["unique_cell_label_all"], errors="coerce").astype(np.int64)
    out["plate"] = pd.to_numeric(out["unique_plate_index"], errors="coerce").astype(np.int64)
    out["well_id"] = pd.to_numeric(out["unique_condition_index"], errors="coerce").astype(np.int64)
    out["infected"] = pd.to_numeric(out["infected_ever"], errors="coerce").fillna(0).astype(int)
    out["onset"] = pd.to_numeric(out["infected_onset_time"], errors="coerce")
    out["last_time"] = pd.to_numeric(out["last_time_index"], errors="coerce")
    out["plate7_relaxed_infection_filter"] = (
        pd.to_numeric(out["unique_plate_index"], errors="coerce").eq(7)
        & pd.to_numeric(out["unique_condition_index"], errors="coerce").between(254, 272, inclusive="both")
    )
    standard_upper = np.where(out["infected"] == 1, out["onset"], np.minimum(out["last_time"], 8))
    relaxed_upper = np.minimum(out["last_time"], 8)
    out["upper_time"] = np.where(out["plate7_relaxed_infection_filter"], relaxed_upper, standard_upper)
    return out


def build_feature_matrix(summary: pd.DataFrame) -> pd.DataFrame:
    selected = summary[
        ["cell_id", "condition_label", "plate", "well_id", "infected", "upper_time"]
    ].drop_duplicates(subset=["cell_id"]).copy()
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
            ("main", h5m["feature_data"], main_names, MORPH_FEATURES),
            ("ctx", h5c[ctx_key], ctx_names, CONTEXT_FEATURES),
            ("ctx2", h5c2[ctx2_key], ctx2_names, CONTEXT2_FEATURES),
        ]

        feature_order = []
        row_index_map = {}
        for block_name, _, names, wanted in blocks:
            pairs = sorted((names.index(name), name) for name in wanted)
            rows = np.array([idx for idx, _ in pairs], dtype=np.int64)
            ordered_names = [name for _, name in pairs]
            row_index_map[block_name] = (rows, ordered_names)
            feature_order.extend(ordered_names)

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
            valid_idx = matched
            if not np.any(valid_idx):
                continue

            obs_cols = np.nonzero(valid_idx)[0]
            cell_pos = idx[valid_idx]
            time_ok = times[valid_idx] <= upper_time[cell_pos]
            if not np.any(time_ok):
                continue

            obs_cols = obs_cols[time_ok]
            cell_pos = cell_pos[time_ok]

            feature_blocks = []
            for block_name, ds, _, _ in blocks:
                rows, _ = row_index_map[block_name]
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
    return append_precomputed_supplement_feature_rows(selected, summary, COVARIATES)


def adjusted_fraction(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    return (k + 0.5) / (n + 1.0)


def is_baseline_outlier(plate: int, well_id: int) -> bool:
    return (int(plate), int(well_id)) in OUTLIER_BASELINE_WELLS


def build_training_map(model_df: pd.DataFrame, pruned_pool_wells: pd.DataFrame) -> dict[int, set[tuple[str, int]]]:
    out = {}
    for plate, grp in pruned_pool_wells.groupby("plate"):
        available = set(zip(grp["condition_label"].astype(str), grp["well_id"].astype(int)))
        present = set(
            zip(
                model_df.loc[model_df["plate"] == int(plate), "condition_label"].astype(str),
                model_df.loc[model_df["plate"] == int(plate), "well_id"].astype(int),
            )
        )
        out[int(plate)] = available & present
    return out


def build_reference_frame(summary: pd.DataFrame, pruned_pool_wells: pd.DataFrame) -> pd.DataFrame:
    well = (
        summary.groupby(["condition_label", "plate", "well_id"], as_index=False)
        .agg(n_cells=("infected", "size"), n_infected=("infected", "sum"))
    )
    well = well.loc[well["n_cells"] >= MIN_CELLS_PER_WELL].copy()
    well["obs_frac"] = well["n_infected"] / well["n_cells"]
    well["adj_frac"] = adjusted_fraction(well["n_infected"].to_numpy(), well["n_cells"].to_numpy())

    pool_ref_base = well.merge(
        pruned_pool_wells[["plate", "well_id", "condition_label"]],
        on=["plate", "well_id", "condition_label"],
        how="inner",
    )
    pool_ref = (
        pool_ref_base.groupby("plate", as_index=False)
        .agg(
            ref_n_cells=("n_cells", "sum"),
            ref_n_infected=("n_infected", "sum"),
            ref_obs_frac=("obs_frac", "mean"),
        )
    )
    pool_ref["ref_adj_frac"] = adjusted_fraction(pool_ref["ref_n_infected"].to_numpy(), pool_ref["ref_n_cells"].to_numpy())
    return well, pool_ref


def fit_rf_per_plate(model_df: pd.DataFrame, covariates: list[str], training_map: dict[int, set[tuple[str, int]]], pred_col: str):
    model_df[pred_col] = np.nan
    rows = []
    for plate, plate_df in model_df.groupby("plate"):
        train_keys = training_map.get(int(plate), set())
        train_mask = [(str(c), int(w)) in train_keys for c, w in zip(plate_df["condition_label"], plate_df["well_id"])]
        train = plate_df.loc[train_mask].copy()
        if train["infected"].nunique() < 2 or train.shape[0] < 40:
            continue
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=20,
            random_state=0,
            n_jobs=-1,
        )
        clf.fit(train[covariates].to_numpy(dtype=float), train["infected"].to_numpy(dtype=int))
        model_df.loc[plate_df.index, pred_col] = clf.predict_proba(plate_df[covariates].to_numpy(dtype=float))[:, 1]
        rows.append(
            {
                "plate": int(plate),
                "n_train_cells": int(train.shape[0]),
                "n_train_wells": int(train["well_id"].nunique()),
                "infected_fraction_train": float(train["infected"].mean()),
            }
        )
    return model_df.loc[model_df[pred_col].notna()].copy(), pd.DataFrame(rows)


def build_results(df_cells: pd.DataFrame, pred_col: str, ref_df: pd.DataFrame, train_map: dict[int, set[tuple[str, int]]]) -> pd.DataFrame:
    well_df = (
        df_cells.groupby(["condition_label", "plate", "well_id"], as_index=False)
        .agg(
            n_cells=("infected", "size"),
            n_infected=("infected", "sum"),
            obs_frac=("infected", "mean"),
            pred_frac=(pred_col, "mean"),
        )
    )
    well_df = well_df.loc[well_df["n_cells"] >= MIN_CELLS_PER_WELL].copy()
    well_df["adj_frac"] = adjusted_fraction(well_df["n_infected"].to_numpy(), well_df["n_cells"].to_numpy())
    well_df["corrected_frac"] = well_df["obs_frac"] - well_df["pred_frac"]

    ref_mask = [
        (str(c), int(w)) in train_map.get(int(p), set())
        for c, p, w in zip(well_df["condition_label"], well_df["plate"], well_df["well_id"])
    ]
    ref_corrected = (
        well_df.loc[ref_mask]
        .groupby("plate", as_index=False)
        .agg(ref_corrected_frac=("corrected_frac", "mean"))
    )
    well_df = well_df.merge(ref_df, on="plate", how="left")
    well_df = well_df.merge(ref_corrected, on="plate", how="left")
    well_df["raw_log2fc_vs_entry_pruned_pool"] = np.log2(well_df["adj_frac"] / well_df["ref_adj_frac"])
    well_df["corrected_delta_vs_entry_pruned_pool"] = well_df["corrected_frac"] - well_df["ref_corrected_frac"]
    return well_df


def main() -> None:
    pruned_pool_wells = pd.read_csv(ENTRY_PRUNED_POOL_WELLS)
    pruned_pool_wells = pruned_pool_wells.loc[~pruned_pool_wells["exclude_ref_outlier"]].copy()
    pruned_pool_wells = pruned_pool_wells.rename(columns={"well": "well_id"})

    with h5py.File(H5_MAIN, "r") as h5:
        summary = load_summary_df(h5, SUMMARY_GROUP)
    summary = filtered_cells(summary)
    cell_df = build_feature_matrix(summary)
    model_df = cell_df.dropna(subset=COVARIATES + ["infected"]).copy()

    train_map = build_training_map(model_df, pruned_pool_wells)
    _, ref_df = build_reference_frame(summary, pruned_pool_wells)
    modeled, train_summary = fit_rf_per_plate(model_df.copy(), COVARIATES, train_map, "pred_prob_rf_t1_t20")
    result = build_results(modeled, "pred_prob_rf_t1_t20", ref_df, train_map)

    result.to_csv(OUT_DIR / "covariate_delta_entry_pruned_pool_rf_no_intensity_t1_t20_well_level.csv", index=False)
    train_summary.to_csv(OUT_DIR / "covariate_delta_entry_pruned_pool_rf_no_intensity_t1_t20_training_summary.csv", index=False)

    gene_summary = (
        result.groupby("condition_label", as_index=False)
        .agg(
            mean_raw=("raw_log2fc_vs_entry_pruned_pool", "mean"),
            sd_raw=("raw_log2fc_vs_entry_pruned_pool", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            mean_corrected=("corrected_delta_vs_entry_pruned_pool", "mean"),
            sd_corrected=("corrected_delta_vs_entry_pruned_pool", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            n_wells=("well_id", "size"),
            n_plates=("plate", "nunique"),
            total_cells=("n_cells", "sum"),
        )
        .sort_values("mean_corrected")
        .reset_index(drop=True)
    )
    gene_summary.to_csv(OUT_DIR / "covariate_delta_entry_pruned_pool_rf_no_intensity_t1_t20_gene_summary.csv", index=False)

    controls = result.loc[result["condition_label"].isin(["nt", "NP", "wt", "3xwt", "BafA"])].copy()

    lines = [
        "# Entry-Pruned RF No-Intensity With T1-to-T20 Filter",
        "",
        "Pending review.",
        "",
        "## Filters",
        "- cells must be present from `T1`",
        "- cells must survive to at least `T20`",
        "- infected cells must still satisfy the pre-infection-history rule",
        "- well-level contributions with fewer than `10` cells are excluded",
        "",
        "## Training summary",
        "```text",
        train_summary.to_string(index=False),
        "```",
        "",
        "## Control wells",
        "```text",
        controls[[
            "condition_label",
            "plate",
            "well_id",
            "n_cells",
            "obs_frac",
            "raw_log2fc_vs_entry_pruned_pool",
            "corrected_delta_vs_entry_pruned_pool",
        ]].sort_values(["plate", "well_id"]).to_string(index=False),
        "```",
    ]
    (OUT_DIR / "ENTRY_PRUNED_RF_NO_INTENSITY_T1_T20_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")

    print(train_summary.to_string(index=False))
    print()
    print(
        controls[[
            "condition_label",
            "plate",
            "well_id",
            "n_cells",
            "obs_frac",
            "raw_log2fc_vs_entry_pruned_pool",
            "corrected_delta_vs_entry_pruned_pool",
        ]].sort_values(["plate", "well_id"]).to_string(index=False)
    )


if __name__ == "__main__":
    main()
