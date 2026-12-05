from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(r".")
H5_PATH = ROOT / "data" / "interferon_second_round_with_gene_names.h5"
OUT_DIR = ROOT / "R02"
SUMMARY_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi"

CHUNK = 750_000
MINUTES_PER_TP = 15.0
EPS = 1e-6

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
NO_INTENSITY_COVARS = MORPH_FEATURES + CONTEXT_FEATURES + CONTEXT2_FEATURES

INFECTION_CONTROLS = {"nt", "np"}
REPLICATION_CONTROLS = {"nt", "wt", "3xwt"}
EXPORT_CONTROLS = {"nt", "wt"}

CONTROL_COLORS_INFECTION = {
    "nt": "#2a9d8f",
    "np": "#2a9d8f",
    "wt": "#577590",
    "3xwt": "#355070",
    "bafa": "#7f5539",
}
CONTROL_COLORS_DOWNSTREAM = {
    "nt": "#2a9d8f",
    "wt": "#577590",
    "3xwt": "#355070",
    "bafa": "#7f5539",
}
SCREEN_COLOR = "#8d99ae"
MEAN_EDGE = "black"
LOW50_COLOR = "#8d99ae"
LOW20_COLOR = "#d62828"
PURPLE_CROSS = "#7b2cbf"


def decode_text_dataset(ds: h5py.Dataset) -> list[str]:
    arr = ds[()]
    if arr.ndim != 2:
        raise RuntimeError(f"Unexpected string matrix shape {arr.shape} for {ds.name}")
    return ["".join(chr(int(c)) for c in arr[:, i] if c > 0).strip() for i in range(arr.shape[1])]


def load_summary_df(h5: h5py.File, group_name: str) -> pd.DataFrame:
    grp = h5[group_name]
    cols = decode_text_dataset(grp["__column_names__"])
    n_rows = int(np.squeeze(grp[cols[0]][()]).shape[0])
    data: dict[str, object] = {}
    for col in cols:
        arr = grp[col][()]
        if arr.dtype == np.uint16:
            data[col] = decode_text_dataset(grp[col])
            continue
        arr = np.squeeze(arr)
        if arr.shape[0] != n_rows:
            raise RuntimeError(f"Column {col} has unexpected shape {arr.shape}")
        data[col] = arr
    return pd.DataFrame(data)


def load_condition_decoder(h5: h5py.File) -> pd.DataFrame:
    grp = h5["condition_decoder"]
    return pd.DataFrame(
        {
            "well_id": np.ravel(grp["condition_index"][()]).astype(int),
            "plate": np.ravel(grp["unique_plate_index"][()]).astype(int),
            "decoder_condition_label": decode_text_dataset(grp["condition_label"]),
            "decoder_gene": decode_text_dataset(grp["gene"]),
            "pos_imaging": np.ravel(grp["pos_imaging"][()]).astype(float),
            "ifn": np.ravel(grp["IFN"][()]).astype(float),
        }
    )


def prepare_summary() -> pd.DataFrame:
    with h5py.File(H5_PATH, "r") as h5:
        df = load_summary_df(h5, SUMMARY_GROUP)
        dec = load_condition_decoder(h5)
    df = df.copy()
    df["condition_label"] = df["condition_label"].astype(str)
    df["condition_label_lower"] = df["condition_label"].str.lower()
    numeric_cols = [
        "unique_cell_label_all",
        "unique_condition_index",
        "unique_plate_index",
        "first_time_index",
        "last_time_index",
        "n_observations",
        "infected_ever",
        "infected_onset_time",
        "replicating_ever",
        "replicating_onset_time",
        "exporting_ever",
        "exporting_onset_time",
        "time_rep_minus_inf",
        "time_exp_minus_inf",
        "time_exp_minus_rep",
        "feature43_max_pre9",
        "cell_cycle_phase_intensity2_gmm",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["cell_id"] = df["unique_cell_label_all"].astype(np.int64)
    df["well_id"] = df["unique_condition_index"].astype(np.int64)
    df["plate"] = df["unique_plate_index"].astype(np.int64)
    df["lifespan"] = df["last_time_index"] - df["first_time_index"] + 1
    df = df.merge(dec[["plate", "well_id", "pos_imaging", "ifn"]], on=["plate", "well_id"], how="left")
    df["phase_g1"] = (df["cell_cycle_phase_intensity2_gmm"] == 1.0).astype(float)
    df["phase_mid"] = (df["cell_cycle_phase_intensity2_gmm"] == 1.5).astype(float)
    df["phase_g2"] = (df["cell_cycle_phase_intensity2_gmm"] == 2.0).astype(float)
    return df


def add_well_fractions(df: pd.DataFrame) -> pd.DataFrame:
    lifespan_pool = df.loc[df["lifespan"] >= 40].copy()
    infected = lifespan_pool.groupby(["plate", "well_id"], as_index=False).agg(
        well_infected_fraction=("infected_ever", "mean")
    )
    rep_pool = lifespan_pool.loc[
        (lifespan_pool["infected_ever"] == 1)
        & (lifespan_pool["infected_onset_time"] <= 8)
        & lifespan_pool["feature43_max_pre9"].notna()
    ].copy()
    replicating = rep_pool.groupby(["plate", "well_id"], as_index=False).agg(
        well_replication_fraction=("replicating_ever", "mean")
    )
    out = df.merge(infected, on=["plate", "well_id"], how="left")
    out = out.merge(replicating, on=["plate", "well_id"], how="left")
    return out


def build_pre_onset_feature_matrix(selected: pd.DataFrame, upper_col: str) -> pd.DataFrame:
    selected = selected.drop_duplicates(subset=["cell_id"]).copy()
    selected = selected.sort_values("cell_id").reset_index(drop=True)
    sorted_cell_ids = selected["cell_id"].to_numpy(dtype=np.int64)
    upper_time = selected[upper_col].to_numpy(dtype=float)

    with h5py.File(H5_PATH, "r") as h5:
        main_names = decode_text_dataset(h5["variable_names"])
        ctx_names = decode_text_dataset(h5["population_context_variable_names"])
        ctx2_names = decode_text_dataset(h5["population_context_variable_names_additional"])
        blocks = [
            (h5["feature_data"], main_names, MORPH_FEATURES),
            (h5["population_context_feature_data"], ctx_names, CONTEXT_FEATURES),
            (h5["population_context_feature_data_additional"], ctx2_names, CONTEXT2_FEATURES),
        ]
        feature_order: list[str] = []
        row_specs = []
        for ds, names, wanted in blocks:
            rows = np.array([names.index(name) for name in wanted], dtype=np.int64)
            row_specs.append((ds, rows))
            feature_order.extend(wanted)

        sums = np.zeros((selected.shape[0], len(feature_order)), dtype=np.float64)
        counts = np.zeros(selected.shape[0], dtype=np.int64)
        cell_ds = h5["unique_cell_label_all"]
        time_ds = h5["time_index"]
        n_obs = cell_ds.shape[1]

        for start in range(0, n_obs, CHUNK):
            end = min(start + CHUNK, n_obs)
            cell_ids = np.squeeze(cell_ds[:, start:end]).astype(np.int64)
            times = np.squeeze(time_ds[:, start:end]).astype(float)
            idx = np.searchsorted(sorted_cell_ids, cell_ids)
            valid = idx < sorted_cell_ids.size
            matched = np.zeros_like(valid, dtype=bool)
            matched[valid] = sorted_cell_ids[idx[valid]] == cell_ids[valid]
            if not np.any(matched):
                continue
            obs_cols = np.nonzero(matched)[0]
            cell_pos = idx[matched]
            time_ok = times[matched] <= upper_time[cell_pos]
            if not np.any(time_ok):
                continue
            obs_cols = obs_cols[time_ok]
            cell_pos = cell_pos[time_ok]

            feature_chunks = [ds[rows, start:end].astype(np.float64) for ds, rows in row_specs]
            feat = np.vstack(feature_chunks)
            good = np.all(np.isfinite(feat[:, obs_cols]), axis=0)
            if not np.any(good):
                continue
            obs_cols = obs_cols[good]
            cell_pos = cell_pos[good]
            for j in range(feat.shape[0]):
                np.add.at(sums[:, j], cell_pos, feat[j, obs_cols])
            np.add.at(counts, cell_pos, 1)

    valid = counts > 0
    out = selected.loc[valid].copy().reset_index(drop=True)
    means = sums[valid] / counts[valid, None]
    for j, name in enumerate(feature_order):
        out[name] = means[:, j]
    return out


def point_color(label: str, colors: dict[str, str]) -> str:
    return colors.get(str(label).lower(), SCREEN_COLOR)


def center_well_metric(
    well: pd.DataFrame,
    metric_col: str,
    controls: set[str],
    weight_col: str,
    out_col: str,
) -> pd.DataFrame:
    baselines = []
    for plate, grp in well.loc[well["condition_label_lower"].isin(controls)].groupby("plate", sort=True):
        ok = grp[metric_col].notna()
        if not ok.any():
            continue
        weights = grp.loc[ok, weight_col].to_numpy(dtype=float)
        vals = grp.loc[ok, metric_col].to_numpy(dtype=float)
        baseline = float(np.average(vals, weights=weights)) if weights.sum() > 0 else float(np.mean(vals))
        baselines.append({"plate": int(plate), f"{out_col}_plate_baseline": baseline})
    base_df = pd.DataFrame(baselines)
    out = well.merge(base_df, on="plate", how="left")
    out[out_col] = out[metric_col] - out[f"{out_col}_plate_baseline"]
    return out


def summarize_gene(well: pd.DataFrame, metric_col: str, weight_col: str) -> pd.DataFrame:
    rows = []
    for label, grp in well.groupby("condition_label", sort=False):
        vals = grp[metric_col].dropna().to_numpy(dtype=float)
        if vals.size == 0:
            continue
        weights = grp.loc[grp[metric_col].notna(), weight_col].to_numpy(dtype=float)
        rows.append(
            {
                "condition_label": label,
                "condition_label_lower": str(grp["condition_label_lower"].iloc[0]),
                "n_wells": int(vals.size),
                "n_plates": int(grp["plate"].nunique()),
                f"total_{weight_col}": int(np.nansum(grp[weight_col])),
                "mean_effect": float(np.mean(vals)),
                "weighted_mean_effect": float(np.average(vals, weights=weights)) if weights.sum() > 0 else float(np.mean(vals)),
                "sd_effect": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "span_effect": float(np.max(vals) - np.min(vals)) if vals.size > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["weighted_mean_effect", "condition_label"]).reset_index(drop=True)


def plot_sorted(
    well: pd.DataFrame,
    gene: pd.DataFrame,
    metric_col: str,
    weight_col: str,
    title: str,
    ylabel: str,
    out_stem: str,
    colors: dict[str, str],
    marker_mode: str = "standard",
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(14, 0.24 * len(gene) + 6), 8), dpi=220)
    xpos = np.arange(len(gene))
    for i, row in gene.iterrows():
        label = row["condition_label"]
        sub = well.loc[well["condition_label"] == label].copy()
        y = sub[metric_col].to_numpy(dtype=float)
        ok = np.isfinite(y)
        if not np.any(ok):
            continue
        y = y[ok]
        sub = sub.loc[ok].copy()
        x = np.full_like(y, xpos[i], dtype=float) + (np.linspace(-0.12, 0.12, len(y)) if len(y) > 1 else 0)
        color = point_color(label, colors)
        n = sub[weight_col].to_numpy(dtype=float)

        if marker_mode == "purple_31_50":
            purple = (n > 30) & (n <= 50)
            normal = ~purple
            if np.any(normal):
                ax.scatter(x[normal], y[normal], s=38, marker="o", color=color, edgecolor="none", alpha=0.92, zorder=3)
            if np.any(purple):
                ax.scatter(x[purple], y[purple], s=115, marker="x", color=PURPLE_CROSS, linewidth=2.2, alpha=0.98, zorder=5)
        elif marker_mode == "purple_6_20":
            purple = n <= 20
            normal = ~purple
            if np.any(normal):
                ax.scatter(x[normal], y[normal], s=38, marker="o", color=color, edgecolor="none", alpha=0.92, zorder=3)
            if np.any(purple):
                ax.scatter(x[purple], y[purple], s=115, marker="x", color=PURPLE_CROSS, linewidth=2.2, alpha=0.98, zorder=5)
        elif marker_mode == "low_20_50":
            low20 = n < 20
            low50 = (n < 50) & ~low20
            normal = ~low20 & ~low50
            if np.any(normal):
                ax.scatter(x[normal], y[normal], s=38, marker="o", color=color, edgecolor="none", alpha=0.92, zorder=3)
            if np.any(low50):
                ax.scatter(x[low50], y[low50], s=52, marker="D", color=LOW50_COLOR, edgecolor="black", linewidth=0.7, alpha=0.98, zorder=4)
            if np.any(low20):
                ax.scatter(x[low20], y[low20], s=58, marker="D", color=LOW20_COLOR, edgecolor="black", linewidth=0.8, alpha=0.98, zorder=5)
        else:
            ax.scatter(x, y, s=38, marker="o", color=color, edgecolor="none", alpha=0.92, zorder=3)

        ax.vlines(
            xpos[i],
            row["mean_effect"] - row["sd_effect"],
            row["mean_effect"] + row["sd_effect"],
            color=color,
            linewidth=1.7,
            alpha=0.85,
            zorder=2,
        )
        ax.scatter([xpos[i]], [row["mean_effect"]], s=42, marker="s", color=color, edgecolor=MEAN_EDGE, linewidth=0.7, zorder=6)

    ax.axhline(0, color="black", linewidth=1.0, alpha=0.6)
    ax.set_xticks(xpos)
    ax.set_xticklabels(gene["condition_label"], rotation=90, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    ax.margins(x=0.01)
    for tick in ax.get_xticklabels():
        txt = tick.get_text()
        tick.set_color(point_color(txt, colors))
        if txt.lower() in colors:
            tick.set_fontweight("bold")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SCREEN_COLOR, markersize=7, label="screen genes"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#2a9d8f", markersize=7, label="nt / NP where control"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#577590", markersize=7, label="wt"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#355070", markersize=7, label="3xwt"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#7f5539", markersize=7, label="BafA"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#6c757d", markeredgecolor="black", markersize=7, label="mean"),
    ]
    if marker_mode == "low_20_50":
        handles.extend(
            [
                Line2D([0], [0], marker="D", color="none", markerfacecolor=LOW50_COLOR, markeredgecolor="black", markersize=7, label="n < 50"),
                Line2D([0], [0], marker="D", color="none", markerfacecolor=LOW20_COLOR, markeredgecolor="black", markersize=7, label="n < 20"),
            ]
        )
    elif marker_mode == "purple_31_50":
        handles.append(Line2D([0], [0], marker="x", color=PURPLE_CROSS, linestyle="none", markersize=8, label="31-50 obs"))
    elif marker_mode == "purple_6_20":
        handles.append(Line2D([0], [0], marker="x", color=PURPLE_CROSS, linestyle="none", markersize=8, label="6-20 obs"))
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{out_stem}.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{out_stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_infection_probability(summary: pd.DataFrame) -> None:
    infected = summary["infected_ever"].fillna(0).astype(int) == 1
    onset = summary["infected_onset_time"]
    keep = (
        (summary["first_time_index"] <= 1)
        & (summary["last_time_index"] >= 20)
        & ((~infected) | (onset == 1) | (summary["first_time_index"] <= (onset - 1)))
    )
    cells = summary.loc[keep].copy()
    cells["infected"] = cells["infected_ever"].fillna(0).astype(int)
    cells["upper_time"] = np.where(cells["infected"] == 1, cells["infected_onset_time"], np.minimum(cells["last_time_index"], 8))
    feature_cells = build_pre_onset_feature_matrix(
        cells[["cell_id", "condition_label", "condition_label_lower", "plate", "well_id", "upper_time", "infected"]].copy(),
        "upper_time",
    )
    pred_frames = []
    for plate, grp in feature_cells.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(INFECTION_CONTROLS)].dropna(subset=NO_INTENSITY_COVARS + ["infected"])
        if len(train) < 100 or train["infected"].nunique() < 2:
            continue
        model = RandomForestClassifier(n_estimators=250, max_depth=8, min_samples_leaf=20, random_state=0, n_jobs=-1)
        model.fit(train[NO_INTENSITY_COVARS].to_numpy(dtype=float), train["infected"].to_numpy(dtype=int))
        pred = grp.dropna(subset=NO_INTENSITY_COVARS).copy()
        pred["expected_probability"] = model.predict_proba(pred[NO_INTENSITY_COVARS].to_numpy(dtype=float))[:, 1]
        pred_frames.append(pred)
    pred = pd.concat(pred_frames, ignore_index=True)
    well = pred.groupby(["condition_label", "condition_label_lower", "plate", "well_id"], as_index=False).agg(
        n_cells=("infected", "size"),
        n_infected=("infected", "sum"),
        observed_fraction=("infected", "mean"),
        expected_fraction=("expected_probability", "mean"),
    )
    well["observed_smoothed"] = (well["n_infected"] + 0.5) / (well["n_cells"] + 1.0)
    well["expected_smoothed"] = (well["expected_fraction"] * well["n_cells"] + 0.5) / (well["n_cells"] + 1.0)
    well["raw_metric"] = np.log2(well["observed_smoothed"] / well["expected_smoothed"])
    well = center_well_metric(well, "raw_metric", INFECTION_CONTROLS, "n_cells", "effect")
    gene = summarize_gene(well, "effect", "n_cells")
    well.to_csv(OUT_DIR / "r02_infection_probability_normalized_well_level.csv", index=False)
    gene.to_csv(OUT_DIR / "r02_infection_probability_normalized_gene_summary.csv", index=False)
    plot_sorted(
        well,
        gene,
        "effect",
        "n_cells",
        "R02 Infection Probability: no-intensity covariate correction",
        "log2(observed / expected) infection probability",
        "r02_infection_probability_sorted_normalized",
        CONTROL_COLORS_INFECTION,
        marker_mode="low_20_50",
    )


def make_infection_load(summary: pd.DataFrame) -> None:
    df = add_well_fractions(summary)
    cells = df.loc[
        (df["infected_ever"] == 1)
        & (df["infected_onset_time"] <= 8)
        & (df["first_time_index"] <= 1)
        & (df["last_time_index"] >= 8)
        & df["feature43_max_pre9"].notna()
        & (df["feature43_max_pre9"] >= 1)
        & df["well_infected_fraction"].notna()
    ].copy()
    cells["log2_load"] = np.log2(cells["feature43_max_pre9"])
    features = ["well_infected_fraction", "phase_g1", "phase_mid", "phase_g2"]
    pred_frames = []
    for plate, grp in cells.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(INFECTION_CONTROLS)].dropna(subset=features + ["log2_load"])
        if len(train) < 40:
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
        model.fit(train[features].to_numpy(dtype=float), train["log2_load"].to_numpy(dtype=float))
        pred = grp.dropna(subset=features).copy()
        pred["expected_log2_load"] = model.predict(pred[features].to_numpy(dtype=float))
        pred_frames.append(pred)
    pred = pd.concat(pred_frames, ignore_index=True)
    well = pred.groupby(["condition_label", "condition_label_lower", "plate", "well_id"], as_index=False).agg(
        n_cells=("log2_load", "size"),
        observed_log2_load=("log2_load", "mean"),
        expected_log2_load=("expected_log2_load", "mean"),
    )
    well["raw_metric"] = well["observed_log2_load"] - well["expected_log2_load"]
    well = center_well_metric(well, "raw_metric", INFECTION_CONTROLS, "n_cells", "effect")
    gene = summarize_gene(well, "effect", "n_cells")
    well.to_csv(OUT_DIR / "r02_infection_load_normalized_well_level.csv", index=False)
    gene.to_csv(OUT_DIR / "r02_infection_load_normalized_gene_summary.csv", index=False)
    plot_sorted(
        well,
        gene,
        "effect",
        "n_cells",
        "R02 Infection Load: covariate-corrected and plate-centered",
        "log2(observed / expected) infection load",
        "r02_infection_load_sorted_normalized",
        CONTROL_COLORS_INFECTION,
        marker_mode="low_20_50",
    )


def make_infection_timing(summary: pd.DataFrame) -> None:
    cells = summary.loc[
        (summary["infected_ever"] == 1)
        & summary["infected_onset_time"].notna()
        & (summary["infected_onset_time"] <= 8)
        & (summary["first_time_index"] <= 1)
        & (summary["last_time_index"] >= 20)
    ].copy()
    cond_order = cells[["plate", "well_id", "pos_imaging"]].drop_duplicates().copy()
    cond_order["rank01"] = cond_order.groupby("plate")["pos_imaging"].rank(method="first", pct=True) - 1.0 / cond_order.groupby("plate")["pos_imaging"].transform("count")
    cond_order["rank01"] = cond_order["rank01"].clip(lower=0)
    cells = cells.merge(cond_order[["plate", "well_id", "rank01"]], on=["plate", "well_id"], how="left")
    cells["timing_log2_min"] = np.log2(np.maximum(cells["infected_onset_time"], 1.0) * MINUTES_PER_TP)
    features = ["rank01"]
    pred_frames = []
    for plate, grp in cells.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(INFECTION_CONTROLS)].dropna(subset=features + ["timing_log2_min"])
        if len(train) < 20:
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
        model.fit(train[features].to_numpy(dtype=float), train["timing_log2_min"].to_numpy(dtype=float))
        pred = grp.dropna(subset=features).copy()
        pred["expected_timing_log2_min"] = model.predict(pred[features].to_numpy(dtype=float))
        pred_frames.append(pred)
    pred = pd.concat(pred_frames, ignore_index=True)
    well = pred.groupby(["condition_label", "condition_label_lower", "plate", "well_id"], as_index=False).agg(
        n_cells=("timing_log2_min", "size"),
        observed_log2_min=("timing_log2_min", "mean"),
        expected_log2_min=("expected_timing_log2_min", "mean"),
    )
    well["raw_observed_minus_expected"] = well["observed_log2_min"] - well["expected_log2_min"]
    well = center_well_metric(well, "raw_observed_minus_expected", INFECTION_CONTROLS, "n_cells", "obs_minus_exp_centered")
    well["effect"] = -well["obs_minus_exp_centered"]
    gene = summarize_gene(well, "effect", "n_cells")
    well.to_csv(OUT_DIR / "r02_infection_timing_normalized_well_level.csv", index=False)
    gene.to_csv(OUT_DIR / "r02_infection_timing_normalized_gene_summary.csv", index=False)
    plot_sorted(
        well,
        gene,
        "effect",
        "n_cells",
        "R02 Infection Timing: imaging-order corrected and plate-centered",
        "log2(expected / observed) infection timing",
        "r02_infection_timing_sorted_normalized",
        CONTROL_COLORS_INFECTION,
        marker_mode="low_20_50",
    )


def make_replication_probability(summary: pd.DataFrame) -> pd.DataFrame:
    df = add_well_fractions(summary)
    cells = df.loc[
        (df["lifespan"] >= 40)
        & (df["infected_ever"] == 1)
        & (df["infected_onset_time"] <= 8)
        & df["feature43_max_pre9"].notna()
        & df["cell_cycle_phase_intensity2_gmm"].notna()
        & df["well_infected_fraction"].notna()
    ].copy()
    features = ["feature43_max_pre9", "phase_g1", "phase_mid", "phase_g2", "well_infected_fraction"]
    pred_frames = []
    for plate, grp in cells.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(REPLICATION_CONTROLS)].dropna(subset=features + ["replicating_ever"])
        if len(train) < 100 or train["replicating_ever"].nunique() < 2:
            continue
        model = RandomForestClassifier(n_estimators=250, max_depth=8, min_samples_leaf=20, random_state=0, n_jobs=-1)
        model.fit(train[features].to_numpy(dtype=float), train["replicating_ever"].to_numpy(dtype=int))
        pred = grp.dropna(subset=features).copy()
        pred["expected_replication_prob"] = model.predict_proba(pred[features].to_numpy(dtype=float))[:, 1]
        pred_frames.append(pred)
    pred = pd.concat(pred_frames, ignore_index=True)
    well = pred.groupby(["condition_label", "condition_label_lower", "plate", "well_id"], as_index=False).agg(
        n_infected=("replicating_ever", "size"),
        n_replicating=("replicating_ever", "sum"),
        observed_fraction=("replicating_ever", "mean"),
        expected_fraction=("expected_replication_prob", "mean"),
    )
    well["observed_smoothed"] = (well["n_replicating"] + 0.5) / (well["n_infected"] + 1.0)
    well["expected_smoothed"] = (well["expected_fraction"] * well["n_infected"] + 0.5) / (well["n_infected"] + 1.0)
    well["raw_metric"] = np.log2(well["observed_smoothed"] / well["expected_smoothed"])
    well = center_well_metric(well, "raw_metric", REPLICATION_CONTROLS, "n_infected", "effect")
    well = well.loc[well["n_infected"] > 30].copy()
    gene = summarize_gene(well, "effect", "n_infected")
    well.to_csv(OUT_DIR / "r02_replication_probability_normalized_well_level.csv", index=False)
    gene.to_csv(OUT_DIR / "r02_replication_probability_normalized_gene_summary.csv", index=False)
    plot_sorted(
        well,
        gene,
        "effect",
        "n_infected",
        "R02 Replication Probability: load/cell-cycle/well-fraction corrected",
        "log2(observed / expected) replication probability",
        "r02_replication_probability_sorted_normalized",
        CONTROL_COLORS_DOWNSTREAM,
        marker_mode="purple_31_50",
    )
    return gene


def make_replication_timing(summary: pd.DataFrame, allowed_genes: set[str]) -> None:
    df = summary.copy()
    plate_max = df.groupby("plate", as_index=False).agg(plate_max_time_index=("last_time_index", "max"))
    df = df.merge(plate_max, on="plate", how="left")
    preinf_ok = (df["infected_onset_time"] <= 2) | ((df["infected_onset_time"] - df["first_time_index"]) >= 2)
    postrep_ok = ((df["last_time_index"] - df["replicating_onset_time"]) >= 6) | (df["last_time_index"] >= df["plate_max_time_index"])
    cells = df.loc[
        df["condition_label"].isin(allowed_genes)
        & (df["infected_ever"] == 1)
        & (df["replicating_ever"] == 1)
        & (df["infected_onset_time"] <= 8)
        & preinf_ok
        & postrep_ok
        & df["time_rep_minus_inf"].notna()
        & df["feature43_max_pre9"].notna()
        & (df["feature43_max_pre9"] >= 1)
    ].copy()
    cond_order = cells[["plate", "well_id", "pos_imaging"]].drop_duplicates().sort_values(["plate", "pos_imaging"]).copy()
    cond_order["condition_rank"] = cond_order.groupby("plate").cumcount() + 1
    cond_order["n_conditions_plate"] = cond_order.groupby("plate")["well_id"].transform("size")
    cond_order["rank01"] = np.where(cond_order["n_conditions_plate"] > 1, (cond_order["condition_rank"] - 1) / (cond_order["n_conditions_plate"] - 1), 0.0)
    cond_order["soft_linear_correction_tp"] = 0.8 * cond_order["rank01"]
    cells = cells.merge(cond_order[["plate", "well_id", "soft_linear_correction_tp"]], on=["plate", "well_id"], how="left")
    cells["corrected_tp_delay"] = cells["time_rep_minus_inf"] - cells["soft_linear_correction_tp"]
    cells["timing_min"] = np.maximum(cells["corrected_tp_delay"] * MINUTES_PER_TP, 1.0)
    cells["timing_log2_min"] = np.log2(cells["timing_min"])
    cells["log2_load"] = np.log2(cells["feature43_max_pre9"])
    cells["upper_time"] = cells["infected_onset_time"]
    feature_cells = build_pre_onset_feature_matrix(
        cells[["cell_id", "condition_label", "condition_label_lower", "plate", "well_id", "upper_time", "log2_load", "timing_log2_min", "timing_min"]].copy(),
        "upper_time",
    )
    features = ["log2_load"] + NO_INTENSITY_COVARS
    pred_frames = []
    for plate, grp in feature_cells.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(REPLICATION_CONTROLS)].dropna(subset=features + ["timing_log2_min"])
        if len(train) < 40:
            continue
        model = RandomForestRegressor(n_estimators=250, max_depth=8, min_samples_leaf=20, random_state=0, n_jobs=-1)
        model.fit(train[features].to_numpy(dtype=float), train["timing_log2_min"].to_numpy(dtype=float))
        pred = grp.dropna(subset=features).copy()
        pred["expected_timing_log2_min"] = model.predict(pred[features].to_numpy(dtype=float))
        pred_frames.append(pred)
    pred = pd.concat(pred_frames, ignore_index=True)
    well = pred.groupby(["condition_label", "condition_label_lower", "plate", "well_id"], as_index=False).agg(
        n_cells=("timing_log2_min", "size"),
        observed_log2_min=("timing_log2_min", "mean"),
        expected_log2_min=("expected_timing_log2_min", "mean"),
    )
    well["raw_observed_minus_expected"] = well["observed_log2_min"] - well["expected_log2_min"]
    well = center_well_metric(well, "raw_observed_minus_expected", REPLICATION_CONTROLS, "n_cells", "obs_minus_exp_centered")
    well["effect"] = -well["obs_minus_exp_centered"]
    gene = summarize_gene(well, "effect", "n_cells")
    well.to_csv(OUT_DIR / "r02_replication_timing_normalized_well_level.csv", index=False)
    gene.to_csv(OUT_DIR / "r02_replication_timing_normalized_gene_summary.csv", index=False)
    plot_sorted(
        well,
        gene,
        "effect",
        "n_cells",
        "R02 Replication Timing: load/no-intensity corrected",
        "log2(expected / observed) replication timing",
        "r02_replication_timing_sorted_normalized",
        CONTROL_COLORS_DOWNSTREAM,
        marker_mode="none",
    )


def filter_export_cells(summary: pd.DataFrame) -> pd.DataFrame:
    df = add_well_fractions(summary)
    plate_max = df.groupby("plate", as_index=False).agg(plate_max_time_index=("last_time_index", "max"))
    df = df.merge(plate_max, on="plate", how="left")
    preinf_ok = (df["infected_onset_time"] <= 2) | ((df["infected_onset_time"] - df["first_time_index"]) >= 2)
    available_after_rep = np.minimum(df["last_time_index"], df["plate_max_time_index"]) - df["replicating_onset_time"]
    selected = df.loc[
        (df["lifespan"] >= 40)
        & (df["infected_ever"] == 1)
        & (df["replicating_ever"] == 1)
        & df["infected_onset_time"].notna()
        & df["replicating_onset_time"].notna()
        & (df["infected_onset_time"] <= 8)
        & preinf_ok
        & (available_after_rep >= 20)
        & df["exporting_ever"].notna()
        & df["feature43_max_pre9"].notna()
        & df["well_infected_fraction"].notna()
        & df["well_replication_fraction"].notna()
    ].copy()
    selected["available_tp_after_replication"] = available_after_rep.loc[selected.index]
    return selected


def make_export_probability(summary: pd.DataFrame) -> pd.DataFrame:
    cells = filter_export_cells(summary)
    features = ["phase_g1", "phase_mid", "phase_g2", "well_infected_fraction", "well_replication_fraction"]
    pred_frames = []
    for plate, grp in cells.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(EXPORT_CONTROLS)].dropna(subset=features + ["exporting_ever"])
        if len(train) < 80 or train["exporting_ever"].nunique() < 2:
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=0))
        model.fit(train[features].to_numpy(dtype=float), train["exporting_ever"].to_numpy(dtype=int))
        pred = grp.dropna(subset=features).copy()
        pred_for_model = pred.copy()
        for feature in ["well_infected_fraction", "well_replication_fraction"]:
            pred_for_model[feature] = pred_for_model[feature].clip(train[feature].min(), train[feature].max())
        pred["expected_export_probability"] = model.predict_proba(pred_for_model[features].to_numpy(dtype=float))[:, 1]
        pred_frames.append(pred)
    pred = pd.concat(pred_frames, ignore_index=True)
    well = pred.groupby(["condition_label", "condition_label_lower", "plate", "well_id"], as_index=False).agg(
        n_cells=("exporting_ever", "size"),
        n_exporting=("exporting_ever", "sum"),
        observed_fraction=("exporting_ever", "mean"),
        expected_fraction=("expected_export_probability", "mean"),
    )
    well["observed_smoothed"] = (well["n_exporting"] + 0.5) / (well["n_cells"] + 1.0)
    well["expected_smoothed"] = (well["expected_fraction"] * well["n_cells"] + 0.5) / (well["n_cells"] + 1.0)
    well["raw_metric"] = np.log2(well["observed_smoothed"] / well["expected_smoothed"])
    well = center_well_metric(well, "raw_metric", EXPORT_CONTROLS, "n_cells", "effect")
    well = well.loc[well["n_cells"] > 5].copy()
    gene = summarize_gene(well, "effect", "n_cells")
    well.to_csv(OUT_DIR / "r02_export_probability_normalized_well_level.csv", index=False)
    gene.to_csv(OUT_DIR / "r02_export_probability_normalized_gene_summary.csv", index=False)
    plot_sorted(
        well,
        gene,
        "effect",
        "n_cells",
        "R02 Export Probability: core covariate corrected",
        "log2(observed / expected) export probability",
        "r02_export_probability_sorted_normalized",
        CONTROL_COLORS_DOWNSTREAM,
        marker_mode="purple_6_20",
    )
    return cells


def make_export_timing(export_cells: pd.DataFrame) -> None:
    cells = export_cells.loc[
        (export_cells["exporting_ever"] == 1)
        & export_cells["time_exp_minus_rep"].notna()
        & (export_cells["time_exp_minus_rep"] >= 3)
    ].copy()
    cells["timing_min"] = cells["time_exp_minus_rep"] * MINUTES_PER_TP
    cells["timing_log2_min"] = np.log2(cells["timing_min"])
    features = ["phase_g1", "phase_mid", "phase_g2", "well_infected_fraction", "well_replication_fraction"]
    pred_frames = []
    for plate, grp in cells.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(EXPORT_CONTROLS)].dropna(subset=features + ["timing_log2_min"])
        if len(train) < 40:
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
        model.fit(train[features].to_numpy(dtype=float), train["timing_log2_min"].to_numpy(dtype=float))
        pred = grp.dropna(subset=features).copy()
        pred_for_model = pred.copy()
        for feature in ["well_infected_fraction", "well_replication_fraction"]:
            pred_for_model[feature] = pred_for_model[feature].clip(train[feature].min(), train[feature].max())
        pred["expected_timing_log2_min"] = model.predict(pred_for_model[features].to_numpy(dtype=float))
        pred_frames.append(pred)
    pred = pd.concat(pred_frames, ignore_index=True)
    well = pred.groupby(["condition_label", "condition_label_lower", "plate", "well_id"], as_index=False).agg(
        n_cells=("timing_log2_min", "size"),
        observed_log2_min=("timing_log2_min", "mean"),
        expected_log2_min=("expected_timing_log2_min", "mean"),
    )
    well["raw_observed_minus_expected"] = well["observed_log2_min"] - well["expected_log2_min"]
    well = center_well_metric(well, "raw_observed_minus_expected", EXPORT_CONTROLS, "n_cells", "obs_minus_exp_centered")
    well["effect"] = -well["obs_minus_exp_centered"]
    gene = summarize_gene(well, "effect", "n_cells")
    well.to_csv(OUT_DIR / "r02_export_timing_normalized_well_level.csv", index=False)
    gene.to_csv(OUT_DIR / "r02_export_timing_normalized_gene_summary.csv", index=False)
    plot_sorted(
        well,
        gene,
        "effect",
        "n_cells",
        "R02 Export Timing: core covariate corrected",
        "log2(expected / observed) export timing",
        "r02_export_timing_sorted_normalized",
        CONTROL_COLORS_DOWNSTREAM,
        marker_mode="none",
    )


def write_readme() -> None:
    text = """# R02 Normalized Sorted Plots

These plots use the updated R02 phenotype annotations in `summary_with_condition_label_phenotype_prediction_rerun_psi`.

No hit scoring is performed because most R02 genes have one replicate. The plots use the R01 visual grammar: replicate circles, mean squares, standard control colors, and low-support markers where applicable.

Important: no replication spot-count false-negative correction is applied.

Support handling:
- Infection phenotypes: `<50` and `<20` observations are marked.
- Replication probability: wells with `<=30` infected cells are removed; `31-50` are purple crosses.
- Replication timing: gene inclusion follows the replication-probability `>30` gate; no special timing support marker is drawn.
- Export probability: wells with `<=5` eligible cells are removed; `6-20` are purple crosses.
- Export timing: no special support marker is drawn.
"""
    (OUT_DIR / "R02_NORMALIZED_SORTED_PLOTS_README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = prepare_summary()
    make_infection_probability(summary)
    make_infection_load(summary)
    make_infection_timing(summary)
    rep_prob_gene = make_replication_probability(summary)
    allowed = set(rep_prob_gene["condition_label"].astype(str))
    make_replication_timing(summary, allowed)
    export_cells = make_export_probability(summary)
    make_export_timing(export_cells)
    write_readme()
    print(f"Wrote R02 normalized sorted plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
