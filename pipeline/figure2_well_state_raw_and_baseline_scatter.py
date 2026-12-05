"""Plot well-level T1 cell state against raw infection outcomes.

Each point is one eligible well. The two outcome views are the observed raw
infection percentage and the same value centered on the frozen plate-specific
reference baseline. Nuclear size and occupancy are measured from all segmented
nuclei at TP1, independently of infection outcome.
"""
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "sans-serif"
import matplotlib.pyplot as plt


ROOT = Path(r".")
FIGURE_DIR = ROOT / "artifacts/figure_2/figures"
METHOD_DIR = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Well_State_Raw_and_Plate_Baseline_Scatters"
)
WELL_SOURCE = (
    ROOT
    / "data/infection_probability_well_frame_rf_no_intensity_t1_t20_hit_scoring_well_level.csv"
)
BASELINE_SOURCE = (
    ROOT
    / "artifacts/figure_2/tables/Initial_Reference_Seed_Pool"
    / "plate_infection_baselines_initial_seed_pool.csv"
)
H5_SOURCE = ROOT / "data/screen_analysis_export_final.h5"
FRAME_GROUP = "derived_feature_versions/nuclear_occupancy_v1_20261019/frame_features"

EXCLUDED_LABELS = {"p1_11b", "bafa"}
MIN_WELL_CELLS = 10
MIN_CONDITION_CELLS = 31
POINT_FACE = "#58758f"
POINT_EDGE = "#1f2933"


def load_t1_state() -> pd.DataFrame:
    """Load outcome-independent structural measurements for TP1."""
    with h5py.File(H5_SOURCE, "r") as handle:
        group = handle[FRAME_GROUP]
        frame = pd.DataFrame({name: group[name][()] for name in group.keys()})
    columns = [
        "plate",
        "well_id",
        "time",
        "n_observed",
        "n_invalid_area",
        "mean_nuclear_area_px2",
        "occupancy_fraction",
    ]
    frame = frame.loc[frame.time.eq(1), columns].copy()
    if frame.duplicated(["plate", "well_id"]).any():
        raise RuntimeError("Duplicate TP1 plate/well rows")
    frame["occupancy_percent"] = 100.0 * frame.occupancy_fraction
    return frame


def prepare_wells() -> pd.DataFrame:
    """Apply the established well and condition-level eligibility filters."""
    wells = pd.read_csv(WELL_SOURCE)
    wells["condition_lower"] = wells.condition_label.astype(str).str.lower()
    wells = wells.loc[
        ~wells.condition_lower.isin(EXCLUDED_LABELS)
        & wells.n_cells.ge(MIN_WELL_CELLS)
    ].copy()
    condition_totals = wells.groupby("condition_label").n_cells.sum()
    wells = wells.loc[
        wells.condition_label.isin(
            condition_totals[condition_totals.ge(MIN_CONDITION_CELLS)].index
        )
    ].copy()

    baselines = pd.read_csv(BASELINE_SOURCE)[
        ["plate", "model_reference_baseline"]
    ]
    wells = wells.merge(baselines, on="plate", how="left", validate="many_to_one")
    wells = wells.merge(
        load_t1_state(), on=["plate", "well_id"], how="left", validate="one_to_one"
    )
    required = [
        "obs_frac",
        "model_reference_baseline",
        "mean_nuclear_area_px2",
        "occupancy_percent",
    ]
    missing = wells[required].isna().any(axis=1)
    if missing.any():
        print(f"Omitting {int(missing.sum())} eligible wells lacking complete TP1 state")
        wells = wells.loc[~missing].copy()

    wells["raw_infection_percent"] = 100.0 * wells.obs_frac
    wells["raw_infection_minus_plate_baseline_pp"] = 100.0 * (
        wells.obs_frac - wells.model_reference_baseline
    )
    return wells.sort_values(["plate", "well_id"]).reset_index(drop=True)


def scatter_panel(
    ax: plt.Axes,
    wells: pd.DataFrame,
    x_column: str,
    y_column: str,
    x_label: str,
    y_label: str,
    center_y: bool,
) -> dict:
    x = wells[x_column].to_numpy(float)
    y = wells[y_column].to_numpy(float)
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    if center_y:
        ax.axhline(0, color="#9aa3ad", linewidth=0.9, linestyle="--", zorder=0)
    ax.scatter(
        x,
        y,
        s=24,
        facecolor=POINT_FACE,
        edgecolor=POINT_EDGE,
        linewidth=0.35,
        alpha=0.72,
        zorder=2,
    )
    ax.text(
        0.04,
        0.95,
        f"Pearson r = {pearson.statistic:.2f}\nSpearman ρ = {spearman.statistic:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)
    return {
        "x_feature": x_column,
        "y_outcome": y_column,
        "n_wells": len(wells),
        "pearson_r": float(pearson.statistic),
        "pearson_p_two_sided": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p_two_sided": float(spearman.pvalue),
    }


def save_figure(fig: plt.Figure, stem: str) -> None:
    output = FIGURE_DIR / stem
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_pair(wells: pd.DataFrame, y_column: str, y_label: str, stem: str) -> list[dict]:
    specs = [
        ("mean_nuclear_area_px2", "Mean nuclear area at T1 (px$^2$)"),
        ("occupancy_percent", "Nuclear occupancy at T1 (% of field)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), constrained_layout=True)
    rows = []
    for ax, (x_column, x_label) in zip(axes, specs):
        rows.append(
            scatter_panel(
                ax,
                wells,
                x_column,
                y_column,
                x_label,
                y_label,
                center_y=y_column.endswith("_pp"),
            )
        )
    save_figure(fig, stem)
    return rows


def plot_overview(wells: pd.DataFrame) -> list[dict]:
    x_specs = [
        ("mean_nuclear_area_px2", "Mean nuclear area at T1 (px$^2$)"),
        ("occupancy_percent", "Nuclear occupancy at T1 (% of field)"),
    ]
    y_specs = [
        ("raw_infection_percent", "Raw infection (%)", False),
        (
            "raw_infection_minus_plate_baseline_pp",
            "Raw infection minus plate baseline\n(percentage points)",
            True,
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.0), constrained_layout=True)
    rows = []
    for row_index, (y_column, y_label, center_y) in enumerate(y_specs):
        for column_index, (x_column, x_label) in enumerate(x_specs):
            rows.append(
                scatter_panel(
                    axes[row_index, column_index],
                    wells,
                    x_column,
                    y_column,
                    x_label,
                    y_label,
                    center_y=center_y,
                )
            )
    save_figure(fig, "Figure2_well_state_raw_and_plate_baseline_scatter_overview")
    return rows


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    METHOD_DIR.mkdir(parents=True, exist_ok=True)
    wells = prepare_wells()
    correlations = []
    correlations.extend(
        plot_pair(
            wells,
            "raw_infection_percent",
            "Raw infection (%)",
            "Figure2_well_state_vs_raw_infection",
        )
    )
    correlations.extend(
        plot_pair(
            wells,
            "raw_infection_minus_plate_baseline_pp",
            "Raw infection minus plate baseline\n(percentage points)",
            "Figure2_well_state_vs_plate_baseline_centered_infection",
        )
    )
    plot_overview(wells)
    wells.to_csv(METHOD_DIR / "well_scatter_coordinates.csv", index=False)
    pd.DataFrame(correlations).to_csv(METHOD_DIR / "pearson_correlations.csv", index=False)
    print(pd.DataFrame(correlations).to_string(index=False))
    print(f"Plotted {len(wells)} eligible wells")


if __name__ == "__main__":
    main()
