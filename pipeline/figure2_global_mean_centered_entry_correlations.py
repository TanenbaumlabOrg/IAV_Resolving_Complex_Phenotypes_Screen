"""Plot well state against raw entry efficiency centered on the screen mean.

Each point is one eligible well. Both panels use the identical outcome:
raw vRNP-entry efficiency minus the unweighted mean across all included wells.
This keeps between-plate variation while placing the screen-wide average at zero.
"""
from __future__ import annotations

from pathlib import Path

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
SOURCE = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Density_Metric_Benchmark/density_metric_well_coordinates.csv"
)
OUT_FIG = (
    ROOT
    / "artifacts/figure_2/figures"
    / "Global_Mean_Centered_Entry_Correlations"
)
OUT_DATA = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Global_Mean_Centered_Entry_Correlations"
)

POINT_FACE = "#58758f"
POINT_EDGE = "#1f2933"
Y_LABEL = "Raw vRNP-entry efficiency relative to screen mean\n(percentage points)"

PANELS = [
    (
        "neighbors100",
        "Mean neighbors within 100 px",
        "Figure2_local_cell_density_100px_vs_raw_entry",
    ),
    (
        "mean_nuclear_area_px2",
        "Mean nuclear area at T1 (px$^2$)",
        "Figure2_nuclear_size_vs_raw_entry",
    ),
]


def prepare() -> tuple[pd.DataFrame, float, float]:
    wells = pd.read_csv(SOURCE)
    required = ["plate", "well_id", "raw_infection_percent"] + [item[0] for item in PANELS]
    missing_columns = sorted(set(required) - set(wells.columns))
    if missing_columns:
        raise RuntimeError(f"Missing required columns: {missing_columns}")
    wells = wells.dropna(subset=required).copy()
    grand_mean = float(wells.raw_infection_percent.mean())
    wells["raw_entry_minus_screen_mean_pp"] = wells.raw_infection_percent - grand_mean
    max_abs = float(np.ceil(wells.raw_entry_minus_screen_mean_pp.abs().max() / 10.0) * 10.0)
    wells.to_csv(OUT_DATA / "well_coordinates_global_mean_centered_entry.csv", index=False)
    pd.DataFrame(
        [{"n_wells": len(wells), "screen_mean_raw_entry_percent": grand_mean, "shared_y_limit_pp": max_abs}]
    ).to_csv(OUT_DATA / "global_centering_summary.csv", index=False)
    return wells, grand_mean, max_abs


def draw_panel(
    ax: plt.Axes,
    wells: pd.DataFrame,
    x_column: str,
    x_label: str,
    grand_mean: float,
    y_limit: float,
) -> dict[str, float | int | str]:
    x = wells[x_column].to_numpy(float)
    y = wells.raw_entry_minus_screen_mean_pp.to_numpy(float)
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    ax.axhline(0, color="#7d8791", linewidth=0.9, linestyle="--", zorder=0)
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
        0.96,
        f"Pearson r = {pearson.statistic:.2f}\nSpearman rho = {spearman.statistic:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
    )
    ax.text(
        0.96,
        0.04,
        f"Screen mean = {grand_mean:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="#59636e",
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(Y_LABEL)
    ax.set_ylim(-y_limit, y_limit)
    ax.set_box_aspect(1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)
    return {
        "x_feature": x_column,
        "n_wells": len(wells),
        "screen_mean_raw_entry_percent": grand_mean,
        "pearson_r": float(pearson.statistic),
        "pearson_p_two_sided": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p_two_sided": float(spearman.pvalue),
    }


def save(fig: plt.Figure, stem: str) -> None:
    for extension in ["png", "svg"]:
        fig.savefig(OUT_FIG / f"{stem}.{extension}", dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    wells, grand_mean, y_limit = prepare()
    rows = []

    for x_column, x_label, stem in PANELS:
        fig, ax = plt.subplots(figsize=(4.6, 4.2), constrained_layout=True)
        rows.append(draw_panel(ax, wells, x_column, x_label, grand_mean, y_limit))
        save(fig, stem)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), constrained_layout=True)
    for ax, (x_column, x_label, _) in zip(axes, PANELS):
        draw_panel(ax, wells, x_column, x_label, grand_mean, y_limit)
    save(fig, "Figure2_density_and_nuclear_size_vs_raw_entry_screen_mean_centered")

    pd.DataFrame(rows).to_csv(OUT_DATA / "global_mean_centered_correlations.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Screen-wide well mean: {grand_mean:.4f}%")
    print(f"Shared y limits: {-y_limit:.1f} to {y_limit:.1f} percentage points")
    print(f"Outputs: {OUT_FIG}")


if __name__ == "__main__":
    main()
