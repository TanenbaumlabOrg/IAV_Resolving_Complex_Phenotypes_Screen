"""Benchmark available density metrics against absolute raw vRNP-entry efficiency.

The pooled relationship is intentionally not plate-normalized: differences in
density between plates are part of the biological range under evaluation. Plate
identity is retained in every coordinate and shown by color in the scatter plots.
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
COMMON = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Locked_Infection_Correction_Model/Reproduction/common_cells.csv.gz"
)
WELLS = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Well_State_Raw_and_Plate_Baseline_Scatters/well_scatter_coordinates.csv"
)
OUT_FIG = ROOT / "artifacts/figure_2/figures/Density_Metric_Benchmark"
OUT_DATA = ROOT / "artifacts/figure_2/tables/Density_Metric_Benchmark"


METRICS = {
    "n_observed": "Cell count at T1",
    "occupancy_percent": "Nuclear occupancy at T1",
    "nn_distance": "Mean nearest-neighbor distance",
    "density_k10": "Mean k10 local density",
    "neighbors50": "Mean neighbors within 50 px",
    "neighbors100": "Mean neighbors within 100 px",
    "neighbors200": "Mean neighbors within 200 px",
    "relative_crowding": "Mean relative crowding (100 px)",
    "gaussian20": "Mean Gaussian density (sigma 20 px)",
    "gaussian50": "Mean Gaussian density (sigma 50 px)",
    "gaussian100": "Mean Gaussian density (sigma 100 px)",
    "neighbor_fraction": "Mean local neighbor fraction (100 px)",
    "well_count": "Mean pre-entry well cell count",
    "occupancy_preentry_percent": "Mean pre-entry nuclear occupancy",
}

X_LABELS = {
    "n_observed": "Cell count at T1",
    "occupancy_percent": "Nuclear occupancy at T1 (%)",
    "nn_distance": "Mean nearest-neighbor distance (px)",
    "density_k10": "Mean k10 local density (cells/px$^2$)",
    "neighbors50": "Mean neighbors within 50 px",
    "neighbors100": "Mean neighbors within 100 px",
    "neighbors200": "Mean neighbors within 200 px",
    "relative_crowding": "Mean relative crowding within 100 px",
    "gaussian20": "Mean Gaussian density, sigma 20 px",
    "gaussian50": "Mean Gaussian density, sigma 50 px",
    "gaussian100": "Mean Gaussian density, sigma 100 px",
    "neighbor_fraction": "Mean local neighbor fraction within 100 px",
    "well_count": "Mean pre-entry well cell count",
    "occupancy_preentry_percent": "Mean pre-entry nuclear occupancy (%)",
}

PLATE_COLORS = {
    1: "#2f5d8a",
    2: "#4f8fba",
    3: "#4f9d69",
    4: "#93b94f",
    5: "#d3a02f",
    6: "#d36b38",
    7: "#b64e66",
    8: "#7656a6",
}


def finite_correlation(x: pd.Series, y: pd.Series) -> tuple[int, float, float, float, float]:
    mask = np.isfinite(x.to_numpy(float)) & np.isfinite(y.to_numpy(float))
    xv = x.to_numpy(float)[mask]
    yv = y.to_numpy(float)[mask]
    if len(xv) < 3 or np.nanstd(xv) == 0 or np.nanstd(yv) == 0:
        return len(xv), np.nan, np.nan, np.nan, np.nan
    pr = pearsonr(xv, yv)
    sr = spearmanr(xv, yv)
    return len(xv), float(pr.statistic), float(pr.pvalue), float(sr.statistic), float(sr.pvalue)


def prepare_wells() -> tuple[pd.DataFrame, pd.DataFrame]:
    outcome = pd.read_csv(WELLS)
    needed = [
        "plate",
        "well_id",
        "condition_label",
        "raw_infection_percent",
        "n_observed",
        "mean_nuclear_area_px2",
        "occupancy_percent",
    ]
    outcome = outcome[needed].copy()

    local_columns = [
        "plate",
        "well_id",
        "condition_label",
        "nn_distance",
        "density_k10",
        "neighbors50",
        "neighbors100",
        "neighbors200",
        "relative_crowding",
        "gaussian20",
        "gaussian50",
        "gaussian100",
        "neighbor_fraction",
        "well_count",
        "occupancy",
    ]
    cells = pd.read_csv(COMMON, usecols=local_columns)
    density_columns = [column for column in local_columns if column not in {"plate", "well_id", "condition_label"}]
    local = (
        cells.groupby(["plate", "well_id"], as_index=False)
        .agg(
            density_cells=("condition_label", "size"),
            **{column: (column, "mean") for column in density_columns},
        )
    )
    local["occupancy_preentry_percent"] = 100.0 * local["occupancy"]
    local = local.drop(columns="occupancy")

    merged = outcome.merge(local, on=["plate", "well_id"], how="inner", validate="one_to_one")
    missing = outcome.merge(local[["plate", "well_id"]], on=["plate", "well_id"], how="left", indicator=True)
    missing = missing.loc[missing["_merge"].eq("left_only"), ["plate", "well_id", "condition_label"]]
    return merged.sort_values(["plate", "well_id"]).reset_index(drop=True), missing


def summarize(wells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = wells["raw_infection_percent"]
    for metric, label in METRICS.items():
        n, pr, pp, sr, sp = finite_correlation(wells[metric], y)
        leave_out = []
        within_plate = []
        for plate in sorted(wells.plate.unique()):
            kept = wells.loc[wells.plate.ne(plate)]
            _, leave_r, _, leave_s, _ = finite_correlation(kept[metric], kept["raw_infection_percent"])
            leave_out.append((plate, leave_r, leave_s))
            current = wells.loc[wells.plate.eq(plate)]
            _, current_r, _, current_s, _ = finite_correlation(current[metric], current["raw_infection_percent"])
            within_plate.append((plate, current_r, current_s))
        loo_p = np.asarray([item[1] for item in leave_out], dtype=float)
        loo_s = np.asarray([item[2] for item in leave_out], dtype=float)
        wp_p = np.asarray([item[1] for item in within_plate], dtype=float)
        wp_s = np.asarray([item[2] for item in within_plate], dtype=float)
        rows.append(
            {
                "metric": metric,
                "display_label": label,
                "n_wells": n,
                "pearson_r": pr,
                "pearson_p_two_sided": pp,
                "spearman_rho": sr,
                "spearman_p_two_sided": sp,
                "leave_one_plate_out_pearson_min": np.nanmin(loo_p),
                "leave_one_plate_out_pearson_max": np.nanmax(loo_p),
                "leave_one_plate_out_spearman_min": np.nanmin(loo_s),
                "leave_one_plate_out_spearman_max": np.nanmax(loo_s),
                "median_within_plate_pearson": np.nanmedian(wp_p),
                "median_within_plate_spearman": np.nanmedian(wp_s),
                "within_plate_spearman_same_sign_fraction": np.nanmean(np.sign(wp_s) == np.sign(sr)),
            }
        )
    summary = pd.DataFrame(rows)
    summary["rank_score"] = summary[["pearson_r", "spearman_rho"]].abs().mean(axis=1)
    return summary.sort_values("rank_score", ascending=False).reset_index(drop=True)


def scatter_metric(ax: plt.Axes, wells: pd.DataFrame, metric: str, show_legend: bool = False) -> None:
    for plate, group in wells.groupby("plate", sort=True):
        ax.scatter(
            group[metric],
            group["raw_infection_percent"],
            s=23,
            facecolor=PLATE_COLORS[int(plate)],
            edgecolor="#26313a",
            linewidth=0.35,
            alpha=0.78,
            label=f"Plate {int(plate)}",
        )
    _, pr, _, sr, _ = finite_correlation(wells[metric], wells["raw_infection_percent"])
    ax.text(
        0.04,
        0.96,
        f"Pearson r = {pr:.2f}\nSpearman rho = {sr:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
    )
    ax.set_xlabel(X_LABELS[metric], fontsize=9)
    ax.set_ylabel("Raw vRNP-entry efficiency (%)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", labelsize=8)
    if show_legend:
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(1.02, 1.0))


def save(fig: plt.Figure, stem: str) -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_FIG / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_ranking(summary: pd.DataFrame) -> None:
    ordered = summary.sort_values("spearman_rho").reset_index(drop=True)
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(7.4, 6.4), constrained_layout=True)
    ax.axvline(0, color="#a3aab2", linewidth=0.9, zorder=0)
    ax.hlines(y, ordered.pearson_r, ordered.spearman_rho, color="#ccd1d6", linewidth=1.2, zorder=1)
    ax.scatter(ordered.pearson_r, y, s=42, color="#b65b6a", edgecolor="#26313a", linewidth=0.4, label="Pearson r", zorder=3)
    ax.scatter(ordered.spearman_rho, y, s=42, marker="s", color="#4c86a8", edgecolor="#26313a", linewidth=0.4, label="Spearman rho", zorder=3)
    ax.set_yticks(y, ordered.display_label, fontsize=8.5)
    ax.set_xlabel("Association with absolute raw vRNP-entry efficiency")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "Figure2_density_metric_correlation_ranking")


def plot_atlas(wells: pd.DataFrame, summary: pd.DataFrame) -> None:
    metrics = summary.metric.tolist()
    fig, axes = plt.subplots(5, 3, figsize=(12.0, 16.2), constrained_layout=True)
    axes = axes.ravel()
    for index, metric in enumerate(metrics):
        scatter_metric(axes[index], wells, metric, show_legend=False)
        axes[index].set_title(METRICS[metric], fontsize=9.5, pad=4)
    for ax in axes[len(metrics):]:
        ax.axis("off")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor=PLATE_COLORS[p], markeredgecolor="#26313a", label=f"Plate {p}")
        for p in sorted(PLATE_COLORS)
    ]
    fig.legend(handles=handles, frameon=False, ncol=8, loc="upper center", bbox_to_anchor=(0.5, 1.012), fontsize=8.5)
    save(fig, "Figure2_all_density_metrics_vs_raw_entry_atlas")


def plot_top_candidates(wells: pd.DataFrame, summary: pd.DataFrame) -> None:
    preferred = [
        metric
        for metric in summary.metric
        if metric not in {"well_count", "occupancy_preentry_percent"}
    ][:6]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), constrained_layout=True)
    for ax, metric in zip(axes.ravel(), preferred):
        scatter_metric(ax, wells, metric, show_legend=False)
        ax.set_title(METRICS[metric], fontsize=9.5)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor=PLATE_COLORS[p], markeredgecolor="#26313a", label=f"Plate {p}")
        for p in sorted(PLATE_COLORS)
    ]
    fig.legend(handles=handles, frameon=False, ncol=8, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    save(fig, "Figure2_top_density_metrics_vs_raw_entry")

    best = preferred[0]
    fig, ax = plt.subplots(figsize=(5.4, 4.6), constrained_layout=True)
    scatter_metric(ax, wells, best, show_legend=True)
    save(fig, "Figure2_best_density_metric_vs_raw_entry")

    fig, ax = plt.subplots(figsize=(5.4, 4.6), constrained_layout=True)
    scatter_metric(ax, wells, "gaussian20", show_legend=True)
    save(fig, "Figure2_gaussian_density_sigma20_vs_raw_entry")

    x = wells["gaussian20"].to_numpy(float)
    y = wells["raw_infection_percent"].to_numpy(float)
    _, pr, _, sr, _ = finite_correlation(wells["gaussian20"], wells["raw_infection_percent"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2), constrained_layout=True)
    ax.scatter(
        x,
        y,
        s=24,
        facecolor="#58758f",
        edgecolor="#1f2933",
        linewidth=0.35,
        alpha=0.72,
    )
    ax.text(
        0.04,
        0.95,
        f"Pearson r = {pr:.2f}\nSpearman rho = {sr:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
    )
    ax.set_xlim(0.00635, 0.00690)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Local cell density (20 px)")
    ax.set_ylabel("Raw vRNP-entry efficiency (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)
    save(fig, "Figure2_local_cell_density_20px_vs_raw_entry_main_style")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), constrained_layout=True)
    for ax, metric, radius in zip(
        axes,
        ["neighbors100", "neighbors200"],
        [100, 200],
    ):
        _, pr, _, sr, _ = finite_correlation(wells[metric], wells["raw_infection_percent"])
        ax.scatter(
            wells[metric],
            wells["raw_infection_percent"],
            s=24,
            facecolor="#58758f",
            edgecolor="#1f2933",
            linewidth=0.35,
            alpha=0.72,
        )
        ax.text(
            0.04,
            0.95,
            f"Pearson r = {pr:.2f}\nSpearman rho = {sr:.2f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.0,
        )
        ax.set_ylim(0, 100)
        ax.set_xlabel(f"Mean neighbors within {radius} px")
        ax.set_ylabel("Raw vRNP-entry efficiency (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", length=3.5, width=0.8)
    save(fig, "Figure2_neighbors_100_200px_vs_raw_entry_main_style")

    for metric, radius in [("neighbors100", 100), ("neighbors200", 200)]:
        _, pr, _, sr, _ = finite_correlation(wells[metric], wells["raw_infection_percent"])
        fig, ax = plt.subplots(figsize=(4.6, 4.2), constrained_layout=True)
        ax.scatter(
            wells[metric],
            wells["raw_infection_percent"],
            s=24,
            facecolor="#58758f",
            edgecolor="#1f2933",
            linewidth=0.35,
            alpha=0.72,
        )
        ax.text(
            0.04,
            0.95,
            f"Pearson r = {pr:.2f}\nSpearman rho = {sr:.2f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.0,
        )
        ax.set_ylim(0, 100)
        ax.set_xlabel(f"Mean neighbors within {radius} px")
        ax.set_ylabel("Raw vRNP-entry efficiency (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", length=3.5, width=0.8)
        save(fig, f"Figure2_neighbors_{radius}px_vs_raw_entry_main_style")


def main() -> None:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    wells, missing = prepare_wells()
    summary = summarize(wells)
    wells.to_csv(OUT_DATA / "density_metric_well_coordinates.csv", index=False)
    missing.to_csv(OUT_DATA / "eligible_wells_without_complete_matched_density.csv", index=False)
    summary.to_csv(OUT_DATA / "density_metric_correlations.csv", index=False)
    plot_ranking(summary)
    plot_atlas(wells, summary)
    plot_top_candidates(wells, summary)
    print(summary[["display_label", "n_wells", "pearson_r", "spearman_rho", "median_within_plate_spearman", "rank_score"]].to_string(index=False))
    print(f"\nMerged wells: {len(wells)}; eligible wells without matched density: {len(missing)}")
    print(f"Outputs: {OUT_FIG}")


if __name__ == "__main__":
    main()
