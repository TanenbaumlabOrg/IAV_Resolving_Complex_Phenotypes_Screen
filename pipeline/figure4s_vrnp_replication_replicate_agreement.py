"""Plot raw and corrected vRNP-replication effects for paired screen replicates.

The script reads the finalized NT+WT random-forest replication output rather
than refitting the model. Perturbations are retained when both replicate wells
pass the replicate-agreement rule (>=31 infected cells in each well).
Repeated control wells are deliberately omitted because they do not form the
same two-replicate experimental unit as the perturbations.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from mpl_toolkits.axes_grid1.inset_locator import mark_inset


ROOT = Path(r".")
INPUT_CSV = (
    ROOT
    / "artifacts/figure_3/tables"
    / "Figure3_probability_relationship_raw_replication_ntwt_rf_well_level.csv"
)
FIGURE_DIR = ROOT / "artifacts/figure_4/figures/supplementary"
TABLE_DIR = ROOT / "artifacts/figure_4/tables/supplementary"
STEM = "Figure4S_vRNP_replication_raw_corrected_replicate_agreement"

MIN_PER_WELL = 31
MIN_TOTAL = 62
CONTROL_LABELS = {"nt", "np", "wt", "3xwt", "bafa"}

INK = "#172033"
MUTED = "#5b6574"
GRID = "#d9dee7"
PHENOTYPE_COLOR = "#d39a2c"


def paired_perturbations(wells: pd.DataFrame) -> pd.DataFrame:
    """Return one row per perturbation with its two eligible replicate effects."""
    data = wells.copy()
    data["condition_key"] = data["condition_label"].astype(str).str.lower()
    data = data.loc[~data["condition_key"].isin(CONTROL_LABELS)].copy()
    if "excluded_from_summary" in data.columns:
        excluded = data["excluded_from_summary"]
        if excluded.dtype != bool:
            excluded = excluded.astype(str).str.lower().eq("true")
        data = data.loc[~excluded].copy()
    data = data.loc[~data["condition_key"].isin({"p1_11b"})].copy()
    data = data.loc[data["n_infected"] >= MIN_PER_WELL].copy()

    records: list[dict[str, object]] = []
    for condition, group in data.groupby("condition_label", sort=True):
        group = group.sort_values(["plate", "well_id"]).reset_index(drop=True)
        if len(group) != 2 or int(group["n_infected"].sum()) < MIN_TOTAL:
            continue
        first, second = group.iloc[0], group.iloc[1]
        records.append(
            {
                "condition_label": condition,
                "replicate_1_plate": int(first["plate"]),
                "replicate_1_well_id": int(first["well_id"]),
                "replicate_1_n_cells": int(first["n_infected"]),
                "replicate_2_plate": int(second["plate"]),
                "replicate_2_well_id": int(second["well_id"]),
                "replicate_2_n_cells": int(second["n_infected"]),
                "raw_replicate_1": float(first["raw_replication_log2fc"]),
                "raw_replicate_2": float(second["raw_replication_log2fc"]),
                "corrected_replicate_1": float(first["log2fc_observed_over_expected"]),
                "corrected_replicate_2": float(second["log2fc_observed_over_expected"]),
            }
        )
    return pd.DataFrame.from_records(records)


def rounded_limits(values: np.ndarray) -> tuple[float, float]:
    """Build common square limits with a small margin and readable tick bounds."""
    lo = float(np.nanmin(values))
    hi = float(np.nanmax(values))
    span = max(hi - lo, 0.5)
    lo -= 0.07 * span
    hi += 0.07 * span
    step = 0.5
    return np.floor(lo / step) * step, np.ceil(hi / step) * step


def draw_panel(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    effect_reference: str,
    central_limits: tuple[float, float],
    full_limits: tuple[float, float],
    percent_smaller_difference: float | None = None,
) -> None:
    ax.axhline(0, color=GRID, linewidth=0.85, zorder=0)
    ax.axvline(0, color=GRID, linewidth=0.85, zorder=0)
    ax.plot(
        full_limits,
        full_limits,
        color=MUTED,
        linewidth=1.0,
        linestyle=(0, (4, 3)),
        zorder=1,
    )
    ax.scatter(
        x,
        y,
        s=35,
        facecolor=PHENOTYPE_COLOR,
        edgecolor=INK,
        linewidth=0.55,
        alpha=0.82,
        zorder=3,
    )
    mean_difference = float(np.mean(np.abs(x - y)))
    pearson = pearsonr(x, y).statistic
    ax.text(
        0.045,
        0.955,
        f"mean |\u0394 replicate effect| = {mean_difference:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.7,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.045, 0.895, f"Pearson r = {pearson:.2f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.7, color=INK,
    )
    if percent_smaller_difference is not None:
        ax.text(
            0.045, 0.835,
            f"smaller replicate difference = {percent_smaller_difference:.0f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.7, color=INK,
        )
        n_y = 0.775
    else:
        n_y = 0.835
    ax.text(
        0.045, n_y, f"n = {len(x)}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.7, color=INK,
    )
    inside = (
        (x >= central_limits[0])
        & (x <= central_limits[1])
        & (y >= central_limits[0])
        & (y <= central_limits[1])
    )
    inset = ax.inset_axes([0.60, 0.055, 0.35, 0.35])
    inset.set_facecolor("white")
    inset.axhline(0, color=GRID, linewidth=0.5, zorder=0)
    inset.axvline(0, color=GRID, linewidth=0.5, zorder=0)
    inset.plot(
        central_limits,
        central_limits,
        color=MUTED,
        linewidth=0.65,
        linestyle=(0, (3, 2)),
        zorder=1,
    )
    inset.scatter(
        x,
        y,
        s=8,
        facecolor=PHENOTYPE_COLOR,
        edgecolor=INK,
        linewidth=0.25,
        alpha=0.78,
        zorder=2,
    )
    inset.set_xlim(central_limits)
    inset.set_ylim(central_limits)
    inset.set_aspect("equal", adjustable="box")
    inset.set_xticks([-1.0, 0.0, 0.5])
    inset.set_yticks([-1.0, 0.0, 0.5])
    inset.tick_params(labelsize=5.7, width=0.55, length=2.2, pad=1.5)
    inset.text(
        0.05,
        0.95,
        f"central view ({inside.sum()}/{len(x)})",
        transform=inset.transAxes,
        ha="left",
        va="top",
        fontsize=6.2,
        color=MUTED,
    )
    for spine in inset.spines.values():
        spine.set_linewidth(0.65)
        spine.set_color(INK)
    mark_inset(
        ax,
        inset,
        loc1=2,
        loc2=4,
        fc="none",
        ec=MUTED,
        lw=0.7,
        linestyle=(0, (3, 2)),
        zorder=4,
    )
    ax.set_title(title, fontsize=11.2, fontweight="bold", pad=10)
    ax.set_xlabel(f"Replicate 1 effect\nlog2(observed / {effect_reference})", fontsize=9.5)
    ax.set_ylabel(f"Replicate 2 effect\nlog2(observed / {effect_reference})", fontsize=9.5)
    ax.set_xlim(full_limits)
    ax.set_ylim(full_limits)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8.5, width=0.9, length=4)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color(INK)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    wells = pd.read_csv(INPUT_CSV)
    pairs = paired_perturbations(wells)
    if pairs.empty:
        raise RuntimeError("No eligible two-replicate perturbations were found.")

    columns = [
        "raw_replicate_1",
        "raw_replicate_2",
        "corrected_replicate_1",
        "corrected_replicate_2",
    ]
    full_limits = rounded_limits(pairs[columns].to_numpy(dtype=float))
    central_limits = (-1.25, 0.75)

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(8.15, 4.25), constrained_layout=True)
    raw_difference = np.abs(
        pairs["raw_replicate_1"].to_numpy() - pairs["raw_replicate_2"].to_numpy()
    )
    corrected_difference = np.abs(
        pairs["corrected_replicate_1"].to_numpy() - pairs["corrected_replicate_2"].to_numpy()
    )
    percent_smaller = 100.0 * float(np.mean(corrected_difference < raw_difference))
    draw_panel(
        axes[0],
        pairs["raw_replicate_1"].to_numpy(),
        pairs["raw_replicate_2"].to_numpy(),
        "Raw",
        "plate NT baseline",
        central_limits,
        full_limits,
        None,
    )
    draw_panel(
        axes[1],
        pairs["corrected_replicate_1"].to_numpy(),
        pairs["corrected_replicate_2"].to_numpy(),
        "Covariate-adjusted",
        "expected",
        central_limits,
        full_limits,
        percent_smaller,
    )
    fig.suptitle("vRNP replication probability: replicate agreement", fontsize=12.4, fontweight="bold")

    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIGURE_DIR / f"{STEM}.{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)

    pairs.to_csv(TABLE_DIR / f"{STEM}_coordinates.csv", index=False)
    print(f"Saved {len(pairs)} paired perturbations to {FIGURE_DIR / (STEM + '.png')}")


if __name__ == "__main__":
    main()
