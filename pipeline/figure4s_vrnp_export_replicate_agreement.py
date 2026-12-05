"""Plot raw and corrected vRNP-export effects for paired screen replicates.

The final export well table stores two directly comparable effects. The raw
effect is observed export relative to the uncalibrated covariate-model
expectation; the corrected effect additionally applies the plate-control
calibration used in the final export analysis. Perturbations are retained only
when both replicate wells pass the final export eligibility rule (at least 10
eligible cells per well and at least 31 cells in total). Repeated controls are
omitted because they do not form the same two-replicate experimental unit.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from scipy.stats import pearsonr


ROOT = Path(r".")
INPUT_CSV = ROOT / "data/export_probability_hit_scoring_well_level_updated.csv"
FIGURE_DIR = ROOT / "artifacts/figure_4/figures/supplementary"
TABLE_DIR = ROOT / "artifacts/figure_4/tables/supplementary"
STEM = "Figure4S_vRNP_export_raw_corrected_replicate_agreement"

MIN_PER_WELL = 10
MIN_TOTAL = 31
CONTROL_LABELS = {"nt", "np", "wt", "3xwt", "bafa"}

INK = "#172033"
MUTED = "#5b6574"
GRID = "#d9dee7"
PHENOTYPE_COLOR = "#5aa469"


def paired_perturbations(wells: pd.DataFrame) -> pd.DataFrame:
    """Return one row per perturbation with its two eligible replicate effects."""
    data = wells.copy()
    data["condition_key"] = data["condition_label"].astype(str).str.lower()
    data = data.loc[~data["condition_key"].isin(CONTROL_LABELS | {"p1_11b"})].copy()
    if "excluded_from_summary" in data.columns:
        excluded = data["excluded_from_summary"]
        if excluded.dtype != bool:
            excluded = excluded.astype(str).str.lower().eq("true")
        data = data.loc[~excluded].copy()
    data["n_cells"] = pd.to_numeric(data["n_cells"], errors="coerce")
    data = data.loc[data["n_cells"] >= MIN_PER_WELL].copy()

    records: list[dict[str, object]] = []
    for condition, group in data.groupby("condition_label", sort=True):
        group = group.sort_values(["plate", "well_id"]).reset_index(drop=True)
        if len(group) != 2 or int(group["n_cells"].sum()) < MIN_TOTAL:
            continue
        first, second = group.iloc[0], group.iloc[1]
        records.append(
            {
                "condition_label": condition,
                "replicate_1_plate": int(first["plate"]),
                "replicate_1_well_id": int(first["well_id"]),
                "replicate_1_n_cells": int(first["n_cells"]),
                "replicate_2_plate": int(second["plate"]),
                "replicate_2_well_id": int(second["well_id"]),
                "replicate_2_n_cells": int(second["n_cells"]),
                "raw_replicate_1": float(first["raw_log2_observed_over_expected"]),
                "raw_replicate_2": float(second["raw_log2_observed_over_expected"]),
                "corrected_replicate_1": float(first["log2_observed_over_expected"]),
                "corrected_replicate_2": float(second["log2_observed_over_expected"]),
            }
        )
    return pd.DataFrame.from_records(records)


def rounded_limits(values: np.ndarray) -> tuple[float, float]:
    """Build common square limits with a small margin and readable bounds."""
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
    """Draw the full replicate view with a canonical central-range inset."""
    ax.axhline(0, color=GRID, linewidth=0.85, zorder=0)
    ax.axvline(0, color=GRID, linewidth=0.85, zorder=0)
    ax.plot(full_limits, full_limits, color=MUTED, linewidth=1.0,
            linestyle=(0, (4, 3)), zorder=1)
    ax.scatter(x, y, s=35, facecolor=PHENOTYPE_COLOR, edgecolor=INK,
               linewidth=0.55, alpha=0.82, zorder=3)

    mean_difference = float(np.mean(np.abs(x - y)))
    pearson = float(pearsonr(x, y).statistic)
    ax.text(0.045, 0.955, f"mean |\u0394 replicate effect| = {mean_difference:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.7,
            fontweight="bold", color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.94})
    ax.text(0.045, 0.895, f"Pearson r = {pearson:.2f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.7, color=INK)
    if percent_smaller_difference is not None:
        ax.text(0.045, 0.835,
                f"smaller replicate difference = {percent_smaller_difference:.0f}%",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.7,
                color=INK)
        n_y = 0.775
    else:
        n_y = 0.835
    ax.text(0.045, n_y, f"n = {len(x)}", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.7, color=INK)

    inside = ((x >= central_limits[0]) & (x <= central_limits[1])
              & (y >= central_limits[0]) & (y <= central_limits[1]))
    inset = ax.inset_axes([0.60, 0.055, 0.35, 0.35])
    inset.set_facecolor("white")
    inset.axhline(0, color=GRID, linewidth=0.5, zorder=0)
    inset.axvline(0, color=GRID, linewidth=0.5, zorder=0)
    inset.plot(central_limits, central_limits, color=MUTED, linewidth=0.65,
               linestyle=(0, (3, 2)), zorder=1)
    inset.scatter(x, y, s=8, facecolor=PHENOTYPE_COLOR, edgecolor=INK,
                  linewidth=0.25, alpha=0.78, zorder=2)
    inset.set_xlim(central_limits)
    inset.set_ylim(central_limits)
    inset.set_aspect("equal", adjustable="box")
    inset.set_xticks([-1.0, 0.0, 0.5])
    inset.set_yticks([-1.0, 0.0, 0.5])
    inset.tick_params(labelsize=5.7, width=0.55, length=2.2, pad=1.5)
    inset.text(0.05, 0.95, f"central view ({inside.sum()}/{len(x)})",
               transform=inset.transAxes, ha="left", va="top", fontsize=6.2,
               color=MUTED)
    for spine in inset.spines.values():
        spine.set_linewidth(0.65)
        spine.set_color(INK)
    mark_inset(ax, inset, loc1=3, loc2=1, fc="none", ec=MUTED, lw=0.7,
               linestyle=(0, (3, 2)), zorder=4)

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

    pairs = paired_perturbations(pd.read_csv(INPUT_CSV))
    if pairs.empty:
        raise RuntimeError("No eligible two-replicate perturbations were found.")

    effect_columns = ["raw_replicate_1", "raw_replicate_2",
                      "corrected_replicate_1", "corrected_replicate_2"]
    full_limits = rounded_limits(pairs[effect_columns].to_numpy(dtype=float))
    central_limits = (-1.25, 0.75)

    mpl.rcParams.update({
        "font.family": "Arial",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })

    raw_difference = np.abs(pairs["raw_replicate_1"] - pairs["raw_replicate_2"])
    corrected_difference = np.abs(
        pairs["corrected_replicate_1"] - pairs["corrected_replicate_2"]
    )
    percent_smaller = 100.0 * float(np.mean(corrected_difference < raw_difference))

    fig, axes = plt.subplots(1, 2, figsize=(8.15, 4.25), constrained_layout=True)
    draw_panel(axes[0], pairs["raw_replicate_1"].to_numpy(),
               pairs["raw_replicate_2"].to_numpy(), "Raw",
               "uncalibrated expected", central_limits, full_limits)
    draw_panel(axes[1], pairs["corrected_replicate_1"].to_numpy(),
               pairs["corrected_replicate_2"].to_numpy(), "Covariate-adjusted",
               "plate-calibrated expected", central_limits, full_limits,
               percent_smaller)
    fig.suptitle("vRNP export probability: replicate agreement",
                 fontsize=12.4, fontweight="bold")

    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIGURE_DIR / f"{STEM}.{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)

    pairs.to_csv(TABLE_DIR / f"{STEM}_coordinates.csv", index=False)
    summary = pd.DataFrame([
        {
            "n_paired_perturbations": len(pairs),
            "raw_mean_absolute_replicate_difference": float(raw_difference.mean()),
            "corrected_mean_absolute_replicate_difference": float(corrected_difference.mean()),
            "raw_pearson_r": float(pearsonr(pairs["raw_replicate_1"], pairs["raw_replicate_2"]).statistic),
            "corrected_pearson_r": float(pearsonr(pairs["corrected_replicate_1"], pairs["corrected_replicate_2"]).statistic),
            "percent_with_smaller_replicate_difference": percent_smaller,
            "minimum_cells_per_well": MIN_PER_WELL,
            "minimum_total_cells": MIN_TOTAL,
        }
    ])
    summary.to_csv(TABLE_DIR / f"{STEM}_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(FIGURE_DIR / f"{STEM}.png")


if __name__ == "__main__":
    main()
