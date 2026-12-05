from __future__ import annotations

from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42})
import numpy as np
import pandas as pd

ROOT = Path(r".")
sys.path.insert(0, str(ROOT))
from make_r02_sorted_normalized_plots import load_summary_df  # noqa: E402

BUNDLE = Path(__file__).resolve().parents[2]
OUT_FIG = BUNDLE / "figures" / "supplementary"
OUT_METHOD = BUNDLE / "tables" / "supplementary"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_METHOD.mkdir(parents=True, exist_ok=True)

H5_PATH = ROOT / "data" / "screen_analysis_export_final.h5"
SUMMARY_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi"
LOAD_FEATURE = "feature43_max_pre9_repminus2"
MIN_LIFESPAN = 40
MAX_ENTRY_TP = 8

CONTROL_COLORS = {"nt": "#2a9d8f", "wt": "#5d7f9f"}
CONTROL_LABELS = {"nt": "siControl", "wt": "untreated"}
GENE_COLORS = {"PGD": "#3f6f9e", "TGM2": "#7a8a99", "MDM2": "#b85f72"}
GENE_LABELS = {"PGD": "PGD, low-load", "TGM2": "TGM2, middle-load", "MDM2": "MDM2, high-load"}
SELECTED_GENES = ["PGD", "TGM2", "MDM2"]


def smooth_density(loads: np.ndarray, grid: np.ndarray, bandwidth: float = 1.25) -> np.ndarray:
    loads = loads[np.isfinite(loads)]
    if loads.size == 0:
        return np.zeros_like(grid, dtype=float)
    diff = grid[:, None] - loads[None, :]
    density = np.exp(-0.5 * (diff / bandwidth) ** 2).sum(axis=1)
    area = np.trapz(density, grid)
    if area > 0:
        density = density / area
    return density


def load_cells() -> pd.DataFrame:
    """Load every displayed group from the same current HDF5 summary."""
    with h5py.File(H5_PATH, "r") as h5:
        cells = load_summary_df(h5, SUMMARY_GROUP)

    numeric = [
        "unique_condition_index",
        "unique_plate_index",
        "first_time_index",
        "last_time_index",
        "infected_ever",
        "infected_onset_time",
        LOAD_FEATURE,
    ]
    for column in numeric:
        cells[column] = pd.to_numeric(cells[column], errors="coerce")

    cells["condition_label"] = cells["condition_label"].astype(str)
    cells["group"] = cells["condition_label"].str.lower()
    cells["lifespan"] = cells["last_time_index"] - cells["first_time_index"] + 1
    cells["load"] = cells[LOAD_FEATURE]

    displayed = cells["group"].isin(["nt", "wt"]) | cells["condition_label"].isin(SELECTED_GENES)
    eligible = (
        displayed
        & (cells["lifespan"] >= MIN_LIFESPAN)
        & (cells["infected_ever"] == 1)
        & (cells["infected_onset_time"] <= MAX_ENTRY_TP)
        & cells["load"].notna()
    )
    return cells.loc[eligible].copy()


def summarize(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    return df.groupby(label_col, as_index=False).agg(
        n_cells=("load", "size"),
        mean_load=("load", "mean"),
        median_load=("load", "median"),
        q10_load=("load", lambda x: np.quantile(x, 0.10)),
        q25_load=("load", lambda x: np.quantile(x, 0.25)),
        q75_load=("load", lambda x: np.quantile(x, 0.75)),
        q90_load=("load", lambda x: np.quantile(x, 0.90)),
        max_load=("load", "max"),
    )


def binned_fractions(loads: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return counts and within-group fractions, retaining the >=50 tail."""
    loads = loads[np.isfinite(loads)]
    clipped = np.clip(loads, bins[0], np.nextafter(bins[-1], -np.inf))
    counts, _ = np.histogram(clipped, bins=bins)
    fractions = counts / counts.sum() if counts.sum() else counts.astype(float)
    return counts, fractions


def format_median(value: float) -> str:
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}"


def draw_fraction_histogram_panel(ax, df: pd.DataFrame, label_col: str, groups: list[str], colors: dict[str, str], labels: dict[str, str], title: str, bins: np.ndarray) -> float:
    ymax = 0.0
    stored = []
    for group in groups:
        sub = df.loc[df[label_col].eq(group), "load"].to_numpy(dtype=float)
        counts, fractions = binned_fractions(sub, bins)
        ymax = max(ymax, float(np.nanmax(fractions)))
        stored.append((group, sub, counts, fractions))
    for group, sub, _, fractions in stored:
        color = colors[group]
        median = float(np.median(sub))
        label = f"{labels[group]} (n={len(sub):,}; median {format_median(median)})"
        ax.stairs(fractions, bins, fill=True, color=color, alpha=0.15, lw=0)
        ax.stairs(fractions, bins, color=color, lw=2.1, label=label)
        ax.axvline(median, color=color, lw=1.0, ls=(0, (4, 3)), alpha=0.75)
    ax.set_title(title, loc="left", fontsize=11.2, pad=9)
    ax.set_xlabel("Pre-replication vRNP load")
    ax.set_ylabel("Fraction of cells per load bin")
    ax.set_xlim(0, 50)
    ax.grid(color="#e5e7eb", lw=0.75, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.3, loc="upper right", handlelength=1.7)
    ax.set_box_aspect(1)
    return ymax


def plot(controls: pd.DataFrame, genes: pd.DataFrame) -> None:
    bins = np.arange(0, 51, 1, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 5.45), dpi=250, sharey=True)
    ymax_control = draw_fraction_histogram_panel(
        axes[0], controls, "group", ["nt", "wt"], CONTROL_COLORS, CONTROL_LABELS,
        "Final control support", bins,
    )
    ymax_gene = draw_fraction_histogram_panel(
        axes[1], genes, "condition_label", SELECTED_GENES, GENE_COLORS, GENE_LABELS,
        "Representative knockdown load shifts", bins,
    )
    common_ymax = max(ymax_control, ymax_gene)
    axes[0].set_ylim(0, common_ymax * 1.18 if common_ymax else 1)
    fig.suptitle("Distributions of pre-replication vRNP load", x=0.02, y=0.985, ha="left", fontsize=13.8, fontweight="bold")
    fig.text(0.02, 0.945, "Each histogram is normalized within its group (bin count / n); n reports the number of cells positive for vRNP entry. Loads >=50 are included in the final bin.", ha="left", va="top", fontsize=8.3, color="#4b5563")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.13, top=0.86, wspace=0.26)
    fig.savefig(OUT_FIG / "Figure3S_load_histogram_controls_and_gene_examples.png", dpi=350, facecolor="white")
    fig.savefig(OUT_FIG / "Figure3S_load_histogram_controls_and_gene_examples.svg", facecolor="white")
    fig.savefig(OUT_FIG / "Figure3S_load_histogram_controls_and_gene_examples.pdf", facecolor="white")
    plt.close(fig)


def save_bin_table(controls: pd.DataFrame, genes: pd.DataFrame) -> None:
    bins = np.arange(0, 51, 1, dtype=float)
    rows = []
    specifications = [
        (controls, "group", ["nt", "wt"], "control"),
        (genes, "condition_label", SELECTED_GENES, "gene"),
    ]
    for frame, label_col, groups, category in specifications:
        for group in groups:
            loads = frame.loc[frame[label_col].eq(group), "load"].to_numpy(dtype=float)
            counts, fractions = binned_fractions(loads, bins)
            for index, (count, fraction) in enumerate(zip(counts, fractions)):
                rows.append(
                    {
                        "category": category,
                        "group": group,
                        "n_cells": len(loads),
                        "bin_left": bins[index],
                        "bin_right": np.inf if index == len(counts) - 1 else bins[index + 1],
                        "cell_count": int(count),
                        "fraction": float(fraction),
                    }
                )
    pd.DataFrame(rows).to_csv(
        OUT_METHOD / "Figure3S_load_histogram_bin_values.csv", index=False
    )


def main() -> None:
    cells = load_cells()
    controls = cells.loc[cells["group"].isin(["nt", "wt"])].copy()
    genes = cells.loc[cells["condition_label"].isin(SELECTED_GENES)].copy()
    control_summary = summarize(controls, "group")
    gene_summary = summarize(genes, "condition_label")
    control_summary.to_csv(OUT_METHOD / "Figure3S_load_histogram_control_summary.csv", index=False)
    gene_summary.to_csv(OUT_METHOD / "Figure3S_load_histogram_gene_examples_summary.csv", index=False)
    cells[
        [
            "condition_label",
            "group",
            "unique_plate_index",
            "unique_condition_index",
            "load",
        ]
    ].to_csv(OUT_METHOD / "Figure3S_load_histogram_selected_cells.csv", index=False)
    save_bin_table(controls, genes)
    plot(controls, genes)
    print("Controls")
    print(control_summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nGenes")
    print(gene_summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
