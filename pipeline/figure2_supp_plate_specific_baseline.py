"""Analysis S2A: plate baselines from the locked initial seed pool.

Each reference well is shown explicitly as an equivalent member of the fixed
seed pool. The black square marks the exact plate baseline used by the locked
infection model.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})

ROOT = Path(r".")
SEED_DIR = (
    ROOT / "artifacts" / "figure_2" / "tables"
    / "Initial_Reference_Seed_Pool"
)
REFERENCE_WELLS = SEED_DIR / "plate_infection_baseline_reference_wells.csv"
BASELINES = SEED_DIR / "plate_infection_baselines_initial_seed_pool.csv"
SCRIPT_PATH = Path(__file__).resolve()
if "final" in SCRIPT_PATH.parts:
    OUTPUT_ROOT = ROOT / "artifacts" / "final" / "figure_2"
elif "Final" in SCRIPT_PATH.parts:
    OUTPUT_ROOT = ROOT / "artifacts" / "figure_2"
else:
    OUTPUT_ROOT = ROOT / "artifacts" / "figure_2"
OUT_FIG = OUTPUT_ROOT / "figures" / "supplementary"
OUT_METHOD = OUTPUT_ROOT / "tables" / "supplementary"

SEED_COLOR = "#8f9aaa"
BASELINE_COLOR = "#111827"
IQR_COLOR = "#586270"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    wells = pd.read_csv(REFERENCE_WELLS)
    baseline = pd.read_csv(BASELINES)
    wells["plate"] = wells["plate"].astype(int)
    baseline["plate"] = baseline["plate"].astype(int)
    spread = (
        wells.groupby("plate", as_index=False)
        .agg(
            well_q25=("obs_frac", lambda s: float(np.quantile(s, 0.25))),
            well_q75=("obs_frac", lambda s: float(np.quantile(s, 0.75))),
            well_min=("obs_frac", "min"),
            well_max=("obs_frac", "max"),
        )
    )
    baseline = baseline.merge(spread, on="plate", how="left", validate="one_to_one")
    return wells, baseline


def plot_panel(wells: pd.DataFrame, baseline: pd.DataFrame) -> plt.Figure:
    plates = sorted(baseline["plate"].tolist())
    plate_to_x = {plate: i for i, plate in enumerate(plates, start=1)}
    baseline = baseline.copy()
    baseline["x"] = baseline["plate"].map(plate_to_x)

    fig, ax = plt.subplots(figsize=(9.0, 4.45), dpi=260)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(42)

    for plate, subset in wells.groupby("plate", sort=True):
        x0 = plate_to_x[int(plate)]
        jitter = rng.normal(0, 0.055, len(subset))
        ax.scatter(
            np.full(len(subset), x0) + jitter,
            subset["obs_frac"],
            s=23,
            marker="o",
            color=SEED_COLOR,
            alpha=0.76,
            edgecolor="white",
            linewidth=0.45,
            zorder=2,
        )

    ax.vlines(
        baseline["x"],
        baseline["well_q25"],
        baseline["well_q75"],
        color=IQR_COLOR,
        linewidth=2.2,
        alpha=0.85,
        zorder=4,
    )
    ax.scatter(
        baseline["x"],
        baseline["model_reference_baseline"],
        marker="s",
        s=76,
        color=BASELINE_COLOR,
        edgecolor="white",
        linewidth=0.8,
        zorder=6,
    )

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SEED_COLOR,
               markeredgecolor="white", markersize=7, label="seed-pool well"),
        Line2D([0], [0], color=IQR_COLOR, linewidth=2.2, label="combined seed-well IQR"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=BASELINE_COLOR,
               markeredgecolor="white", markersize=8, label="locked plate baseline"),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.01, 0.77),
        fontsize=7.7,
        handlelength=1.9,
        borderaxespad=0.0,
    )

    ax.set_title("Plate-specific infection baseline", fontsize=13, pad=20)
    ax.text(
        0.0,
        1.045,
        "A fixed seed pool defines the infection baseline separately for each plate.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        color="#4b5563",
    )
    ax.set_xlabel("Plate")
    ax.set_ylabel("Observed infection probability in seed wells")
    ax.set_xticks([plate_to_x[p] for p in plates], labels=[str(p) for p in plates])
    ax.set_xlim(0.45, len(plates) + 0.55)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#d1d5db", alpha=0.42, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.10, right=0.76, bottom=0.15, top=0.78)
    return fig


def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_METHOD.mkdir(parents=True, exist_ok=True)
    wells, baseline = load_data()
    wells.to_csv(OUT_METHOD / "Figure2S_plate_baseline_reference_wells.csv", index=False)
    baseline.to_csv(OUT_METHOD / "Figure2S_plate_baseline_summary.csv", index=False)
    fig = plot_panel(wells, baseline)
    stem = OUT_FIG / "Figure2S_plate_specific_baseline"
    fig.savefig(stem.with_suffix(".png"), dpi=350, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    print(f"Plotted {len(wells)} locked seed wells across {len(baseline)} plates.")
    print(baseline[["plate", "n_control_wells", "n_auxiliary_wells", "model_reference_baseline"]].to_string(index=False))


if __name__ == "__main__":
    main()
