"""Show local-density variation between plates and among wells within plates."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "sans-serif"
import matplotlib.pyplot as plt


ROOT = Path(r".")
SOURCE = (
    ROOT
    / "artifacts/figure_2/tables/Density_Metric_Benchmark"
    / "density_metric_well_coordinates.csv"
)
OUT = ROOT / "artifacts/figure_2/figures/supplementary/Density_Across_Plates"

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

PLOTS = {
    "neighbors100": {
        "label": "Mean neighbors within 100 px",
        "stem": "Figure2S_neighbors_100px_across_plates_and_wells",
    },
    "gaussian20": {
        "label": "Mean local Gaussian density (20 px)",
        "stem": "Figure2S_gaussian_density_20px_across_plates_and_wells",
    },
    "mean_nuclear_area_px2": {
        "label": "Mean nuclear area at T1 (px$^2$)",
        "stem": "Figure2S_nuclear_size_across_plates_and_wells",
    },
}


def plot_distribution(ax: plt.Axes, data: pd.DataFrame, metric: str, label: str) -> None:
    rng = np.random.default_rng(20261112)
    plates = sorted(data.plate.unique())
    values = [data.loc[data.plate.eq(plate), metric].dropna().to_numpy(float) for plate in plates]

    violins = ax.violinplot(
        values,
        positions=plates,
        widths=0.78,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.35,
    )
    for plate, body in zip(plates, violins["bodies"]):
        body.set_facecolor(PLATE_COLORS[int(plate)])
        body.set_edgecolor(PLATE_COLORS[int(plate)])
        body.set_alpha(0.20)
        body.set_linewidth(1.0)

    for plate, vals in zip(plates, values):
        jitter = rng.uniform(-0.20, 0.20, size=len(vals))
        ax.scatter(
            plate + jitter,
            vals,
            s=23,
            facecolor=PLATE_COLORS[int(plate)],
            edgecolor="#26313a",
            linewidth=0.35,
            alpha=0.78,
            zorder=3,
        )
        q1, median, q3 = np.nanpercentile(vals, [25, 50, 75])
        ax.vlines(plate, q1, q3, color="#1f2933", linewidth=2.2, zorder=4)
        ax.hlines(median, plate - 0.16, plate + 0.16, color="#1f2933", linewidth=2.2, zorder=5)

    ax.set_xlim(0.45, 8.55)
    ax.set_xticks(plates, [f"{int(plate)}" for plate in plates])
    ax.set_xlabel("Plate")
    ax.set_ylabel(label)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = pd.read_csv(SOURCE)
    for metric, spec in PLOTS.items():
        fig, ax = plt.subplots(figsize=(6.0, 4.5), constrained_layout=True)
        plot_distribution(ax, data, metric, spec["label"])
        save(fig, spec["stem"])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), constrained_layout=True)
    for ax, (metric, spec) in zip(axes, list(PLOTS.items())[:2]):
        plot_distribution(ax, data, metric, spec["label"])
    save(fig, "Figure2S_density_features_across_plates_and_wells_comparison")

    summary = (
        data.groupby("plate", as_index=False)
        .agg(
            n_wells=("well_id", "size"),
            neighbors100_median=("neighbors100", "median"),
            neighbors100_q1=("neighbors100", lambda x: x.quantile(0.25)),
            neighbors100_q3=("neighbors100", lambda x: x.quantile(0.75)),
            gaussian20_median=("gaussian20", "median"),
            gaussian20_q1=("gaussian20", lambda x: x.quantile(0.25)),
            gaussian20_q3=("gaussian20", lambda x: x.quantile(0.75)),
            nuclear_area_median=("mean_nuclear_area_px2", "median"),
            nuclear_area_q1=("mean_nuclear_area_px2", lambda x: x.quantile(0.25)),
            nuclear_area_q3=("mean_nuclear_area_px2", lambda x: x.quantile(0.75)),
        )
    )
    method_out = ROOT / "artifacts/figure_2/tables/supplementary/Density_Across_Plates"
    method_out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(method_out / "density_feature_plate_summaries.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Plotted {len(data)} wells to {OUT}")


if __name__ == "__main__":
    main()
