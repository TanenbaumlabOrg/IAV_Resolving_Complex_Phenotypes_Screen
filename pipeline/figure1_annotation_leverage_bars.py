from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42})

ROOT = Path(r".")
sys.path.insert(0, str(ROOT))

from screen_analysis_summary_loader import load_summary_df  # noqa: E402

INPUT_DIR = ROOT / "input_data"
H5_MAIN = ROOT / "data" / "screen_analysis_export_final.h5"
SUMMARY_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi"
FIG_DIR = ROOT / "artifacts" / "figure_1" / "figures"
METHOD_DIR = ROOT / "artifacts" / "figure_1" / "tables"

TRAINING_SUMMARIES = {
    "Infection": INPUT_DIR / "infection_levelonly_training_summary.json",
    "Replication": INPUT_DIR / "replication_spotcount_7feature_training_summary.json",
    "Export": INPUT_DIR / "export_selfnorm_3feature_training_summary.json",
}
CALL_COLUMNS = {
    "Infection": "infected_ever",
    "Replication": "replicating_ever",
    "Export": "exporting_ever",
}
COLORS = {
    "Infection": "#3b6fa8",
    "Replication": "#d99a24",
    "Export": "#4fa267",
}


def fmt_count(n: float) -> str:
    n = int(round(float(n)))
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.0f}k"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def read_data() -> pd.DataFrame:
    with h5py.File(H5_MAIN, "r") as h5:
        summary = load_summary_df(h5, SUMMARY_GROUP, include_ran=False)
    rows = []
    for phenotype, path in TRAINING_SUMMARIES.items():
        with open(path, "r", encoding="utf-8") as handle:
            training = json.load(handle)
        call_col = CALL_COLUMNS[phenotype]
        rows.append(
            {
                "phenotype": phenotype,
                "manual_training_tracks": int(training["n_training_tracks"]),
                "screen_classifier_calls": int(((pd.to_numeric(summary["n_observations"], errors="coerce") > 40) & summary[call_col].notna()).sum()),
                "long_track_calls": int((pd.to_numeric(summary["n_observations"], errors="coerce") > 40).sum()),
                "training_summary": str(path),
            }
        )
    df = pd.DataFrame(rows)
    df["fold_leverage"] = df["screen_classifier_calls"] / df["manual_training_tracks"]
    METHOD_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(METHOD_DIR / "Figure1_annotation_leverage_counts.csv", index=False)
    return df


def draw_log_bar(ax, y: float, x0: float, x1: float, color: str) -> None:
    # Rounded bridge from manual labels to screen-scale classification on a log axis.
    ax.plot([x0, x1], [y, y], color=color, lw=7.0, alpha=0.18, solid_capstyle="round", zorder=1)
    ax.plot([x0, x1], [y, y], color=color, lw=2.0, alpha=0.85, solid_capstyle="round", zorder=2)
    ax.scatter([x0], [y], s=78, facecolor="white", edgecolor=color, linewidth=1.2, zorder=4)
    ax.scatter([x1], [y], s=112, facecolor=color, edgecolor="#172033", linewidth=0.8, zorder=5)


def plot_leverage(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.10, 1.45), dpi=420)
    fig.patch.set_facecolor("#fffaf0")
    ax.set_facecolor("#fffaf0")

    xmin, xmax = 100, 1_000_000
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.45, 2.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#8a94a3")
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.tick_params(axis="x", colors="#667085", labelsize=5.2, width=0.55, length=3, pad=2)
    ax.set_xticks([100, 1_000, 10_000, 100_000, 1_000_000])
    ax.set_xticklabels(["100", "1k", "10k", "100k", "1M"])
    ax.set_xlabel("cells / tracks", fontsize=5.6, color="#667085", labelpad=2)


    y_positions = [1.55, 0.82, 0.09]
    for y, (_, row) in zip(y_positions, df.iterrows()):
        phenotype = row["phenotype"]
        color = COLORS[phenotype]
        manual = row["manual_training_tracks"]
        calls = row["screen_classifier_calls"]
        fold = row["fold_leverage"]
        draw_log_bar(ax, y, manual, calls, color)
        ax.text(xmin, y + 0.25, phenotype, ha="left", va="center", fontsize=5.7, fontweight="bold", color="#172033")
        ax.text(manual, y - 0.20, f"{fmt_count(manual)} labels", ha="center", va="top", fontsize=4.6, color="#667085")
        ax.text(calls, y - 0.20, f"{fmt_count(calls)} calls", ha="center", va="top", fontsize=4.6, color="#667085")
        ax.text(
            calls * 0.78,
            y + 0.21,
            f"{fold:,.0f}x",
            ha="right",
            va="center",
            fontsize=6.2,
            fontweight="bold",
            color=color,
        )

    legend_y = 2.03
    ax.scatter([220], [legend_y], s=34, facecolor="white", edgecolor="#667085", linewidth=0.9, zorder=8)
    ax.text(285, legend_y, "manual training tracks", ha="left", va="center", fontsize=4.7, color="#667085")
    ax.scatter([5400], [legend_y], s=40, facecolor="#667085", edgecolor="#172033", linewidth=0.55, zorder=8)
    ax.text(7300, legend_y, "long-track classifier calls", ha="left", va="center", fontsize=4.7, color="#667085")

    out_png = FIG_DIR / "Figure1_annotation_leverage_bars.png"
    out_svg = FIG_DIR / "Figure1_annotation_leverage_bars.svg"
    fig.savefig(out_png, dpi=420, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_svg, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_png)
    print(out_svg)
    print(df.to_string(index=False))


def main() -> None:
    df = read_data()
    plot_leverage(df)


if __name__ == "__main__":
    main()




