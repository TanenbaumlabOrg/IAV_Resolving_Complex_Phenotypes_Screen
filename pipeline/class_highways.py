from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, PathPatch
import numpy as np
import pandas as pd


mpl.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["pdf.fonttype"] = 42

HERE = Path(__file__).resolve().parent
LOCAL_INPUT = HERE / "curated6_success_cells_exportp075_oldroute1_removed.csv"
if LOCAL_INPUT.exists():
    INPUT = LOCAL_INPUT
    FIGURE_DIR = HERE
    METHODS_DIR = HERE / "parallel_highways_methods"
else:
    PRODUCTION_DIR = next(
        (parent for parent in HERE.parents if parent.name == "artifacts"),
        None,
    )
    if PRODUCTION_DIR is None:
        # The reproduction runner overrides these module variables after import.
        # Safe local defaults also allow an isolated smoke test of this renderer.
        INPUT = HERE / "curated6_success_cells_exportp075_oldroute1_removed.csv"
        FIGURE_DIR = HERE / "standalone_output" / "figures"
        METHODS_DIR = HERE / "standalone_output" / "methods"
    else:
        INPUT = (
            PRODUCTION_DIR
            / "figure_5"
            / "class_analysis"
            / "tables"
           
            / "curated6_success_cells_exportp075_oldroute1_removed.csv"
        )
        FIGURE_DIR = HERE.parents[1] / "figures"
        METHODS_DIR = HERE.parents[1] / "tables" / "Parallel_highways"

STEM = "class_highways"
INK = "#111827"
MUTED = "#596579"

ROUTES = [
    "early_compact_regular",
    "fast_rep_regular_export",
    "late_fastish_progression",
    "early_regular_slower_export",
    "mid_late_slow_rep",
    "slow_export",
]
ROUTE_NUMBER = {route: index for index, route in enumerate(ROUTES, start=1)}
ROUTE_COLOR = {
    "early_compact_regular": "#3b6ea8",
    "fast_rep_regular_export": "#5aa469",
    "late_fastish_progression": "#c85a54",
    "early_regular_slower_export": "#60a5b8",
    "mid_late_slow_rep": "#b56576",
    "slow_export": "#7b5ea7",
}

DISPLAY = [
    ("nt", "siControl"),
    ("NP", "NP"),
    ("MX1", "MX1"),
    ("RIN2", "RIN2"),
    ("CRKL", "CRKL"),
    ("ANXA8", "ANXA8"),
    ("AURKB", "AURKB"),
    ("IPO7", "IPO7"),
]


def highway_path(lane_x):
    # Every colored route shares a short start and end segment. Drawing routes
    # from smallest to largest fraction leaves the dominant route visible there.
    vertices = [
        (0.50, 0.94),
        (0.50, 0.84),
        (0.50, 0.78),
        (lane_x, 0.78),
        (lane_x, 0.72),
        (lane_x, 0.28),
        (lane_x, 0.22),
        (0.50, 0.22),
        (0.50, 0.16),
        (0.50, 0.06),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
    ]
    return MplPath(vertices, codes)


def fractions_for(cells, label):
    if label.lower() == "nt":
        subset = cells[cells["condition_label_lower"].eq("nt")]
    else:
        subset = cells[cells["condition_label"].astype(str).str.upper().eq(label.upper())]
    counts = subset["curated6_route"].value_counts().reindex(ROUTES, fill_value=0)
    total = int(counts.sum())
    fractions = counts.astype(float) / total if total else counts.astype(float)
    return fractions, total


def draw_highways(ax, fractions, title):
    lane_positions = np.linspace(0.13, 0.87, len(ROUTES))
    draw_order = sorted(ROUTES, key=lambda route: float(fractions[route]))
    lane_for_route = dict(zip(ROUTES, lane_positions))

    for route in draw_order:
        fraction = float(fractions[route])
        # The most recent final map used the width1p5 variant: the
        # fraction-dependent component is exaggerated 1.5-fold.
        linewidth = 0.435 * (2.1 + 33.0 * 1.5 * max(fraction, 0.0) ** 1.28)
        ax.add_patch(
            PathPatch(
                highway_path(lane_for_route[route]),
                facecolor="none",
                edgecolor=ROUTE_COLOR[route],
                linewidth=linewidth,
                capstyle="round",
                joinstyle="round",
                alpha=0.90 if fraction > 0 else 0.16,
                zorder=2 + fraction,
            )
        )

    for point in ((0.50, 0.94), (0.50, 0.06)):
        ax.add_patch(
            Circle(point, 0.026, facecolor=INK, edgecolor="white", linewidth=0.8, zorder=10)
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, pad=2)


def main():
    cells = pd.read_csv(INPUT)
    if "condition_label_lower" not in cells:
        cells["condition_label_lower"] = cells["condition_label"].astype(str).str.lower()

    profiles = []
    fig, axes = plt.subplots(2, 4, figsize=(8.4, 4.55))
    for ax, (key, title) in zip(axes.ravel(), DISPLAY):
        fractions, total = fractions_for(cells, key)
        draw_highways(ax, fractions, title)
        row = {"condition": title, "n_successful_cells": total}
        for route in ROUTES:
            row[f"route_{ROUTE_NUMBER[route]}_fraction"] = float(fractions[route])
        profiles.append(row)

    legend_ax = fig.add_axes([0.16, 0.005, 0.68, 0.085])
    legend_ax.axis("off")
    # The assembled panel contains eight condition maps. Keep the route key in
    # a separate strip rather than replacing the eighth map with a legend.
    legend_ax.text = lambda *args, **kwargs: None
    handles = [
        Line2D(
            [0],
            [0],
            color=ROUTE_COLOR[route],
            linewidth=4,
            solid_capstyle="round",
            label=f"Route {ROUTE_NUMBER[route]}",
        )
        for route in ROUTES
    ]
    legend_ax.text(
        0.08,
        0.88,
        "Highways",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
        transform=legend_ax.transAxes,
    )
    legend_ax.text(
        0.08,
        0.80,
        "faster  →  slower",
        fontsize=8.3,
        color=MUTED,
        transform=legend_ax.transAxes,
    )
    legend_ax.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.5),
        ncol=6,
        frameon=False,
        fontsize=8.3,
        handlelength=2.8,
        labelspacing=0.75,
        columnspacing=1.1,
    )

    fig.subplots_adjust(left=0.025, right=0.985, top=0.94, bottom=0.12, wspace=0.20, hspace=0.20)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    METHODS_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        output = FIGURE_DIR / f"{STEM}.{extension}"
        fig.savefig(output, dpi=300 if extension == "png" else None, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    pd.DataFrame(profiles).to_csv(METHODS_DIR / f"{STEM}_route_fractions.csv", index=False)
    print(f"Input: {INPUT}")
    print(pd.DataFrame(profiles).to_string(index=False))
    print(f"Saved: {FIGURE_DIR / f'{STEM}.png'}")


if __name__ == "__main__":
    main()
