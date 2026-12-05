"""Reproduce the fixed illustrative entry and export traces in Figure S2.

The cell identifiers are manuscript display choices. They are not selected
again from classifier performance during reproduction. Labels and event times
come from the freshly refitted out-of-fold predictions, while the plotted spot
counts and nuclear intensity are read directly from the training HDF5.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


BUNDLE = Path(__file__).resolve().parents[2]
MAIN_CODE = BUNDLE / "pipeline"
if str(MAIN_CODE) not in sys.path:
    sys.path.insert(0, str(MAIN_CODE))

from data_io import read_table
from export_timing import baseline_mean3
from make_timing_prediction_scatter_90pct import clean_svg_for_illustrator


SOURCE = MAIN_CODE / "validation" / "models_historical"
HDF5 = None
OUT = BUNDLE / "figures" / "supplementary"
COLORS = ["#287c76", "#be6b37", "#5368a0"]
SELECTED = {
    "entry": {
        "positive": [21523, 34266, 34677],
        "negative": [21435, 26246, 34269],
    },
    "export": {
        "positive": [34286, 21635, 34404],
        "negative": [34316, 34433, 34312],
    },
}


def _selected_ids():
    return [
        cell
        for task in SELECTED.values()
        for group in ("positive", "negative")
        for cell in task[group]
    ]


def _load_traces():
    if HDF5 is None:
        raise RuntimeError("The reproduction entry point must set HDF5.")
    ids = read_table(HDF5, "meta_data", ["unique_identifier"]).iloc[:, 0].to_numpy()
    keep = np.isin(ids, _selected_ids())
    times = read_table(HDF5, "time_index").iloc[:, 0].to_numpy()[keep]
    signals = read_table(
        HDF5,
        "feature_data",
        ["intensity_mean-1_nucleus", "spots"],
    ).loc[keep].reset_index(drop=True)
    data = pd.DataFrame(
        {
            "unique_identifier": ids[keep].astype(int),
            "tp": times.astype(float),
            "spots": signals["spots"].to_numpy(float),
            "nuclear_intensity": signals["intensity_mean-1_nucleus"].to_numpy(float),
        }
    )
    tracks = {}
    for cell, block in data.groupby("unique_identifier", sort=True):
        block = block.sort_values("tp").copy()
        block["normalized_nuclear_intensity"] = (
            block["nuclear_intensity"]
            / baseline_mean3(block["nuclear_intensity"].to_numpy(float))
        )
        tracks[int(cell)] = block
    missing = sorted(set(_selected_ids()) - set(tracks))
    if missing:
        raise RuntimeError(f"Selected Figure S2 cells are absent from the HDF5: {missing}")
    return tracks


def _selection_table(task):
    order = SELECTED[task]["positive"] + SELECTED[task]["negative"]
    file_task = "infection" if task == "entry" else task
    cv = pd.read_csv(SOURCE / f"{file_task}_cv_predictions.csv").set_index("unique_identifier")
    timing = pd.read_csv(SOURCE / f"{file_task}_timing_predictions.csv").set_index("unique_identifier")
    selected = cv.loc[order].reset_index()
    selected["display_group"] = ["positive"] * 3 + ["negative"] * 3
    expected = np.array([1, 1, 1, 0, 0, 0])
    if not np.array_equal(selected["label"].to_numpy(int), expected):
        raise RuntimeError(f"{task}: a fixed illustrative cell changed manual class")
    if not np.array_equal(selected["base_prediction"].to_numpy(int), expected):
        raise RuntimeError(f"{task}: a fixed illustrative cell is no longer a base true positive/negative")
    selected["annotated_tp"] = np.nan
    selected["predicted_tp"] = np.nan
    for row_index, cell in enumerate(order[:3]):
        selected.loc[row_index, "annotated_tp"] = timing.loc[cell, "annotated_time_point"]
        selected.loc[row_index, "predicted_tp"] = timing.loc[cell, "predicted_time_point"]
    return selected


def _marker_value(track, tp, column):
    if not np.isfinite(tp):
        return np.nan
    index = np.argmin(np.abs(track["tp"].to_numpy(float) - float(tp)))
    return float(track.iloc[index][column])


def _entry_panel(ax, selected, tracks, positive):
    rows = selected.loc[selected.display_group.eq("positive" if positive else "negative")]
    for color, row in zip(COLORS, rows.itertuples(index=False)):
        track = tracks[int(row.unique_identifier)]
        track = track.loc[(track.tp - 1) * 15 <= 240]
        x = (track.tp - 1) * 15
        y = track.spots
        ax.plot(x, y, color=color, lw=1.5, label=f"Cell {int(row.unique_identifier)}")
        ax.plot(
            x,
            y.rolling(3, center=True, min_periods=1).median(),
            color=color,
            lw=1.5,
            ls=":",
        )
        if positive:
            for field, size, filled in (
                ("annotated_tp", 62, False),
                ("predicted_tp", 18, True),
            ):
                tp = float(getattr(row, field))
                value = _marker_value(track, tp, "spots")
                ax.scatter(
                    [(tp - 1) * 15],
                    [value],
                    s=size,
                    facecolors=color if filled else "none",
                    edgecolors=color,
                    lw=1.2,
                    zorder=5,
                )
    ax.set(
        title=f"Entry: true {'positives' if positive else 'negatives'}",
        xlabel="Time (min)",
        ylabel="Spot count",
        xlim=(0, 240),
        ylim=(-0.5, 28),
    )
    ax.set_xticks(np.arange(0, 241, 60))
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def _export_panel(ax, selected, tracks, positive):
    rows = selected.loc[selected.display_group.eq("positive" if positive else "negative")]
    for color, row in zip(COLORS, rows.itertuples(index=False)):
        track = tracks[int(row.unique_identifier)]
        x = (track.tp - 1) * 15
        y = track.normalized_nuclear_intensity
        ax.plot(x, y, color=color, lw=1.5, label=f"Cell {int(row.unique_identifier)}")
        if positive:
            for field, size, filled in (
                ("annotated_tp", 62, False),
                ("predicted_tp", 18, True),
            ):
                tp = float(getattr(row, field))
                value = _marker_value(track, tp, "normalized_nuclear_intensity")
                ax.scatter(
                    [(tp - 1) * 15],
                    [value],
                    s=size,
                    facecolors=color if filled else "none",
                    edgecolors=color,
                    lw=1.2,
                    zorder=5,
                )
    xmax = max((tracks[int(cell)].tp.max() - 1) * 15 for cell in rows.unique_identifier)
    ax.set(
        title=f"Export: true {'positives' if positive else 'negatives'}",
        xlabel="Time (min)",
        ylabel="Normalized nuclear intensity",
        xlim=(0, xmax),
        ylim=(0, 1.4),
    )
    ax.set_xticks(np.arange(0, xmax + 1, 240))
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, stem):
    raw = OUT / f"{stem}_raw.svg"
    fig.savefig(raw, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    clean_svg_for_illustrator(raw, OUT / f"{stem}.svg", OUT / f"{stem}.ai")
    plt.close(fig)


def _draw(task, selected, tracks):
    fig, axes = plt.subplots(2, 1, figsize=(5.0, 6.5), constrained_layout=True)
    panel = _entry_panel if task == "entry" else _export_panel
    panel(axes[0], selected, tracks, True)
    panel(axes[1], selected, tracks, False)
    handles = [
        Line2D([], [], color=".2", marker="o", mfc="none", ls="none", label="Annotated onset"),
        Line2D([], [], color=".2", marker="o", markersize=4, ls="none", label="Predicted onset"),
    ]
    if task == "entry":
        handles = [
            Line2D([], [], color=".2", lw=1.5, label="Raw counts"),
            Line2D([], [], color=".2", lw=1.5, ls=":", label="3-frame moving median"),
            *handles,
        ]
    else:
        handles.insert(0, Line2D([], [], color=".2", lw=1.5, label="Nuclear intensity"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    _save(fig, f"representative_{task}_traces")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tracks = _load_traces()
    for task in ("entry", "export"):
        selected = _selection_table(task)
        selected.to_csv(OUT / f"representative_{task}_traces_selected_cells.csv", index=False)
        full = pd.concat(
            [tracks[int(cell)].assign(display_task=task) for cell in selected.unique_identifier],
            ignore_index=True,
        )
        full.to_csv(OUT / f"representative_{task}_traces_selected_full_traces.csv", index=False)
        _draw(task, selected, tracks)


if __name__ == "__main__":
    main()
