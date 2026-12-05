from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(r".")
H5_MAIN = ROOT / "data" / "screen_analysis_export_final.h5"
DATA = ROOT / "data"
PLOTS = ROOT / "plots"

OUT_CELL = DATA / "replication_probability_detection_corrected_load_cells.csv"
OUT_BIN = DATA / "replication_probability_detection_corrected_load_bins.csv"
OUT_CONTROL_PNG = PLOTS / "replication_probability_detection_corrected_load_curve_controls.png"
OUT_CONTROL_SVG = PLOTS / "replication_probability_detection_corrected_load_curve_controls.svg"
OUT_POOLED_PNG = PLOTS / "replication_probability_detection_corrected_load_curve_pooled.png"
OUT_POOLED_SVG = PLOTS / "replication_probability_detection_corrected_load_curve_pooled.svg"
OUT_FNR_PNG = PLOTS / "replication_probability_detection_sensitivity_by_load_bin.png"
OUT_FNR_SVG = PLOTS / "replication_probability_detection_sensitivity_by_load_bin.svg"

MIN_LIFESPAN = 40
MAX_INF_TP = 8
CONTROL_LABELS = {"nt", "wt", "3xwt"}
CONTROL_COLORS = {"nt": "#2a9d8f", "wt": "#577590", "3xwt": "#355070"}

BIN_DEFS = [
    {"load_bin": "0-4", "left": 0, "right": 4, "mid": 2.0, "false_negative_rate_raw": 0.571},
    {"load_bin": "5-6", "left": 5, "right": 6, "mid": 5.5, "false_negative_rate_raw": 0.375},
    {"load_bin": "7-8", "left": 7, "right": 8, "mid": 7.5, "false_negative_rate_raw": 0.400},
    {"load_bin": "9-10", "left": 9, "right": 10, "mid": 9.5, "false_negative_rate_raw": 0.316},
    {"load_bin": "11-12", "left": 11, "right": 12, "mid": 11.5, "false_negative_rate_raw": 0.238},
    {"load_bin": "13-14", "left": 13, "right": 14, "mid": 13.5, "false_negative_rate_raw": 0.226},
    {"load_bin": "15-16", "left": 15, "right": 16, "mid": 15.5, "false_negative_rate_raw": 0.030},
    {"load_bin": "17-18", "left": 17, "right": 18, "mid": 17.5, "false_negative_rate_raw": 0.100},
    {"load_bin": "19", "left": 19, "right": 19, "mid": 19.0, "false_negative_rate_raw": 0.100},
    {"load_bin": "20-21", "left": 20, "right": 21, "mid": 20.5, "false_negative_rate_raw": 0.059},
    {"load_bin": "22-24", "left": 22, "right": 24, "mid": 23.0, "false_negative_rate_raw": 0.000},
    {"load_bin": "25-28", "left": 25, "right": 28, "mid": 26.5, "false_negative_rate_raw": 0.000},
    {"load_bin": "29-43", "left": 29, "right": 43, "mid": 36.0, "false_negative_rate_raw": 0.069},
]
BIN_TABLE = pd.DataFrame(BIN_DEFS)
BIN_TABLE["false_negative_rate"] = BIN_TABLE["false_negative_rate_raw"].clip(upper=0.5)
BIN_TABLE["sensitivity"] = 1.0 - BIN_TABLE["false_negative_rate"]


def decode_ascii_matrix(arr: np.ndarray) -> np.ndarray:
    return np.array(
        ["".join(chr(int(x)) for x in arr[:, i]).strip().replace("\x00", "") for i in range(arr.shape[1])],
        dtype=object,
    )


def load_selected_cells() -> pd.DataFrame:
    with h5py.File(H5_MAIN, "r") as h5:
        g = h5["summary_with_condition_label"]
        df = pd.DataFrame(
            {
                "condition_label": decode_ascii_matrix(g["condition_label"][()]),
                "plate": g["unique_plate_index"][0].astype(int),
                "well_id": g["unique_condition_index"][0].astype(int),
                "infected_ever": g["infected_ever"][0].astype(float),
                "replicating_ever": g["replicating_ever"][0].astype(float),
                "infected_onset_time": g["infected_onset_time"][0].astype(float),
                "first_time_index": g["first_time_index"][0].astype(float),
                "last_time_index": g["last_time_index"][0].astype(float),
                "feature43_max_pre9": g["feature43_max_pre9"][0].astype(float),
            }
        )
    df["condition_label_lower"] = df["condition_label"].str.lower()
    df["lifespan"] = df["last_time_index"] - df["first_time_index"] + 1
    selected = df.loc[
        (df["lifespan"] >= MIN_LIFESPAN)
        & (df["infected_ever"] == 1)
        & (df["infected_onset_time"] <= MAX_INF_TP)
        & df["feature43_max_pre9"].notna()
    ].copy()
    selected["replicating_ever"] = selected["replicating_ever"].fillna(0).astype(int)
    return selected


def assign_load_bin(load: float) -> str | None:
    for item in BIN_DEFS:
        if load >= item["left"] and load <= item["right"]:
            return str(item["load_bin"])
    return None


def summarize_bins(cells: pd.DataFrame) -> pd.DataFrame:
    cells = cells.copy()
    cells["load_bin"] = cells["feature43_max_pre9"].map(assign_load_bin)
    cells = cells.loc[cells["load_bin"].notna()].copy()
    cells["group"] = np.where(cells["condition_label_lower"].isin(CONTROL_LABELS), cells["condition_label_lower"], "screen")

    rows = []
    groupings = [
        ("pooled_controls", cells.loc[cells["condition_label_lower"].isin(CONTROL_LABELS)]),
        ("all_selected_cells", cells),
        ("screen_genes", cells.loc[~cells["condition_label_lower"].isin(CONTROL_LABELS)]),
    ]
    for group in sorted(CONTROL_LABELS):
        groupings.append((group, cells.loc[cells["condition_label_lower"] == group]))

    for group_name, grp in groupings:
        for _, b in BIN_TABLE.iterrows():
            sub = grp.loc[grp["load_bin"] == b["load_bin"]]
            n = int(len(sub))
            n_rep = int(sub["replicating_ever"].sum()) if n else 0
            observed = n_rep / n if n else np.nan
            sensitivity = float(b["sensitivity"])
            corrected_uncapped = observed / sensitivity if n and sensitivity > 0 else np.nan
            corrected = min(corrected_uncapped, 1.0) if np.isfinite(corrected_uncapped) else np.nan
            rows.append(
                {
                    "group": group_name,
                    "load_bin": b["load_bin"],
                    "load_midpoint_for_plot": b["mid"],
                    "false_negative_rate_raw": b["false_negative_rate_raw"],
                    "false_negative_rate": b["false_negative_rate"],
                    "sensitivity": sensitivity,
                    "n_infected_selected": n,
                    "n_replicating_observed": n_rep,
                    "observed_replication_probability": observed,
                    "detection_corrected_probability_uncapped": corrected_uncapped,
                    "detection_corrected_probability": corrected,
                    "was_capped_at_one": bool(np.isfinite(corrected_uncapped) and corrected_uncapped > 1.0),
                }
            )
    return pd.DataFrame(rows)


def plot_fnr() -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=220)
    x = np.arange(len(BIN_TABLE))
    ax.bar(x - 0.18, BIN_TABLE["false_negative_rate"], width=0.36, color="#d00000", alpha=0.78, label="false negative rate")
    ax.bar(x + 0.18, BIN_TABLE["sensitivity"], width=0.36, color="#2a9d8f", alpha=0.78, label="sensitivity")
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_TABLE["load_bin"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("max spot count pre-TP8 (`feature43_max_pre9` bin)")
    ax.set_ylabel("fraction")
    ax.set_title("Replication Detection Sensitivity Used For Bin-Level Correction")
    ax.legend(loc="center right", frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT_FNR_PNG, bbox_inches="tight")
    fig.savefig(OUT_FNR_SVG, bbox_inches="tight")
    plt.close(fig)


def plot_pooled(bin_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.4), dpi=220)
    for group, color, label in [
        ("pooled_controls", "#111111", "pooled controls"),
        ("all_selected_cells", "#8d99ae", "all selected cells"),
        ("screen_genes", "#adb5bd", "screen genes"),
    ]:
        sub = bin_df.loc[bin_df["group"] == group].sort_values("load_midpoint_for_plot")
        ax.plot(
            sub["load_midpoint_for_plot"],
            sub["observed_replication_probability"],
            linestyle="--",
            marker="o",
            color=color,
            linewidth=1.7,
            alpha=0.65,
            label=f"{label} observed",
        )
        ax.plot(
            sub["load_midpoint_for_plot"],
            sub["detection_corrected_probability"],
            linestyle="-",
            marker="s",
            color=color,
            linewidth=2.2,
            alpha=0.95,
            label=f"{label} corrected",
        )
    capped = bin_df.loc[(bin_df["group"] == "pooled_controls") & bin_df["was_capped_at_one"]]
    if not capped.empty:
        ax.scatter(capped["load_midpoint_for_plot"], capped["detection_corrected_probability"], marker="^", s=85, color="#d00000", zorder=6)
    ax.set_xticks(BIN_TABLE["mid"])
    ax.set_xticklabels(BIN_TABLE["load_bin"])
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("max spot count pre-TP8 (`feature43_max_pre9` bin)")
    ax.set_ylabel("replication probability")
    ax.set_title("Replication Probability vs Load: Observed and False-Negative Corrected")
    ax.legend(loc="lower right", frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT_POOLED_PNG, bbox_inches="tight")
    fig.savefig(OUT_POOLED_SVG, bbox_inches="tight")
    plt.close(fig)


def plot_controls(bin_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.4), dpi=220)
    for group in ["nt", "wt", "3xwt"]:
        sub = bin_df.loc[bin_df["group"] == group].sort_values("load_midpoint_for_plot")
        color = CONTROL_COLORS[group]
        ax.plot(
            sub["load_midpoint_for_plot"],
            sub["observed_replication_probability"],
            linestyle="--",
            marker="o",
            color=color,
            linewidth=1.7,
            alpha=0.55,
        )
        ax.plot(
            sub["load_midpoint_for_plot"],
            sub["detection_corrected_probability"],
            linestyle="-",
            marker="s",
            color=color,
            linewidth=2.2,
            alpha=0.95,
            label=f"{group} corrected",
        )
    ax.set_xticks(BIN_TABLE["mid"])
    ax.set_xticklabels(BIN_TABLE["load_bin"])
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("max spot count pre-TP8 (`feature43_max_pre9` bin)")
    ax.set_ylabel("replication probability")
    ax.set_title("Control Load Relationship After False-Negative Correction")
    handles = [
        Line2D([0], [0], color="#6c757d", linestyle="--", marker="o", label="observed"),
        Line2D([0], [0], color="#6c757d", linestyle="-", marker="s", label="corrected"),
        Line2D([0], [0], color=CONTROL_COLORS["nt"], linestyle="-", label="nt"),
        Line2D([0], [0], color=CONTROL_COLORS["wt"], linestyle="-", label="wt"),
        Line2D([0], [0], color=CONTROL_COLORS["3xwt"], linestyle="-", label="3xwt"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT_CONTROL_PNG, bbox_inches="tight")
    fig.savefig(OUT_CONTROL_SVG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    cells = load_selected_cells()
    cells["load_bin"] = cells["feature43_max_pre9"].map(assign_load_bin)
    cells.to_csv(OUT_CELL, index=False)
    bin_df = summarize_bins(cells)
    bin_df.to_csv(OUT_BIN, index=False)
    plot_fnr()
    plot_pooled(bin_df)
    plot_controls(bin_df)
    print(f"wrote {OUT_BIN}")
    print(f"wrote {OUT_FNR_PNG}")
    print(f"wrote {OUT_POOLED_PNG}")
    print(f"wrote {OUT_CONTROL_PNG}")


if __name__ == "__main__":
    main()
