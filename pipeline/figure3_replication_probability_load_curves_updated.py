from __future__ import annotations

import sys
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(r".")
sys.path.insert(0, str(ROOT))
from make_r02_sorted_normalized_plots import load_summary_df  # noqa: E402

H5_PATH = ROOT / "data" / "screen_analysis_export_final.h5"
OUT_FIG = ROOT / "artifacts" / "figure_3" / "figures"
OUT_METHOD = ROOT / "artifacts" / "figure_3" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_METHOD.mkdir(parents=True, exist_ok=True)

UPDATED_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi"
CONTROL_LABELS = ["nt", "wt", "3xwt"]
CONTROL_SET = set(CONTROL_LABELS)
CONTROL_COLORS = {"nt": "#2a9d8f", "wt": "#577590", "3xwt": "#355070", "pooled_controls": "#111827", "pooled_nt_wt": "#111827"}
LOAD_FEATURE = "feature43_max_pre9_repminus2"
MIN_LIFESPAN = 40
MAX_INF_TP = 8
MIN_BIN_CELLS_CONTROL = 10
MIN_BIN_CELLS_POOLED = 20
SMOOTH_SIGMA_SPOTS = 1.5
SMOOTH_MIN_EFFECTIVE_N = 8.0
WILSON_Z = 1.96

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.8,
})


def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = WILSON_Z) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = np.divide(k, n, out=np.full_like(k, np.nan), where=n > 0)
    denom = 1 + (z * z / n)
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    lo = np.clip(center - half, 0, 1)
    hi = np.clip(center + half, 0, 1)
    lo[n <= 0] = np.nan
    hi[n <= 0] = np.nan
    return lo, hi


def prepare_summary() -> pd.DataFrame:
    with h5py.File(H5_PATH, "r") as h5:
        df = load_summary_df(h5, UPDATED_GROUP)
    needed = [
        "condition_label",
        "unique_cell_label_all",
        "unique_condition_index",
        "unique_plate_index",
        "first_time_index",
        "last_time_index",
        "infected_ever",
        "infected_onset_time",
        "replicating_ever",
        LOAD_FEATURE,
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns in {UPDATED_GROUP}: {missing}")
    for col in needed:
        if col != "condition_label":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["condition_label_lower"] = df["condition_label"].astype(str).str.lower()
    df["plate"] = df["unique_plate_index"].astype("Int64")
    df["well_id"] = df["unique_condition_index"].astype("Int64")
    df["lifespan"] = df["last_time_index"] - df["first_time_index"] + 1
    return df


def selected_cells(df: pd.DataFrame) -> pd.DataFrame:
    cells = df.loc[
        df["condition_label_lower"].isin(CONTROL_SET)
        & (df["lifespan"] >= MIN_LIFESPAN)
        & (df["infected_ever"] == 1)
        & (df["infected_onset_time"] <= MAX_INF_TP)
        & df[LOAD_FEATURE].notna()
    ].copy()
    cells["replicating_ever"] = cells["replicating_ever"].fillna(0).astype(int)
    cells["load_pre9_repminus2"] = cells[LOAD_FEATURE].astype(float)
    cells["load_floor"] = np.floor(cells["load_pre9_repminus2"]).astype(int)
    return cells[
        [
            "condition_label",
            "condition_label_lower",
            "plate",
            "well_id",
            "replicating_ever",
            "load_pre9_repminus2",
            "load_floor",
        ]
    ].copy()


def summarize_curves(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groupings: list[tuple[str, pd.DataFrame, int]] = []
    for group, grp in cells.groupby("condition_label_lower", sort=True):
        groupings.append((group, grp, MIN_BIN_CELLS_CONTROL))
    groupings.append(("pooled_controls", cells, MIN_BIN_CELLS_POOLED))
    groupings.append((
        "pooled_nt_wt",
        cells.loc[cells["condition_label_lower"].isin(["nt", "wt"])].copy(),
        MIN_BIN_CELLS_POOLED,
    ))

    for group, grp, min_cells in groupings:
        for load, sub in grp.groupby("load_floor", sort=True):
            n = int(len(sub))
            n_rep = int(sub["replicating_ever"].sum())
            lo, hi = wilson_ci(np.array([n_rep], dtype=float), np.array([n], dtype=float))
            rows.append({
                "annotation_set": "Updated annotations",
                "group": group,
                "load_floor": int(load),
                "mean_load": float(sub["load_pre9_repminus2"].mean()),
                "n_infected": n,
                "n_replicating": n_rep,
                "replication_probability": n_rep / n if n else np.nan,
                "wilson95_low": float(lo[0]),
                "wilson95_high": float(hi[0]),
                "passes_min_cells": n >= min_cells,
                "min_bin_cells": min_cells,
            })
    return pd.DataFrame(rows)


def smooth_curves(curves: pd.DataFrame) -> pd.DataFrame:
    rows = []
    max_load = int(max(43, curves["load_floor"].max()))
    load_grid = np.arange(0, max_load + 1, dtype=int)
    for group, grp in curves.groupby("group", sort=True):
        n = np.zeros(load_grid.size, dtype=float)
        r = np.zeros(load_grid.size, dtype=float)
        idx = grp["load_floor"].to_numpy(dtype=int)
        valid = (idx >= 0) & (idx <= max_load)
        n[idx[valid]] = grp.loc[valid, "n_infected"].to_numpy(dtype=float)
        r[idx[valid]] = grp.loc[valid, "n_replicating"].to_numpy(dtype=float)
        n_smooth = gaussian_filter1d(n, sigma=SMOOTH_SIGMA_SPOTS, mode="nearest")
        r_smooth = gaussian_filter1d(r, sigma=SMOOTH_SIGMA_SPOTS, mode="nearest")
        prob = np.divide(r_smooth, n_smooth, out=np.full_like(r_smooth, np.nan), where=n_smooth > 0)
        ci_low, ci_high = wilson_ci(r_smooth, n_smooth)
        for load, ns, rs, ps, lo, hi in zip(load_grid, n_smooth, r_smooth, prob, ci_low, ci_high):
            rows.append({
                "annotation_set": "Updated annotations",
                "group": group,
                "load_floor": int(load),
                "smoothed_effective_n": float(ns),
                "smoothed_replicating": float(rs),
                "smoothed_replication_probability": float(ps) if np.isfinite(ps) else np.nan,
                "smoothed_wilson95_low": float(lo) if np.isfinite(lo) else np.nan,
                "smoothed_wilson95_high": float(hi) if np.isfinite(hi) else np.nan,
                "passes_smooth_min_n": bool(ns >= SMOOTH_MIN_EFFECTIVE_N),
                "smooth_sigma_spots": SMOOTH_SIGMA_SPOTS,
            })
    return pd.DataFrame(rows)


def plot_separate(curves: pd.DataFrame, smoothed: pd.DataFrame) -> None:
    raw_df = curves.loc[curves["passes_min_cells"] & curves["group"].isin(CONTROL_LABELS)].copy()
    smooth_df = smoothed.loc[smoothed["passes_smooth_min_n"] & smoothed["group"].isin(CONTROL_LABELS)].copy()
    fig, ax = plt.subplots(figsize=(7.3, 5.0), dpi=260)
    for group in CONTROL_LABELS:
        raw = raw_df.loc[raw_df["group"] == group].sort_values("load_floor")
        ax.scatter(raw["load_floor"], raw["replication_probability"], s=13, color=CONTROL_COLORS[group], alpha=0.55, edgecolor="white", linewidth=0.25, zorder=50, clip_on=False)
        sub = smooth_df.loc[smooth_df["group"] == group].sort_values("load_floor")
        x = sub["load_floor"].to_numpy(dtype=float)
        y = sub["smoothed_replication_probability"].to_numpy(dtype=float)
        lo = sub["smoothed_wilson95_low"].to_numpy(dtype=float)
        hi = sub["smoothed_wilson95_high"].to_numpy(dtype=float)
        ax.fill_between(x, lo, hi, color=CONTROL_COLORS[group], alpha=0.14, linewidth=0, zorder=2)
        ax.plot(x, y, color=CONTROL_COLORS[group], lw=2.4, label=group.upper() if group != "3xwt" else "3xWT", zorder=3)
    ax.set_xlabel("Pre-replication-safe infection load")
    ax.set_ylabel("Replication probability")
    ax.set_title("Replication probability scales with infection load")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, 43.5)
    ax.grid(alpha=0.18)
    ax.legend(loc="lower right", frameon=False, title="control")
    fig.text(0.03, 0.02, f"Updated annotations only; shaded bands are approximate 95% Wilson CIs around smoothed effective counts; sigma={SMOOTH_SIGMA_SPOTS}.", fontsize=7.8, color="#6b7280")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUT_FIG / "Figure3_replication_probability_load_curve_controls_separate.png", dpi=320, bbox_inches="tight")
    fig.savefig(OUT_FIG / "Figure3_replication_probability_load_curve_controls_separate.svg", bbox_inches="tight")
    plt.close(fig)


def plot_figure3f_nt_wt(curves: pd.DataFrame, smoothed: pd.DataFrame) -> None:
    """Render the accepted main panel without the high-MOI untreated control."""
    groups = ["nt", "wt"]
    labels = {"nt": "siControl", "wt": "untreated"}
    raw_df = curves.loc[curves["passes_min_cells"] & curves["group"].isin(groups)].copy()
    smooth_df = smoothed.loc[
        smoothed["passes_smooth_min_n"] & smoothed["group"].isin(groups)
    ].copy()

    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=260)
    for group in groups:
        raw = raw_df.loc[raw_df["group"] == group].sort_values("load_floor")
        ax.scatter(
            raw["load_floor"],
            raw["replication_probability"],
            s=13,
            color=CONTROL_COLORS[group],
            alpha=0.55,
            edgecolor="white",
            linewidth=0.25,
            zorder=50,
            clip_on=False,
        )
        sub = smooth_df.loc[smooth_df["group"] == group].sort_values("load_floor")
        x = sub["load_floor"].to_numpy(dtype=float)
        y = sub["smoothed_replication_probability"].to_numpy(dtype=float)
        lo = sub["smoothed_wilson95_low"].to_numpy(dtype=float)
        hi = sub["smoothed_wilson95_high"].to_numpy(dtype=float)
        ax.fill_between(x, lo, hi, color=CONTROL_COLORS[group], alpha=0.14, linewidth=0, zorder=2)
        ax.plot(x, y, color=CONTROL_COLORS[group], lw=2.4, label=labels[group], zorder=3)

    ax.set_xlabel("bona fide vRNPs")
    ax.set_ylabel("Replication probability")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, 35.5)
    ax.grid(alpha=0.18)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(pad=0.7)
    fig.savefig(OUT_FIG / "Figure3F_replication_probability_load_curve_nt_wt.png", dpi=320)
    fig.savefig(OUT_FIG / "Figure3F_replication_probability_load_curve_nt_wt.svg")
    plt.close(fig)


def plot_pooled(curves: pd.DataFrame, smoothed: pd.DataFrame) -> None:
    raw = curves.loc[curves["passes_min_cells"] & (curves["group"] == "pooled_controls")].sort_values("load_floor")
    sub = smoothed.loc[smoothed["passes_smooth_min_n"] & (smoothed["group"] == "pooled_controls")].sort_values("load_floor")
    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=260)
    ax.scatter(raw["load_floor"], raw["replication_probability"], s=18, color="#111827", alpha=0.60, edgecolor="white", linewidth=0.25, label="binned observations", zorder=50, clip_on=False)
    x = sub["load_floor"].to_numpy(dtype=float)
    y = sub["smoothed_replication_probability"].to_numpy(dtype=float)
    lo = sub["smoothed_wilson95_low"].to_numpy(dtype=float)
    hi = sub["smoothed_wilson95_high"].to_numpy(dtype=float)
    ax.fill_between(x, lo, hi, color="#111827", alpha=0.13, linewidth=0, label="95% Wilson CI", zorder=2)
    ax.plot(x, y, color="#111827", lw=2.8, label="smoothed pooled controls", zorder=3)
    ax.set_xlabel("Pre-replication-safe infection load")
    ax.set_ylabel("Replication probability")
    ax.set_title("Pooled control load-replication curve")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, 43.5)
    ax.grid(alpha=0.18)
    ax.legend(loc="lower right", frameon=False)
    fig.text(0.03, 0.02, "Pooled NT/WT/3xWT controls; updated annotations only; no false-negative correction.", fontsize=8.0, color="#6b7280")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUT_FIG / "Figure3_replication_probability_load_curve_controls_pooled.png", dpi=320, bbox_inches="tight")
    fig.savefig(OUT_FIG / "Figure3_replication_probability_load_curve_controls_pooled.svg", bbox_inches="tight")
    plt.close(fig)
def plot_pooled_nt_wt(curves: pd.DataFrame, smoothed: pd.DataFrame) -> None:
    raw = curves.loc[curves["passes_min_cells"] & (curves["group"] == "pooled_nt_wt")].sort_values("load_floor")
    sub = smoothed.loc[smoothed["passes_smooth_min_n"] & (smoothed["group"] == "pooled_nt_wt")].sort_values("load_floor")
    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=260)
    ax.scatter(raw["load_floor"], raw["replication_probability"], s=18, color="#111827", alpha=0.60, edgecolor="white", linewidth=0.25, label="binned observations", zorder=50, clip_on=False)
    x = sub["load_floor"].to_numpy(dtype=float)
    y = sub["smoothed_replication_probability"].to_numpy(dtype=float)
    lo = sub["smoothed_wilson95_low"].to_numpy(dtype=float)
    hi = sub["smoothed_wilson95_high"].to_numpy(dtype=float)
    ax.fill_between(x, lo, hi, color="#111827", alpha=0.13, linewidth=0, label="95% Wilson CI", zorder=2)
    ax.plot(x, y, color="#111827", lw=2.8, label="smoothed NT+WT", zorder=3)
    ax.set_xlabel("Pre-replication-safe infection load")
    ax.set_ylabel("Replication probability")
    ax.set_title("NT+WT load-replication curve")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, 43.5)
    ax.grid(alpha=0.18)
    ax.legend(loc="lower right", frameon=False)
    fig.text(0.03, 0.02, "Pooled NT+WT controls only; 3xWT excluded; updated annotations only; no false-negative correction.", fontsize=8.0, color="#6b7280")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUT_FIG / "Figure3_replication_probability_load_curve_controls_pooled_nt_wt.png", dpi=320, bbox_inches="tight")
    fig.savefig(OUT_FIG / "Figure3_replication_probability_load_curve_controls_pooled_nt_wt.svg", bbox_inches="tight")
    plt.close(fig)


def write_tables(cells: pd.DataFrame, curves: pd.DataFrame, smoothed: pd.DataFrame) -> None:
    cells.to_csv(OUT_METHOD / "Figure3_replication_probability_load_curve_selected_control_cells_updated.csv", index=False)
    curves.to_csv(OUT_METHOD / "Figure3_replication_probability_load_curve_bins_updated.csv", index=False)
    smoothed.to_csv(OUT_METHOD / "Figure3_replication_probability_load_curve_smoothed_updated.csv", index=False)
    figure3f_groups = ["nt", "wt"]
    curves.loc[curves["group"].isin(figure3f_groups)].to_csv(
        OUT_METHOD / "Figure3F_replication_probability_load_curve_nt_wt_bins.csv", index=False
    )
    smoothed.loc[smoothed["group"].isin(figure3f_groups)].to_csv(
        OUT_METHOD / "Figure3F_replication_probability_load_curve_nt_wt_smoothed.csv", index=False
    )
    summary = cells.groupby("condition_label_lower", as_index=False).agg(
        n_infected=("replicating_ever", "size"),
        n_replicating=("replicating_ever", "sum"),
        mean_load=("load_pre9_repminus2", "mean"),
        median_load=("load_pre9_repminus2", "median"),
    )
    summary["replication_probability"] = summary["n_replicating"] / summary["n_infected"]
    pooled_nt_wt_cells = cells.loc[cells["condition_label_lower"].isin(["nt", "wt"])].copy()
    pooled = pd.DataFrame([{
        "condition_label_lower": "pooled_controls",
        "n_infected": int(cells.shape[0]),
        "n_replicating": int(cells["replicating_ever"].sum()),
        "mean_load": float(cells["load_pre9_repminus2"].mean()),
        "median_load": float(cells["load_pre9_repminus2"].median()),
        "replication_probability": float(cells["replicating_ever"].mean()),
    }, {
        "condition_label_lower": "pooled_nt_wt",
        "n_infected": int(pooled_nt_wt_cells.shape[0]),
        "n_replicating": int(pooled_nt_wt_cells["replicating_ever"].sum()),
        "mean_load": float(pooled_nt_wt_cells["load_pre9_repminus2"].mean()),
        "median_load": float(pooled_nt_wt_cells["load_pre9_repminus2"].median()),
        "replication_probability": float(pooled_nt_wt_cells["replicating_ever"].mean()),
    }])
    pd.concat([summary, pooled], ignore_index=True).to_csv(OUT_METHOD / "Figure3_replication_probability_load_curve_control_summary_updated.csv", index=False)


def main() -> None:
    df = prepare_summary()
    cells = selected_cells(df)
    curves = summarize_curves(cells)
    smoothed = smooth_curves(curves)
    write_tables(cells, curves, smoothed)
    plot_separate(curves, smoothed)
    plot_figure3f_nt_wt(curves, smoothed)
    plot_pooled(curves, smoothed)
    plot_pooled_nt_wt(curves, smoothed)
    print(f"Selected control infected cells: {len(cells)}")
    print(cells.groupby('condition_label_lower')['replicating_ever'].agg(['size', 'sum', 'mean']).to_string())
    print(f"Wrote plots to {OUT_FIG}")


if __name__ == "__main__":
    main()




