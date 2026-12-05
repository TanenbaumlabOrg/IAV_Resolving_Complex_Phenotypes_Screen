from __future__ import annotations

import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42})

ROOT = Path(r".")
sys.path.insert(0, str(ROOT))

from screen_analysis_summary_loader import load_summary_df  # noqa: E402

H5_MAIN = ROOT / "data" / "screen_analysis_export_final.h5"
SUMMARY_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi"
FIG_DIR = ROOT / "artifacts" / "figure_1" / "figures"
METHOD_DIR = ROOT / "artifacts" / "figure_1" / "tables"

CONTROL_LABELS = {"nt", "np", "wt", "3xwt", "bafa"}


def fmt_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.0f}k"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def iqr_summary(values: pd.Series) -> tuple[int, int, int]:
    vals = values.dropna().to_numpy(dtype=float)
    if vals.size == 0:
        return 0, 0, 0
    return tuple(int(round(x)) for x in np.percentile(vals, [50, 25, 75]))


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def smooth_width(y: np.ndarray, y_centers: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Monotone width profile: smooth sides without local re-widening."""
    order = np.argsort(y_centers)
    yc = y_centers[order]
    wc = widths[order]
    try:
        from scipy.interpolate import PchipInterpolator

        out = PchipInterpolator(yc, wc, extrapolate=True)(y)
    except Exception:
        out = np.interp(y, yc, wc)

    # Numerical guard: the funnel must only widen as y increases upward.
    y_order = np.argsort(y)
    out_sorted = out[y_order]
    out_sorted = np.maximum.accumulate(out_sorted)
    guarded = np.empty_like(out_sorted)
    guarded[:] = out_sorted
    out[y_order] = guarded
    return out


def load_counts() -> pd.DataFrame:
    with h5py.File(H5_MAIN, "r") as h5:
        segmented_total = int(h5["feature_data"].shape[1])
        condition_index = np.ravel(h5["unique_condition_index"][()])
        unique_conditions, segmented_counts = np.unique(condition_index.astype(int), return_counts=True)
        segmented_by_condition = pd.DataFrame(
            {"unique_condition_index": unique_conditions, "segmented_nuclei": segmented_counts}
        )
        summary = load_summary_df(h5, SUMMARY_GROUP, include_ran=False)

    summary["n_observations"] = pd.to_numeric(summary["n_observations"], errors="coerce")
    summary["condition_label"] = summary["condition_label"].astype(str)
    summary["condition_label_lower"] = summary["condition_label"].str.lower()
    summary["tracked_gt5"] = summary["n_observations"] > 5
    summary["classified_gt40"] = summary["n_observations"] > 40

    index_to_gene = (
        summary[["unique_condition_index", "condition_label"]]
        .dropna()
        .drop_duplicates()
        .assign(unique_condition_index=lambda d: pd.to_numeric(d["unique_condition_index"], errors="coerce").astype(int))
    )
    segmented_by_condition = segmented_by_condition.merge(index_to_gene, on="unique_condition_index", how="left")
    segmented_by_gene = (
        segmented_by_condition.dropna(subset=["condition_label"])
        .groupby("condition_label", as_index=False)
        .agg(segmented_nuclei=("segmented_nuclei", "sum"))
    )
    track_by_gene = summary.groupby("condition_label", as_index=False).agg(
        tracked_gt5=("tracked_gt5", "sum"),
        classified_gt40=("classified_gt40", "sum"),
    )
    per_gene = segmented_by_gene.merge(track_by_gene, on="condition_label", how="outer").fillna(0)
    per_gene["condition_label_lower"] = per_gene["condition_label"].astype(str).str.lower()
    per_gene = per_gene.loc[~per_gene["condition_label_lower"].isin(CONTROL_LABELS)].copy()

    totals = pd.DataFrame(
        [
            {
                "stage": "Segmented\nnuclei",
                "definition": "single-frame nucleus detections",
                "total": segmented_total,
                "per_gene_column": "segmented_nuclei",
            },
            {
                "stage": "Tracked cells\n>5 TP",
                "definition": "tracked trajectories with >5 observed time points",
                "total": int(summary["tracked_gt5"].sum()),
                "per_gene_column": "tracked_gt5",
            },
            {
                "stage": "Classified cells\n>40 TP",
                "definition": "long tracked cells with >40 observed time points",
                "total": int(summary["classified_gt40"].sum()),
                "per_gene_column": "classified_gt40",
            },
        ]
    )
    stats = []
    for _, row in totals.iterrows():
        median, q1, q3 = iqr_summary(per_gene[row["per_gene_column"]])
        stats.append({"median_per_gene": median, "q1_per_gene": q1, "q3_per_gene": q3})
    totals = pd.concat([totals, pd.DataFrame(stats)], axis=1)
    METHOD_DIR.mkdir(parents=True, exist_ok=True)
    totals.to_csv(METHOD_DIR / "Figure1_screen_scale_smooth_funnel_counts.csv", index=False)
    per_gene.to_csv(METHOD_DIR / "Figure1_screen_scale_smooth_funnel_per_gene_counts.csv", index=False)
    return totals


def plot_smooth_funnel(totals: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    colors = ["#233a5c", "#2f7778", "#dda12e"]

    values = totals["total"].to_numpy(dtype=float)
    logs = np.log10(values)
    stage_widths = 0.42 + 0.48 * (logs - logs.min()) / (logs.max() - logs.min())

    # Equal-height category sections. Width is log10(total) at each section center.
    y_top, section_h = 0.805, 0.205
    y_edges = y_top - np.arange(4) * section_h
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    y_all = np.linspace(y_edges[-1], y_edges[0], 600)
    # Slightly extend beyond the center widths, but keep a strictly monotone profile.
    top_width = min(0.93, stage_widths[0] + 0.06)
    bottom_width = max(0.36, stage_widths[-1] - 0.035)
    y_refs = np.array([y_edges[-1], y_centers[-1], y_centers[1], y_centers[0], y_edges[0]])
    width_refs = np.array([bottom_width, stage_widths[-1], stage_widths[1], stage_widths[0], top_width])
    widths_all = smooth_width(y_all, y_refs, width_refs)
    left_all = 0.5 - widths_all / 2
    right_all = 0.5 + widths_all / 2

    fig, ax = plt.subplots(figsize=(1.90, 3.65), dpi=420)
    fig.patch.set_facecolor("#fffaf0")
    ax.set_facecolor("#fffaf0")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.972, "Screen scale", ha="center", va="top", fontsize=9.0, fontweight="bold", color="#172033")
    ax.text(0.5, 0.925, "8-plate live-cell screen", ha="center", va="top", fontsize=5.8, color="#536171")

    # Soft full-funnel shadow to make the object read as continuous rather than boxes.
    shadow = 0.026
    ax.fill_betweenx(y_all, left_all - shadow, right_all + shadow, color="#e9dfd1", linewidth=0, zorder=0)

    for i, row in totals.iterrows():
        y_hi, y_lo = y_edges[i], y_edges[i + 1]
        mask = (y_all >= y_lo) & (y_all <= y_hi)
        ax.fill_betweenx(y_all[mask], left_all[mask], right_all[mask], color=colors[i], linewidth=0, zorder=2)

    # Continuous outline and subtle section boundaries.
    ax.plot(left_all, y_all, color="#172033", lw=0.85, zorder=4)
    ax.plot(right_all, y_all, color="#172033", lw=0.85, zorder=4)
    for y_sep in y_edges[1:-1]:
        sep_w = float(smooth_width(np.array([y_sep]), y_refs, width_refs)[0])
        ax.plot([0.5 - sep_w / 2, 0.5 + sep_w / 2], [y_sep, y_sep], color="#172033", lw=0.75, alpha=0.9, zorder=5)

    for i, row in totals.iterrows():
        yc = y_centers[i]
        ax.text(0.5, yc + 0.064, fmt_count(int(row["total"])), ha="center", va="center", fontsize=13.7, fontweight="bold", color="white", zorder=6)
        ax.text(
            0.5,
            yc + 0.000,
            str(row["stage"]).replace("\\n", "\n"),
            ha="center",
            va="center",
            fontsize=5.0,
            color="white",
            linespacing=0.86,
            zorder=6,
        )
        ax.text(
            0.5,
            yc - 0.064,
            f"median/gene {fmt_count(int(row['median_per_gene']))}",
            ha="center",
            va="center",
            fontsize=3.95,
            color="white",
            zorder=6,
        )
        ax.text(
            0.5,
            yc - 0.088,
            f"IQR {fmt_count(int(row['q1_per_gene']))}-{fmt_count(int(row['q3_per_gene']))}",
            ha="center",
            va="center",
            fontsize=3.55,
            color="#eef2f7",
            zorder=6,
        )

    ax.text(
        0.5,
        0.070,
        "center widths = log10(total)",
        ha="center",
        va="bottom",
        fontsize=3.8,
        color="#667085",
    )

    out_png = FIG_DIR / "Figure1_screen_scale_smooth_funnel_gt5_to_gt40.png"
    out_svg = FIG_DIR / "Figure1_screen_scale_smooth_funnel_gt5_to_gt40.svg"
    fig.savefig(out_png, dpi=420, bbox_inches="tight", pad_inches=0.015)
    fig.savefig(out_svg, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def main() -> None:
    totals = load_counts()
    plot_smooth_funnel(totals)
    print(totals.to_string(index=False))


if __name__ == "__main__":
    main()


