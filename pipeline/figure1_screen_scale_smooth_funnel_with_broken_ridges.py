from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42})

ROOT = Path(r".")
FIG_DIR = ROOT / "artifacts" / "figure_1" / "figures"
METHOD_DIR = ROOT / "artifacts" / "figure_1" / "tables"
COUNTS_PATH = METHOD_DIR / "Figure1_screen_scale_smooth_funnel_counts.csv"
PER_GENE_PATH = METHOD_DIR / "Figure1_screen_scale_smooth_funnel_per_gene_counts.csv"

STAGES = [
    ("Segmented\nnuclei", "segmented_nuclei", "#233a5c"),
    ("Tracked cells\n>5 TP", "tracked_gt5", "#2f7778"),
    ("Classified cells\n>40 TP", "classified_gt40", "#dda12e"),
]


def fmt_count(n: float) -> str:
    n = int(round(float(n)))
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.0f}k"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def fmt_tick(n: float) -> str:
    if n == 0:
        return "0"
    if n >= 1000:
        return f"{int(round(n / 1000))}k"
    return str(int(round(n)))


def smooth_width(y: np.ndarray, y_refs: np.ndarray, width_refs: np.ndarray) -> np.ndarray:
    """Monotone smooth width profile with no local re-widening."""
    order = np.argsort(y_refs)
    yr = y_refs[order]
    wr = width_refs[order]
    try:
        from scipy.interpolate import PchipInterpolator

        out = PchipInterpolator(yr, wr, extrapolate=True)(y)
    except Exception:
        out = np.interp(y, yr, wr)
    y_order = np.argsort(y)
    out_sorted = np.maximum.accumulate(out[y_order])
    guarded = np.empty_like(out)
    guarded[y_order] = out_sorted
    return guarded


def kde_1d(vals: np.ndarray, grid: np.ndarray, min_bw: float) -> np.ndarray:
    vals = vals[np.isfinite(vals)]
    vals = vals[vals >= 0]
    if vals.size == 0:
        return np.zeros_like(grid)
    bw = 1.06 * np.std(vals) * (vals.size ** (-1 / 5))
    bw = max(float(bw), min_bw)
    dens = np.exp(-0.5 * ((grid[:, None] - vals[None, :]) / bw) ** 2).sum(axis=1)
    dens /= max(dens.max(), 1e-12)
    return dens


def map_piecewise(values: np.ndarray, low_max: float, high_lo: float, high_hi: float) -> np.ndarray:
    """Map raw counts to a visual broken x-axis coordinate in [0, 1]."""
    values = np.asarray(values, dtype=float)
    x0, x1 = 0.05, 0.49
    x2, x3 = 0.60, 0.98
    out = np.empty_like(values, dtype=float)
    low = values <= low_max
    out[low] = x0 + np.clip(values[low], 0, low_max) / low_max * (x1 - x0)
    out[~low] = x2 + np.clip(values[~low], high_lo, high_hi)
    out[~low] = x2 + (np.clip(values[~low], high_lo, high_hi) - high_lo) / (high_hi - high_lo) * (x3 - x2)
    return out


def draw_broken_axis(ax, low_max: float, high_lo: float, high_hi: float, y_axis: float = 0.075) -> None:
    x0, x1 = 0.05, 0.49
    x2, x3 = 0.60, 0.98
    axis_color = "#8a94a3"
    ax.plot([x0, x1], [y_axis, y_axis], color=axis_color, lw=0.7)
    ax.plot([x2, x3], [y_axis, y_axis], color=axis_color, lw=0.7)

    for tick in [0, 1000, 2000, 3000, 4000]:
        x = map_piecewise(np.array([tick]), low_max, high_lo, high_hi)[0]
        ax.plot([x, x], [y_axis - 0.010, y_axis + 0.010], color=axis_color, lw=0.55)
        ax.text(x, y_axis - 0.027, fmt_tick(tick), ha="center", va="top", fontsize=4.0, color="#667085")
    high_ticks = np.linspace(high_lo, high_hi, 3)
    for tick in high_ticks:
        x = map_piecewise(np.array([tick]), low_max, high_lo, high_hi)[0]
        ax.plot([x, x], [y_axis - 0.010, y_axis + 0.010], color=axis_color, lw=0.55)
        ax.text(x, y_axis - 0.027, fmt_tick(tick), ha="center", va="top", fontsize=4.0, color="#667085")
    ax.text(0.515, y_axis - 0.056, "count per gene", ha="center", va="top", fontsize=4.6, color="#667085")


def draw_smooth_funnel(ax, totals: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    values = totals["total"].to_numpy(dtype=float)
    logs = np.log10(values)
    stage_widths = 0.42 + 0.48 * (logs - logs.min()) / (logs.max() - logs.min())

    y_top, section_h = 0.805, 0.205
    y_edges = y_top - np.arange(4) * section_h
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    y_all = np.linspace(y_edges[-1], y_edges[0], 600)
    top_width = min(0.93, stage_widths[0] + 0.06)
    bottom_width = max(0.36, stage_widths[-1] - 0.035)
    y_refs = np.array([y_edges[-1], y_centers[-1], y_centers[1], y_centers[0], y_edges[0]])
    width_refs = np.array([bottom_width, stage_widths[-1], stage_widths[1], stage_widths[0], top_width])
    widths_all = smooth_width(y_all, y_refs, width_refs)
    left_all = 0.5 - widths_all / 2
    right_all = 0.5 + widths_all / 2

    ax.fill_betweenx(y_all, left_all - 0.024, right_all + 0.024, color="#e9dfd1", linewidth=0, zorder=0)
    for i, (_, _, color) in enumerate(STAGES):
        y_hi, y_lo = y_edges[i], y_edges[i + 1]
        mask = (y_all >= y_lo) & (y_all <= y_hi)
        ax.fill_betweenx(y_all[mask], left_all[mask], right_all[mask], color=color, linewidth=0, zorder=2)

    ax.plot(left_all, y_all, color="#172033", lw=0.85, zorder=4)
    ax.plot(right_all, y_all, color="#172033", lw=0.85, zorder=4)
    for y_sep in y_edges[1:-1]:
        sep_w = float(smooth_width(np.array([y_sep]), y_refs, width_refs)[0])
        ax.plot([0.5 - sep_w / 2, 0.5 + sep_w / 2], [y_sep, y_sep], color="#172033", lw=0.75, alpha=0.9, zorder=5)

    for i, row in totals.iterrows():
        yc = y_centers[i]
        ax.text(0.5, yc + 0.052, fmt_count(int(row["total"])), ha="center", va="center", fontsize=13.7, fontweight="bold", color="white", zorder=6)
        ax.text(
            0.5,
            yc - 0.018,
            str(row["stage"]).replace("\\n", "\n"),
            ha="center",
            va="center",
            fontsize=5.0,
            color="white",
            linespacing=0.86,
            zorder=6,
        )
    return y_edges, y_centers


def plot() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    totals = pd.read_csv(COUNTS_PATH)
    per_gene = pd.read_csv(PER_GENE_PATH)

    # Deliberately asymmetric broken axis: most space for cell counts, compressed high range for segmented nuclei.
    high_lo = 20_000.0
    high_hi = 150_000.0
    low_max = 4000.0

    fig, ax = plt.subplots(figsize=(3.25, 3.65), dpi=420)
    fig.patch.set_facecolor("#fffaf0")
    ax.set_facecolor("#fffaf0")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.375, 0.972, "Screen scale", ha="center", va="top", fontsize=9.0, fontweight="bold", color="#172033")
    ax.text(0.375, 0.925, "8-plate live-cell screen", ha="center", va="top", fontsize=5.8, color="#536171")

    funnel_ax = ax.inset_axes([0.035, 0.03, 0.53, 0.91])
    funnel_ax.set_xlim(0, 1)
    funnel_ax.set_ylim(0, 1)
    funnel_ax.axis("off")
    _, y_centers = draw_smooth_funnel(funnel_ax, totals)
    funnel_ax.text(0.5, 0.070, "center widths = log10(total)", ha="center", va="bottom", fontsize=3.8, color="#667085")

    ridge_ax = ax.inset_axes([0.585, 0.03, 0.39, 0.91])
    ridge_ax.set_xlim(0, 1)
    ridge_ax.set_ylim(0, 1)
    ridge_ax.axis("off")
    ridge_ax.set_facecolor("#fffaf0")
    ridge_ax.text(0.515, 0.825, "per-gene scale", ha="center", va="center", fontsize=5.0, color="#172033", fontweight="bold")

    # Top segmented-nucleus ridge uses the high-count segment after the break.
    for idx, (_, col, color) in enumerate(STAGES):
        y = y_centers[idx]
        vals = per_gene[col].dropna().to_numpy(dtype=float)
        if col == "segmented_nuclei":
            grid = np.linspace(high_lo, high_hi, 500)
            dens = kde_1d(vals, grid, min_bw=1500.0)
        else:
            grid = np.linspace(0, low_max, 500)
            dens = kde_1d(vals, grid, min_bw=80.0)
        xs = map_piecewise(grid, low_max, high_lo, high_hi)
        amp = 0.039
        ridge_ax.fill_between(xs, y - dens * amp, y + dens * amp, color=color, alpha=0.78, linewidth=0)
        ridge_ax.plot(xs, y + dens * amp, color="#172033", lw=0.38, alpha=0.65)
        ridge_ax.plot(xs, y - dens * amp, color="#172033", lw=0.38, alpha=0.65)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        xq1, xmed, xq3 = map_piecewise(np.array([q1, med, q3]), low_max, high_lo, high_hi)
        ridge_ax.plot([xq1, xq3], [y, y], color="#172033", lw=0.75, alpha=0.75, solid_capstyle="round")
        ridge_ax.scatter([xmed], [y], s=11, color=color, edgecolor="#172033", linewidth=0.35, zorder=6)

    draw_broken_axis(ridge_ax, low_max, high_lo, high_hi)

    out_png = FIG_DIR / "Figure1_screen_scale_smooth_funnel_with_broken_per_gene_ridges.png"
    out_svg = FIG_DIR / "Figure1_screen_scale_smooth_funnel_with_broken_per_gene_ridges.svg"
    fig.savefig(out_png, dpi=420, bbox_inches="tight", pad_inches=0.015)
    fig.savefig(out_svg, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(out_png)
    print(out_svg)
    print(f"high segment: {high_lo:.0f}-{high_hi:.0f}")


if __name__ == "__main__":
    plot()




