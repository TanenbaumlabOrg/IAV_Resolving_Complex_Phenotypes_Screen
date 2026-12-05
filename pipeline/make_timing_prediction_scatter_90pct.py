from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
DATA_PATH = OUT_DIR / "timing_prediction_scatter_data.csv"
COVERAGE_TARGET = 0.90
SUFFIX = "90pct"
MINUTES_PER_TP = 15
# Mean absolute differences in event-time annotation between two independent
# expert annotators. These empirical tolerances define the timing uncertainty
# removed from each residual before calculating uncertainty-adjusted R-squared.
ANNOTATION_UNCERTAINTY_TP = {
    "Infection": 0.25,
    "Replication": 2.0,
    "Export": 1.5,
}
# Scatter sizes are areas: a 2.5-fold diameter increase requires 6.25-fold area.
# Calibrate to the 91-cell infection bubble, preserving the single-cell size.
BUBBLE_AREA_EXPONENT = 0.65 + 2 * np.log(2.5) / np.log(91.0)


def clean_svg_for_illustrator(raw_svg: Path, clean_svg: Path, ai_path: Path) -> None:
    text = raw_svg.read_text(encoding="utf-8")
    text = re.sub(r'\sclip-path="url\(#.*?\)"', "", text)
    text = re.sub(r"<clipPath\b[^>]*>.*?</clipPath>", "", text, flags=re.DOTALL)
    text = re.sub(r"<g\b[^>]*>", "", text)
    text = text.replace("</g>", "")
    text = re.sub(r"<defs>\s*</defs>", "", text, flags=re.DOTALL)
    clean_svg.write_text(text, encoding="utf-8")
    ai_path.write_text(text, encoding="utf-8")


def save_figure_set(fig: plt.Figure, stem: str) -> None:
    raw_svg = OUT_DIR / f"{stem}_raw.svg"
    clean_svg = OUT_DIR / f"{stem}.svg"
    ai_path = OUT_DIR / f"{stem}.ai"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(raw_svg, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    clean_svg_for_illustrator(raw_svg, clean_svg, ai_path)


def empirical_band_tp(frame: pd.DataFrame, target: float = COVERAGE_TARGET) -> tuple[int, float]:
    abs_err = np.abs(frame["error_tp_final"].to_numpy(dtype=float))
    max_err = int(np.nanmax(abs_err)) if abs_err.size else 0
    for width in range(max_err + 1):
        coverage = float(np.mean(abs_err <= width))
        if coverage >= target:
            return width, coverage
    return max_err, float(np.mean(abs_err <= max_err)) if abs_err.size else np.nan


def bubble_sizes(counts: pd.Series | np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    return 5.0 * np.power(counts, BUBBLE_AREA_EXPONENT)


def timing_fit_metrics(
    frame: pd.DataFrame, classifier: str | None = None
) -> dict[str, float]:
    """Calculate conventional and annotation-uncertainty-adjusted fit metrics.

    The adjusted statistic does not treat differences within the annotation
    uncertainty as model error. Each absolute prediction residual is reduced by
    the phenotype-specific mean inter-annotator difference, with a floor at
    zero, before calculating R-squared against the annotated event times.
    """
    if classifier is None:
        classifier = str(frame["classifier"].iloc[0])
    tolerance_tp = ANNOTATION_UNCERTAINTY_TP[classifier]
    annotated = frame["annotated_tp_final"].to_numpy(dtype=float)
    predicted = frame["predicted_tp_final"].to_numpy(dtype=float)
    residual = predicted - annotated
    adjusted_residual = np.sign(residual) * np.maximum(
        np.abs(residual) - tolerance_tp, 0.0
    )
    total_sum_squares = float(np.sum((annotated - np.mean(annotated)) ** 2))
    if total_sum_squares == 0:
        standard_r2 = np.nan
        adjusted_r2 = np.nan
    else:
        standard_r2 = 1.0 - float(np.sum(residual ** 2)) / total_sum_squares
        adjusted_r2 = (
            1.0
            - float(np.sum(adjusted_residual ** 2)) / total_sum_squares
        )
    pearson_r = float(np.corrcoef(annotated, predicted)[0, 1])
    return {
        "pearson_r": pearson_r,
        "r2": standard_r2,
        "annotation_uncertainty_tp": tolerance_tp,
        "annotation_uncertainty_min": tolerance_tp * MINUTES_PER_TP,
        "uncertainty_adjusted_r2": adjusted_r2,
    }


def add_bubble_legend(ax) -> None:
    ax.set_axis_off()
    counts = [1, 5, 25, 100]
    handles = [
        ax.scatter([], [], s=bubble_sizes([count])[0], c="black", edgecolors="none")
        for count in counts
    ]
    ax.legend(
        handles, [str(count) for count in counts], title="Cells per bubble",
        loc="center", ncol=4, frameon=False, fontsize=8, title_fontsize=9,
        scatterpoints=1, markerscale=1, handlelength=3.2, handleheight=3.2,
        handletextpad=0.7, columnspacing=1.2, borderpad=0.4,
    )


def metric_text(frame: pd.DataFrame) -> str:
    err = frame["error_tp_final"].to_numpy(dtype=float)
    band_width, band_coverage = empirical_band_tp(frame)
    fit = timing_fit_metrics(frame)
    return "\n".join(
        [
            f"n = {len(frame)}",
            f"Pearson r = {fit['pearson_r']:.3f}",
            f"Uncertainty-adjusted R$^2$ = {fit['uncertainty_adjusted_r2']:.3f}",
            f"MAE = {np.mean(np.abs(err)) * MINUTES_PER_TP:.2f} min",
            f"90% band: +/-{band_width * MINUTES_PER_TP} min",
            f"coverage = {band_coverage * 100:.1f}%",
        ]
    )


def configure_timing_axis(ax, frame: pd.DataFrame, title: str) -> None:
    x = (frame["annotated_tp_final"].to_numpy(dtype=float) - 1) * MINUTES_PER_TP
    y = (frame["predicted_tp_final"].to_numpy(dtype=float) - 1) * MINUTES_PER_TP
    band_width, _ = empirical_band_tp(frame)
    band_width *= MINUTES_PER_TP
    lo = 0.0
    hi = float(max(np.nanmax(x), np.nanmax(y)) + 2 * MINUTES_PER_TP)
    if title == "Infection":
        hi = 120.0
    if min(np.nanmin(x), np.nanmin(y)) < 0:
        raise ValueError("Expected one-based time points: TP1 must map to zero minutes.")
    # Clip geometry explicitly: Illustrator exports intentionally remove clip paths.
    grid = np.unique(np.clip([lo, band_width, hi - band_width, hi], lo, hi))

    ax.set_axisbelow(True)
    ax.fill_between(grid, np.maximum(lo, grid - band_width), np.minimum(hi, grid + band_width), color="0.92", linewidth=0, zorder=0)
    ax.plot(grid, grid, color="0.10", linewidth=1.1, zorder=1)
    if band_width <= hi:
        ax.plot([lo, hi - band_width], [band_width, hi], color="0.55", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.plot([band_width, hi], [lo, hi - band_width], color="0.55", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)

    counts = (
        frame.groupby(["annotated_tp_final", "predicted_tp_final"], sort=True)
        .size()
        .reset_index(name="count")
    )
    ax.scatter(
        (counts["annotated_tp_final"] - 1) * MINUTES_PER_TP,
        (counts["predicted_tp_final"] - 1) * MINUTES_PER_TP,
        s=bubble_sizes(counts["count"]),
        c="black",
        alpha=1.0,
        edgecolors="none",
        rasterized=False,
        zorder=5,
        clip_on=False,
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Annotated time (min)")
    ax.set_ylabel("Predicted time (min)")
    ax.set_title(title)
    tick_step = {"Infection": 15, "Replication": 150, "Export": 240}[title]
    ticks = np.arange(0, hi + 1, tick_step)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    if title == "Infection":
        ax.tick_params(axis="both", labelsize=8)
    ax.grid(color="0.88", linewidth=0.6, zorder=0.2)
    ax.text(
        0.04,
        0.96,
        metric_text(frame),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        color="0.15",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_timing = pd.read_csv(DATA_PATH)
    all_timing["annotated_time_min"] = (all_timing["annotated_tp_final"] - 1) * MINUTES_PER_TP
    all_timing["predicted_time_min"] = (all_timing["predicted_tp_final"] - 1) * MINUTES_PER_TP
    all_timing["error_min"] = all_timing["error_tp_final"] * MINUTES_PER_TP
    all_timing.to_csv(OUT_DIR / "timing_prediction_scatter_data_minutes.csv", index=False)
    frames = [
        all_timing[all_timing["classifier"] == classifier].copy()
        for classifier in ["Infection", "Replication", "Export"]
    ]

    summary = (
        all_timing.groupby("classifier", sort=False)
        .apply(
            lambda group: pd.Series(
                {
                    "n": int(len(group)),
                    "mean_abs_error_tp": float(np.mean(np.abs(group["error_tp_final"]))),
                    "median_abs_error_tp": float(np.median(np.abs(group["error_tp_final"]))),
                    "bias_mean_pred_minus_annotated_tp": float(np.mean(group["error_tp_final"])),
                    "within_1_tp": float(np.mean(np.abs(group["error_tp_final"]) <= 1)),
                    "within_2_tp": float(np.mean(np.abs(group["error_tp_final"]) <= 2)),
                    "within_3_tp": float(np.mean(np.abs(group["error_tp_final"]) <= 3)),
                    "empirical_90_band_tp": empirical_band_tp(group)[0],
                    "empirical_90_band_coverage": empirical_band_tp(group)[1],
                    **timing_fit_metrics(group, classifier=str(group.name)),
                    "max_bubble_count": int(
                        group.groupby(["annotated_tp_final", "predicted_tp_final"]).size().max()
                    ),
                }
            )
        )
        .reset_index()
    )
    for name in ["mean_abs_error", "median_abs_error", "bias_mean_pred_minus_annotated", "empirical_90_band"]:
        summary[f"{name}_min"] = summary[f"{name}_tp"] * MINUTES_PER_TP
    summary.to_csv(OUT_DIR / f"timing_prediction_scatter_summary_{SUFFIX}.csv", index=False)

    fig = plt.figure(figsize=(10.2, 4.4), constrained_layout=True)
    layout = fig.add_gridspec(2, 3, height_ratios=[3.55, 0.65])
    axes = [fig.add_subplot(layout[0, i]) for i in range(3)]
    for ax, frame in zip(axes, frames):
        configure_timing_axis(ax, frame, frame["classifier"].iloc[0])
    add_bubble_legend(fig.add_subplot(layout[1, :]))
    save_figure_set(fig, f"timing_prediction_scatter_all_{SUFFIX}")
    plt.close(fig)

    for frame in frames:
        classifier = frame["classifier"].iloc[0].lower()
        fig = plt.figure(figsize=(3.65, 4.5), constrained_layout=True)
        layout = fig.add_gridspec(2, 1, height_ratios=[3.65, 0.65])
        ax = fig.add_subplot(layout[0])
        configure_timing_axis(ax, frame, frame["classifier"].iloc[0])
        add_bubble_legend(fig.add_subplot(layout[1]))
        save_figure_set(fig, f"timing_prediction_scatter_{classifier}_{SUFFIX}")
        plt.close(fig)

    print(summary.to_string(index=False))
    print(f"Saved 90% timing scatter figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
