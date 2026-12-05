"""Plot two complementary diagnostics supporting the six-route resolution."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(r".")
FIGURE5 = ROOT / "artifacts/figure_5"
BALANCED = (
    FIGURE5
    / "tables/supplementary/Route_k6_support/well_balanced_resamples.csv"
)
RECONSTRUCTION = (
    FIGURE5
    / "tables/supplementary/Route_k6_support/route_reconstruction_k1_to_k10.csv"
)
OUT = FIGURE5 / "figures/supplementary/class_resolution_plot"

INK = "#1D2A3A"
MUTED = "#607286"
GRID = "#DCE3E9"
NEUTRAL = "#B9C4CE"
ACCENT = "#2F8F83"
WELL = "#3D73A8"
PLATE = "#C47A32"
KS = list(range(2, 11))
CANDIDATE_SHADE = "#E9E3D4"

mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.9)
    ax.tick_params(width=0.8, length=3.5)


def incremental_reductions(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scheme, label in (("half_wells", "Held-out wells"), ("leave_plate_out", "Held-out plates")):
        subset = data.loc[data.scheme.eq(scheme)].copy()
        index = ["rep", "direction"] if scheme == "half_wells" else ["rep"]
        wide = subset.pivot(index=index, columns="k", values="well_mse")
        for k in KS:
            reduction = 100 * (1 - wide[k] / wide[k - 1])
            for comparison, value in reduction.items():
                rows.append(
                    {
                        "scheme": scheme,
                        "label": label,
                        "k": k,
                        "comparison": str(comparison),
                        "reduction_pct": float(value),
                    }
                )
    return pd.DataFrame(rows)


def plot_balanced_silhouette(ax: plt.Axes, data: pd.DataFrame) -> None:
    rng = np.random.default_rng(20261103)
    values = [data.loc[data.k.eq(k), "silhouette"].to_numpy(float) for k in KS]
    ax.axvspan(3.5, 7.5, color=CANDIDATE_SHADE, alpha=0.55, linewidth=0, zorder=0)
    box = ax.boxplot(
        values,
        positions=KS,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 1.4},
        whiskerprops={"color": INK, "linewidth": 0.9},
        capprops={"color": INK, "linewidth": 0.9},
        boxprops={"edgecolor": INK, "linewidth": 0.9},
    )
    for k, patch in zip(KS, box["boxes"]):
        patch.set_facecolor(ACCENT if k == 6 else NEUTRAL)
        patch.set_alpha(0.62 if k == 6 else 0.45)

    for k, vals in zip(KS, values):
        jitter = rng.normal(0, 0.052, size=len(vals))
        ax.scatter(
            k + jitter,
            vals,
            s=11,
            facecolor=ACCENT if k == 6 else MUTED,
            edgecolor="white",
            linewidth=0.25,
            alpha=0.48,
            zorder=3,
        )

    means = data.groupby("k").silhouette.mean().reindex(KS)
    ax.plot(KS, means, color=MUTED, linewidth=1.0, marker="o", markersize=3.8, zorder=4)
    ax.scatter(6, means.loc[6], s=34, facecolor=ACCENT, edgecolor=INK, linewidth=0.6, zorder=5)

    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlabel("Number of archetypes (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_ylim(0.225, 0.305)
    ax.text(5.5, 0.302, "candidate range", ha="center", va="top", fontsize=8, color=MUTED)
    ax.set_title("A  Well-balanced compactness", loc="left", fontsize=11, fontweight="bold", pad=9)
    ax.text(
        0.02,
        0.02,
        "Five cells per well in each of 80 resamples",
        transform=ax.transAxes,
        fontsize=8,
        color=MUTED,
        va="bottom",
    )
    style_axis(ax)


def plot_incremental_gain(ax: plt.Axes, data: pd.DataFrame) -> None:
    rng = np.random.default_rng(20261104)
    offsets = {"half_wells": -0.12, "leave_plate_out": 0.12}
    colors = {"half_wells": WELL, "leave_plate_out": PLATE}
    markers = {"half_wells": "o", "leave_plate_out": "s"}

    for scheme, label in (("half_wells", "Held-out wells"), ("leave_plate_out", "Held-out plates")):
        summary_x = []
        summary_mean = []
        for k in KS:
            vals = data.loc[data.scheme.eq(scheme) & data.k.eq(k), "reduction_pct"].to_numpy(float)
            x = k + offsets[scheme]
            jitter = rng.normal(0, 0.025, size=len(vals))
            ax.scatter(
                x + jitter,
                vals,
                s=10 if scheme == "half_wells" else 20,
                marker=markers[scheme],
                facecolor=colors[scheme],
                edgecolor="white",
                linewidth=0.25,
                alpha=0.33 if scheme == "half_wells" else 0.62,
                zorder=2,
            )
            low, high = np.quantile(vals, [0.1, 0.9])
            mean = vals.mean()
            ax.vlines(x, low, high, color=colors[scheme], linewidth=2.0, zorder=4)
            ax.scatter(
                x,
                mean,
                s=40,
                marker=markers[scheme],
                facecolor=colors[scheme],
                edgecolor=INK,
                linewidth=0.65,
                zorder=5,
                label=label if k == KS[0] else None,
            )
            summary_x.append(x)
            summary_mean.append(mean)
        ax.plot(summary_x, summary_mean, color=colors[scheme], linewidth=1.0, alpha=0.75, zorder=3)

    ax.axvspan(3.5, 7.5, color=CANDIDATE_SHADE, alpha=0.55, linewidth=0, zorder=0)
    ax.text(
        6,
        13.5,
        "6th route\n+10.0% wells\n+8.7% plates",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=ACCENT,
        fontweight="bold",
    )
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlabel("Number of archetypes after adding one route (k)")
    ax.set_ylabel("Reduction in held-out reconstruction error\nrelative to k - 1 (%)")
    ax.set_ylim(0, 32)
    ax.set_title("B  Additional information in unseen data", loc="left", fontsize=11, fontweight="bold", pad=9)
    ax.legend(frameon=False, loc="upper right", fontsize=8.2, handletextpad=0.5)
    style_axis(ax)


def main() -> None:
    balanced = pd.read_csv(BALANCED)
    balanced = balanced.loc[balanced.k.isin(KS)].copy()
    reconstruction = incremental_reductions(pd.read_csv(RECONSTRUCTION))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.15), constrained_layout=True)
    plot_balanced_silhouette(axes[0], balanced)
    plot_incremental_gain(axes[1], reconstruction)
    fig.suptitle(
        "Six archetypes retain compactness and add reproducible timing information",
        fontsize=13.5,
        fontweight="bold",
        y=1.025,
    )
    fig.text(
        0.5,
        -0.025,
        "Shading marks the candidate range k = 4-7. Boxes summarize equal-well resamples; points in B are matched held-out comparisons and bars show 10th-90th percentiles.",
        ha="center",
        fontsize=8,
        color=MUTED,
    )
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUT.with_suffix(f".{extension}"), dpi=400 if extension == "png" else None, bbox_inches="tight")
    balanced.to_csv(OUT.with_name(OUT.name + "_balanced_silhouette.csv"), index=False)
    reconstruction.to_csv(OUT.with_name(OUT.name + "_incremental_reconstruction.csv"), index=False)
    plt.close(fig)
    print(OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
