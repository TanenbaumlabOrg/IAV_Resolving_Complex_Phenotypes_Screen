from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42})
import matplotlib as mpl
import numpy as np
import pandas as pd

ROOT = Path(r".")
DISC = ROOT / "artifacts" / "figure_1"
OUT_FIG = DISC / "figures" / "supplementary"
OUT_METHOD = DISC / "tables" / "supplementary"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_METHOD.mkdir(parents=True, exist_ok=True)

SUMMARY_TABLES = {
    "infection": ROOT / "artifacts" / "figure_2" / "tables" / "Figure2_infection_probability_ebayes_volcano_table.csv",
    "replication": ROOT / "artifacts" / "figure_4" / "tables" / "Figure4_replication_probability_ebayes_volcano_table.csv",
    "export": ROOT / "artifacts" / "figure_4" / "tables" / "Figure4_export_probability_ebayes_volcano_table.csv",
}

REFERENCE_FRACTIONS = [0.10, 0.25, 0.40, 0.65]
LINE_COLORS = {
    0.10: "#6b7280",
    0.25: "#5aa6b8",
    0.40: "#dc9b2a",
    0.65: "#b85f72",
}
PHENO_COLORS = {
    "infection": "#3f6f9e",
    "replication": "#dc9b2a",
    "export": "#55a868",
}
Z = 1.959963984540054


def wilson_half_width(p: float, n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    denom = 1.0 + Z**2 / n
    return Z * np.sqrt((p * (1.0 - p) + Z**2 / (4.0 * n)) / n) / denom


def load_nt_reference() -> pd.DataFrame:
    rows = []
    for phenotype, path in SUMMARY_TABLES.items():
        table = pd.read_csv(path)
        nt = table.loc[table["condition_label"].str.lower().eq("nt")].iloc[0]
        total_cells = int(nt["total_cells"])
        total_success = int(nt["total_success"])
        n_wells = int(nt["n_wells"])
        rows.append(
            {
                "phenotype": phenotype,
                "nt_total_eligible_cells": total_cells,
                "nt_total_success": total_success,
                "nt_fraction": total_success / total_cells,
                "nt_percent": 100.0 * total_success / total_cells,
                "nt_wells": n_wells,
                "mean_eligible_cells_per_nt_well": total_cells / n_wells,
                "mean_eligible_cells_per_two_nt_wells": 2.0 * total_cells / n_wells,
            }
        )
    return pd.DataFrame(rows)


def plot(ref: pd.DataFrame) -> None:
    n = np.arange(1, 2001)
    fig, ax = plt.subplots(figsize=(5.85, 5.85), dpi=240)
    ax.set_box_aspect(1)

    fraction_handles = []
    for p in REFERENCE_FRACTIONS:
        half = 100.0 * wilson_half_width(p, n)
        (line,) = ax.plot(n, half, lw=2.2, color=LINE_COLORS[p], label=f"{int(round(p * 100))}%")
        fraction_handles.append(line)

    nt_handles = []
    for _, row in ref.sort_values("mean_eligible_cells_per_two_nt_wells").iterrows():
        x = float(row["mean_eligible_cells_per_two_nt_wells"])
        phenotype = row["phenotype"]
        color = PHENO_COLORS[phenotype]
        ax.axvline(x, color=color, lw=1.25, ls=(0, (4, 3)), alpha=0.92)
        nt_handles.append(
            mpl.lines.Line2D(
                [0], [0],
                color=color,
                lw=1.25,
                ls=(0, (4, 3)),
                label=f"NT {phenotype}: ~{x:.0f} cells / 2 wells",
            )
        )

    ymax = 86.0
    ax.set_xscale("log")
    ax.set_xlim(1, 2000)
    ax.set_ylim(0, ymax)
    ax.set_xticks([1, 2, 5, 10, 20, 30, 50, 100, 200, 500, 1000, 2000])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.tick_params(axis="x", labelsize=8)
    ax.set_yticks(np.arange(0, 91, 10))
    ax.set_xlabel("Sampled cells (n)")
    ax.set_ylabel("95% Wilson interval half-width\n(percentage points)")
    ax.set_title("Sampling uncertainty for phenotype percentages", loc="left", fontsize=11.5, pad=9)
    ax.grid(True, which="major", color="#e5e7eb", lw=0.75, alpha=0.8)
    ax.grid(True, which="minor", axis="x", color="#eef2f7", lw=0.5, alpha=0.55)
    ax.spines[["top", "right"]].set_visible(False)

    leg1 = ax.legend(
        handles=fraction_handles,
        frameon=False,
        fontsize=8.0,
        loc="upper right",
        title="Phenotype fraction",
        title_fontsize=8.2,
        borderaxespad=0.65,
        handlelength=2.0,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=nt_handles,
        frameon=False,
        fontsize=7.1,
        loc="lower left",
        title="NT scale markers",
        title_fontsize=7.4,
        borderaxespad=0.7,
        handlelength=2.2,
    )
    fig.tight_layout(pad=1.0)

    fig.savefig(OUT_FIG / "Figure1S_wilson_uncertainty_reference.png", dpi=350, facecolor="white")
    fig.savefig(OUT_FIG / "Figure1S_wilson_uncertainty_reference.svg", facecolor="white")
    plt.close(fig)


def main() -> None:
    ref = load_nt_reference()
    ref.to_csv(OUT_METHOD / "Figure1S_wilson_uncertainty_nt_reference_counts.csv", index=False)
    rows = []
    for p in REFERENCE_FRACTIONS:
        for n in [1, 2, 5, 10, 20, 30, 50, 100, 200, 500, 1000, 2000]:
            rows.append({"reference_fraction": p, "n": n, "wilson_half_width_percentage_points": 100.0 * wilson_half_width(p, np.array([n]))[0]})
    pd.DataFrame(rows).to_csv(OUT_METHOD / "Figure1S_wilson_uncertainty_reference_values.csv", index=False)
    plot(ref)
    print(ref.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
