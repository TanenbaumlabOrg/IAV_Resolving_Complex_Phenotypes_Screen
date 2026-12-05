
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42})
import numpy as np
import pandas as pd

ROOT = Path(r".")
FIG2_DISC = Path(__file__).resolve().parents[2]
OUT_FIG = FIG2_DISC / "figures" / "supplementary"
OUT_METHOD = FIG2_DISC / "tables" / "supplementary"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_METHOD.mkdir(parents=True, exist_ok=True)

FAIR_DIR_CANDIDATES = [
    ROOT / "artifacts" / "final" / "figure_2" / "tables" / "Fair_Control_Volcanoes",
    ROOT / "artifacts" / "figure_2" / "tables" / "Fair_Control_Volcanoes",
    ROOT / "artifacts" / "figure_2" / "tables" / "Fair_Control_Volcanoes",
    ROOT / "artifacts" / "figure_2" / "tables" / "Fair_Control_Volcanoes",
]
CONTROL_ORDER = ["nt", "NP", "wt", "3xwt"]
CONTROL_LABELS = {"nt": "siControl", "NP": "siNP", "wt": "untreated", "3xwt": "untreated, high MOI"}
CONTROL_COLORS = {"nt": "#2a9d8f", "NP": "#7b61a8", "wt": "#88a8bd", "3xwt": "#314d6f"}


def fair_dir() -> Path:
    for d in FAIR_DIR_CANDIDATES:
        if d.exists():
            return d
    raise FileNotFoundError("Could not locate Figure 2 fair-control volcano table directory")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = fair_dir()
    table = pd.read_csv(d / "Figure2_infection_probability_ebayes_volcano_fair_controls_table.csv")
    pseudo = pd.read_csv(d / "Figure2_infection_probability_fair_control_pseudotests.csv")
    controls = table.loc[table["condition_label"].isin(CONTROL_ORDER)].copy()
    controls["all_replicate_minus_log10_p"] = -np.log10(controls["moderated_p"].astype(float))
    rows = []
    for ctrl in CONTROL_ORDER:
        sub = pseudo.loc[pseudo["control_label"] == ctrl]
        row = controls.loc[controls["condition_label"] == ctrl].iloc[0].to_dict()
        rows.append({
            "control_label": ctrl,
            "display_label": CONTROL_LABELS[ctrl],
            "n_pseudotests": int(len(sub)),
            "fair_mean_minus_log10_p": float(sub["minus_log10_p"].mean()),
            "fair_median_minus_log10_p": float(sub["minus_log10_p"].median()),
            "fair_q25_minus_log10_p": float(sub["minus_log10_p"].quantile(0.25)),
            "fair_q75_minus_log10_p": float(sub["minus_log10_p"].quantile(0.75)),
            "fair_min_minus_log10_p": float(sub["minus_log10_p"].min()),
            "fair_max_minus_log10_p": float(sub["minus_log10_p"].max()),
            "all_replicate_minus_log10_p": float(row["all_replicate_minus_log10_p"]),
            "all_replicate_p": float(row["moderated_p"]),
            "fair_geomean_p": float(row["fair_control_geomean_p"]),
            "volcano_y_used": float(row["fair_control_mean_minus_log10_p"]),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_METHOD / "Figure2S_fair_control_pvalue_audit_summary.csv", index=False)
    pseudo.to_csv(OUT_METHOD / "Figure2S_fair_control_pvalue_audit_pseudotests.csv", index=False)
    return controls, pseudo, summary


def plot(pseudo: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=260)
    rng = np.random.default_rng(22)
    y_positions = {ctrl: i for i, ctrl in enumerate(CONTROL_ORDER)}

    for ctrl in CONTROL_ORDER:
        sub = pseudo.loc[pseudo["control_label"] == ctrl].copy()
        y0 = y_positions[ctrl]
        jitter = rng.normal(0, 0.055, size=len(sub))
        color = CONTROL_COLORS[ctrl]
        ax.scatter(
            sub["minus_log10_p"],
            np.full(len(sub), y0) + jitter,
            s=32,
            color=color,
            alpha=0.38,
            edgecolor="white",
            linewidth=0.35,
            zorder=2,
        )
        row = summary.loc[summary["control_label"] == ctrl].iloc[0]
        ax.plot([row.fair_q25_minus_log10_p, row.fair_q75_minus_log10_p], [y0, y0], color="#111827", lw=2.4, alpha=0.85, zorder=4)
        ax.scatter(row.fair_median_minus_log10_p, y0, marker="|", s=180, color="#111827", linewidth=2.0, zorder=5)
        ax.scatter(row.volcano_y_used, y0, marker="D", s=56, color=color, edgecolor="#111827", linewidth=0.7, zorder=6)
        ax.scatter(row.all_replicate_minus_log10_p, y0, marker="x", s=70, color="#111827", linewidth=1.4, zorder=7)

    ax.axvline(-np.log10(0.05), color="#7c8794", lw=1.0, ls=(0, (4, 3)), alpha=0.85)
    ax.axvline(-np.log10(0.01), color="#374151", lw=1.0, ls=(0, (4, 3)), alpha=0.95)
    trans = ax.get_xaxis_transform()
    ax.text(-np.log10(0.05), 0.985, "p=0.05", transform=trans, rotation=90,
            ha="right", va="top", fontsize=7.2, color="#7c8794")
    ax.text(-np.log10(0.01), 0.985, "p=0.01", transform=trans, rotation=90,
            ha="right", va="top", fontsize=7.2, color="#374151")

    ax.set_yticks(np.arange(len(CONTROL_ORDER)))
    ax.set_yticklabels([CONTROL_LABELS[c] for c in CONTROL_ORDER], fontsize=9.0)
    ax.set_ylim(-0.65, len(CONTROL_ORDER) - 0.35)
    ax.invert_yaxis()
    ax.set_xlabel("-log10(moderated eBayes p-value)")
    ax.set_title("Fair-control p-value audit for infection volcano controls", fontsize=12.2, pad=10)
    ax.grid(axis="x", color="#d1d5db", alpha=0.45, lw=0.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#94a3b8", markeredgecolor="white", markersize=6, alpha=0.6, label="two-replicate pseudo-test"),
        plt.Line2D([0], [0], color="#111827", lw=2.4, label="IQR of pseudo-tests"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="#94a3b8", markeredgecolor="#111827", markersize=6, label="value used in volcano"),
        plt.Line2D([0], [0], marker="x", color="#111827", markersize=7, lw=0, label="all-replicate p-value"),
    ]
    ax.legend(handles=handles, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.50), fontsize=7.4, handlelength=1.6, borderaxespad=0.0)
    fig.text(0.02, 0.02, "Control wells have more replicates than perturbation genes; fair pseudo-tests resample plate-matched two-replicate comparisons.", ha="left", va="bottom", fontsize=8.0, color="#4b5563")
    fig.subplots_adjust(left=0.18, right=0.73, top=0.82, bottom=0.18)
    fig.savefig(OUT_FIG / "Figure2S_fair_control_pvalue_audit.png", dpi=350, facecolor="white")
    fig.savefig(OUT_FIG / "Figure2S_fair_control_pvalue_audit.svg", facecolor="white")
    plt.close(fig)


def main() -> None:
    controls, pseudo, summary = load_data()
    plot(pseudo, summary)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
