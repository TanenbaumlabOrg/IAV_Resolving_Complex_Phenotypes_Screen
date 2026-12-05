"""Show NT/WT replication variation before and after model correction.

This is the replication analogue of the Figure 2 control-collapse panel. The
uncorrected value is each control well's smoothed observed replication fraction
relative to the pooled NT/WT fraction on its own plate. The corrected value is
the same observed fraction relative to the mean probability predicted by the
final per-plate NT+WT random forest. Thus, the comparison isolates within-plate
covariate correction and does not credit the model for between-plate baselines.

This is a descriptive fitted-model diagnostic, not held-out validation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(r".")
SCRIPT_PATH = Path(__file__).resolve()
SOURCE = (
    ROOT
    / "artifacts"
    / "figure_3"
   
    / "tables"
   
    / "Figure3_replication_model_ntwt_vs_ntwt3xwt_well_residuals.csv"
)
if "final" in SCRIPT_PATH.parts:
    OUTPUT_ROOT = ROOT / "artifacts" / "final" / "figure_3"
elif "Final" in SCRIPT_PATH.parts:
    OUTPUT_ROOT = ROOT / "artifacts" / "figure_3"
else:
    OUTPUT_ROOT = ROOT / "artifacts" / "figure_3"
OUT_FIG = OUTPUT_ROOT / "figures" / "supplementary"
OUT_METHOD = OUTPUT_ROOT / "tables" / "supplementary"
STEM = "Figure3S_replication_control_collapse_boxplot"


def summarize(values: pd.Series) -> dict[str, float]:
    arr = values.to_numpy(dtype=float)
    q25, q75 = np.quantile(arr, [0.25, 0.75])
    return {
        "n_wells": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "sd": float(np.std(arr, ddof=1)),
        "iqr": float(q75 - q25),
        "rms_from_zero": float(np.sqrt(np.mean(arr**2))),
        "mean_absolute_effect": float(np.mean(np.abs(arr))),
        "span": float(np.max(arr) - np.min(arr)),
    }


def prepare() -> tuple[pd.DataFrame, pd.DataFrame]:
    wells = pd.read_csv(SOURCE)
    wells = wells.loc[
        wells["model_name"].eq("nt_wt_only")
        & wells["condition_label_lower"].isin({"nt", "wt"})
    ].copy()
    if wells.empty:
        raise RuntimeError("No NT/WT wells from the final nt_wt_only model.")
    if wells.duplicated(["plate", "well_id"]).any():
        raise RuntimeError("Duplicate NT/WT plate-well rows in model table.")

    # Pool the observed cell counts within plate, preserving the same 0.5/1
    # smoothing convention used in the accepted well-level model table.
    plate = wells.groupby("plate", as_index=False).agg(
        plate_n_infected=("n_infected", "sum"),
        plate_n_replicating=("n_replicating", "sum"),
        n_control_wells=("well_id", "size"),
    )
    plate["plate_nt_wt_baseline"] = (
        plate["plate_n_replicating"] + 0.5
    ) / (plate["plate_n_infected"] + 1.0)
    wells = wells.merge(
        plate[["plate", "plate_nt_wt_baseline", "n_control_wells"]],
        on="plate",
        how="left",
        validate="many_to_one",
    )
    wells["uncorrected_log2_effect"] = np.log2(
        wells["observed_fraction_smoothed"] / wells["plate_nt_wt_baseline"]
    )
    wells["corrected_log2_effect"] = wells["log2fc_observed_over_expected"]

    effect_cols = ["uncorrected_log2_effect", "corrected_log2_effect"]
    if not np.isfinite(wells[effect_cols].to_numpy(dtype=float)).all():
        raise RuntimeError("Nonfinite effects in control-collapse table.")

    rows = []
    for key, label in [
        ("uncorrected_log2_effect", "Uncorrected"),
        ("corrected_log2_effect", "Model-adjusted"),
    ]:
        rows.append({"state": label, **summarize(wells[key])})
    summary = pd.DataFrame(rows)
    return wells, summary


def plot(wells: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 11,
        }
    )
    cols = ["uncorrected_log2_effect", "corrected_log2_effect"]
    values = [wells[col].to_numpy(dtype=float) for col in cols]
    fig, ax = plt.subplots(figsize=(4.35, 4.55), dpi=240)
    box = ax.boxplot(
        values,
        patch_artist=True,
        widths=0.48,
        showfliers=False,
        whis=1.5,
        medianprops={"color": "#222222", "linewidth": 1.5},
        boxprops={"edgecolor": "#222222", "linewidth": 1.3},
        whiskerprops={"color": "#444444", "linewidth": 1.0},
        capprops={"color": "#444444", "linewidth": 1.0},
    )
    for patch, color in zip(box["boxes"], ["#b36579", "#9ebccd"]):
        patch.set_facecolor(color)

    jitter = np.random.default_rng(3).uniform(-0.072, 0.072, len(wells))
    for i, col in enumerate(cols, 1):
        ax.scatter(
            i + jitter,
            wells[col],
            s=21,
            color="#666666",
            edgecolors="#222222",
            linewidths=0.45,
            alpha=0.85,
            zorder=4,
        )

    ax.axhline(0, color="#777777", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticks(
        [1, 2],
        ["Uncorrected vs\nplate baseline", "Replication model\nadjusted"],
    )
    ax.set_ylabel("Replication probability effect\nlog2(observed / expected)")
    ax.set_title("NT/WT control variation", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0.5, 2.5)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.7, alpha=0.75)
    ax.margins(y=0.12)
    fig.tight_layout(pad=1.1)
    fig.savefig(OUT_FIG / f"{STEM}.png", dpi=350, facecolor="white")
    fig.savefig(OUT_FIG / f"{STEM}.svg", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_METHOD.mkdir(parents=True, exist_ok=True)
    wells, summary = prepare()
    wells.to_csv(OUT_METHOD / f"{STEM}_wells.csv", index=False)
    summary.to_csv(OUT_METHOD / f"{STEM}_summary.csv", index=False)
    plot(wells)
    print(summary.to_string(index=False))
    print("\nControl wells per plate:")
    print(wells.groupby("plate")["well_id"].size().to_string())


if __name__ == "__main__":
    main()
