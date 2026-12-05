"""Display paired NT/NP well effects from the accepted locked-model table.

This is a descriptive plot of saved fitted results, not held-out validation.
Boxes show quartiles and median; whiskers extend to 1.5 IQR. All wells are
shown separately with identical horizontal jitter before and after correction.
Before correction, the reference is the mean of plate-level NT/NP means
(equal well weights within plate, equal plate weights across plates). Saved
observed fractions retain the accepted table's probability convention.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r".")
BASE = ROOT / "artifacts/figure_2"
SOURCE = BASE / "tables/Fair_Control_Volcanoes/locked_model_infection_well_effects.csv"
OUT = BASE
STEM = "Figure2_locked_infection_control_collapse_boxplot"


def main():
    table = pd.read_csv(SOURCE)
    controls = table.loc[table.condition_label.str.lower().isin(["nt", "np"])].copy()
    plate_baselines = controls.groupby("plate")["observed"].mean()
    common_baseline = float(plate_baselines.mean())
    controls["common_nt_np_baseline"] = common_baseline
    controls["raw_log2_vs_common_nt_np"] = np.log2(controls["observed"] / common_baseline)
    cols = ["raw_log2_vs_common_nt_np", "log2_actual_over_expected"]
    if not np.isfinite(controls[cols].to_numpy()).all():
        raise ValueError("Nonfinite control effects: inspect before plotting.")
    if controls.duplicated(["plate", "well_id"]).any():
        raise ValueError("Duplicate control wells.")
    figures = OUT / "figures"
    methods = OUT / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    methods.mkdir(parents=True, exist_ok=True)
    plate_baselines.rename("nt_np_mean_observed").to_csv(methods / (STEM + "_plate_reference.csv"))
    controls.to_csv(methods / (STEM + "_wells.csv"), index=False)
    controls[cols].describe().to_csv(methods / (STEM + "_summary.csv"))
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42,
                         "font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(4.5, 4.7))
    box = ax.boxplot([controls[c] for c in cols], patch_artist=True,
                     widths=0.48, showfliers=False, whis=1.5,
                     medianprops={"color": "#222222", "linewidth": 1.5},
                     boxprops={"edgecolor": "#222222", "linewidth": 1.3},
                     whiskerprops={"color": "#444444"},
                     capprops={"color": "#444444"})
    for patch, color in zip(box["boxes"], ["#b36579", "#9ebccd"]):
        patch.set_facecolor(color)
    jitter = np.random.default_rng(3).uniform(-0.075, 0.075, len(controls))
    for i, col in enumerate(cols, 1):
        ax.scatter(i + jitter, controls[col], s=20, color="#666666",
                   edgecolors="#222222", linewidths=0.45, alpha=0.85, zorder=4)
    ax.axhline(0, color="#777777", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticks([1, 2], ["Raw vs common\nNT/NP baseline", "Plate + covariate\nadjusted"])
    ax.set_ylabel("vRNP entry probability effect\nlog2(observed / expected)")
    ax.set_title("Controls", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0.5, 2.5)
    ax.margins(y=0.12)
    fig.tight_layout(pad=1.3)
    for suffix in ["png", "svg"]:
        fig.savefig(figures / (STEM + "." + suffix), dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Plotted {len(controls)} NT/NP wells; {controls.plate.nunique()} plates.")
    print(f"Common NT/NP baseline: {common_baseline:.8f}")
    print(figures / (STEM + ".png"))


if __name__ == "__main__":
    main()
