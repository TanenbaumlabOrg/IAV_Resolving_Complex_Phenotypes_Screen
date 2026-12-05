from __future__ import annotations

import os
from pathlib import Path

os.environ["SCREEN_ANALYSIS_SUMMARY_GROUP"] = "summary_with_condition_label_phenotype_prediction_rerun_psi"

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

import sys
ROOT = Path(r".")
sys.path.insert(0, str(ROOT))
import plot_replication_probability_expected_over_observed_plate7_bestof_experiment as repmod

OUT_FIG = ROOT / "artifacts" / "figure_3" / "figures"
OUT_METHOD = ROOT / "artifacts" / "figure_3" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_METHOD.mkdir(parents=True, exist_ok=True)

MODEL_SPECS = {
    "nt_wt_3xwt": {"nt", "wt", "3xwt"},
    "nt_wt_only": {"nt", "wt"},
}
EVAL_GROUPS = {
    "nt_wt": {"nt", "wt"},
    "3xwt_holdout": {"3xwt"},
    "all_three_controls": {"nt", "wt", "3xwt"},
}


def fit_models_for_controls(cells: pd.DataFrame, labels: set[str]) -> dict[int, object]:
    models: dict[int, object] = {}
    for plate, grp in cells.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(labels)].dropna(
            subset=repmod.FEATURE_COLS + ["replicating_ever"]
        ).copy()
        if len(train) < repmod.MIN_TRAIN_CELLS or train["replicating_ever"].nunique() < 2:
            continue
        models[int(plate)] = repmod.fit_rf(train)
    return models


def predict_with_models(cells: pd.DataFrame, models: dict[int, object], model_name: str) -> pd.DataFrame:
    frames = []
    for plate, grp in cells.groupby("plate", sort=True):
        if int(plate) not in models:
            continue
        tmp = grp.copy()
        tmp["expected_replication_prob"] = models[int(plate)].predict_proba(
            tmp[repmod.FEATURE_COLS].to_numpy(dtype=float)
        )[:, 1]
        tmp["model_name"] = model_name
        tmp["model_source"] = f"{model_name}_plate_{int(plate)}"
        frames.append(tmp)
    return pd.concat(frames, ignore_index=True)


def build_well_table(pred: pd.DataFrame) -> pd.DataFrame:
    well = repmod.build_well_table(pred)
    well["model_name"] = pred["model_name"].iloc[0]
    return well


def residual_metrics(well: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, model_well in well.groupby("model_name"):
        for eval_name, labels in EVAL_GROUPS.items():
            sub = model_well.loc[model_well["condition_label_lower"].isin(labels)].copy()
            if sub.empty:
                continue
            vals = sub["log2fc_observed_over_expected"].to_numpy(dtype=float)
            weights = sub["n_infected"].to_numpy(dtype=float)
            rows.append({
                "model_name": model_name,
                "eval_group": eval_name,
                "n_wells": int(sub.shape[0]),
                "n_cells": int(sub["n_infected"].sum()),
                "weighted_mean_log2fc": float(np.average(vals, weights=weights)),
                "mean_abs_log2fc": float(np.mean(np.abs(vals))),
                "weighted_mean_abs_log2fc": float(np.average(np.abs(vals), weights=weights)),
                "sd_log2fc": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "mad_log2fc": float(np.median(np.abs(vals - np.median(vals)))),
                "span_log2fc": float(np.max(vals) - np.min(vals)) if len(vals) else np.nan,
                "rmse_log2fc": float(np.sqrt(np.average(vals ** 2, weights=weights))),
            })
    return pd.DataFrame(rows)


def cell_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, model_cells in pred.groupby("model_name"):
        for eval_name, labels in EVAL_GROUPS.items():
            sub = model_cells.loc[model_cells["condition_label_lower"].isin(labels)].copy()
            if sub.empty:
                continue
            y = sub["replicating_ever"].to_numpy(dtype=int)
            p = np.clip(sub["expected_replication_prob"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
            rows.append({
                "model_name": model_name,
                "eval_group": eval_name,
                "n_cells": int(sub.shape[0]),
                "observed_fraction": float(np.mean(y)),
                "mean_expected_fraction": float(np.mean(p)),
                "brier": float(brier_score_loss(y, p)),
                "log_loss": float(log_loss(y, p, labels=[0, 1])),
            })
    return pd.DataFrame(rows)


def high_load_support(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for plate, grp in cells.groupby("plate", sort=True):
        ntwt = grp.loc[grp["condition_label_lower"].isin({"nt", "wt"})].copy()
        all3 = grp.loc[grp["condition_label_lower"].isin({"nt", "wt", "3xwt"})].copy()
        tx = grp.loc[grp["condition_label_lower"].eq("3xwt")].copy()
        if ntwt.empty or tx.empty:
            continue
        ntwt_p95 = float(ntwt["feature43_max_pre9"].quantile(0.95))
        ntwt_max = float(ntwt["feature43_max_pre9"].max())
        all3_p95 = float(all3["feature43_max_pre9"].quantile(0.95))
        tx_above_ntwt_p95 = float((tx["feature43_max_pre9"] > ntwt_p95).mean())
        tx_above_ntwt_max = float((tx["feature43_max_pre9"] > ntwt_max).mean())
        rows.append({
            "plate": int(plate),
            "ntwt_n": int(ntwt.shape[0]),
            "3xwt_n": int(tx.shape[0]),
            "ntwt_load_median": float(ntwt["feature43_max_pre9"].median()),
            "3xwt_load_median": float(tx["feature43_max_pre9"].median()),
            "ntwt_load_p95": ntwt_p95,
            "ntwt_load_max": ntwt_max,
            "all3_load_p95": all3_p95,
            "3xwt_fraction_above_ntwt_p95": tx_above_ntwt_p95,
            "3xwt_fraction_above_ntwt_max": tx_above_ntwt_max,
        })
    return pd.DataFrame(rows)


def plot_metrics(metrics: pd.DataFrame, support: pd.DataFrame) -> None:
    plt.rcParams["svg.fonttype"] = "none"
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.7), dpi=260)
    order = ["nt_wt", "3xwt_holdout", "all_three_controls"]
    colors = {"nt_wt_3xwt": "#355070", "nt_wt_only": "#111827"}
    width = 0.34
    x = np.arange(len(order))
    for offset, model_name in [(-width / 2, "nt_wt_3xwt"), (width / 2, "nt_wt_only")]:
        sub = metrics.loc[metrics["model_name"].eq(model_name)].set_index("eval_group").reindex(order)
        axes[0].bar(x + offset, sub["sd_log2fc"], width=width, color=colors[model_name], label=model_name.replace("_", "+"))
        axes[1].bar(x + offset, sub["weighted_mean_abs_log2fc"], width=width, color=colors[model_name])
    axes[0].set_title("Control well residual spread")
    axes[0].set_ylabel("SD log2(obs/exp)")
    axes[1].set_title("Absolute residual")
    axes[1].set_ylabel("weighted mean |log2(obs/exp)|")
    for ax in axes[:2]:
        ax.set_xticks(x)
        ax.set_xticklabels(["NT+WT", "3xWT", "all 3"], rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False, fontsize=8)

    axes[2].bar(support["plate"].astype(str), support["3xwt_fraction_above_ntwt_p95"], color="#d97706")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("3xWT high-load extrapolation")
    axes[2].set_ylabel("fraction 3xWT cells > NT+WT p95 load")
    axes[2].set_xlabel("plate")
    axes[2].grid(axis="y", alpha=0.22)
    fig.suptitle("Replication expected-model check: excluding 3xWT from training", y=1.03, fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "Figure3_replication_model_ntwt_vs_ntwt3xwt_diagnostics.png", bbox_inches="tight", dpi=320)
    fig.savefig(OUT_FIG / "Figure3_replication_model_ntwt_vs_ntwt3xwt_diagnostics.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with h5py.File(repmod.H5_MAIN, "r") as h5:
        summary = repmod.load_summary_df(h5, repmod.SUMMARY_GROUP)
    summary = repmod.prepare_summary(summary)
    well_frac = repmod.build_well_infected_fraction(summary)
    cells = repmod.filter_replication_cells(summary, well_frac)

    pred_frames = []
    well_frames = []
    train_rows = []
    for model_name, labels in MODEL_SPECS.items():
        models = fit_models_for_controls(cells, labels)
        for plate, grp in cells.groupby("plate", sort=True):
            train = grp.loc[grp["condition_label_lower"].isin(labels)].copy()
            train_rows.append({
                "model_name": model_name,
                "plate": int(plate),
                "training_labels": ",".join(sorted(labels)),
                "n_train_cells": int(train.shape[0]),
                "n_train_replicating": int(train["replicating_ever"].sum()),
                "train_replication_fraction": float(train["replicating_ever"].mean()) if len(train) else np.nan,
                "load_min": float(train["feature43_max_pre9"].min()) if len(train) else np.nan,
                "load_p50": float(train["feature43_max_pre9"].median()) if len(train) else np.nan,
                "load_p95": float(train["feature43_max_pre9"].quantile(0.95)) if len(train) else np.nan,
                "load_max": float(train["feature43_max_pre9"].max()) if len(train) else np.nan,
                "model_fit": int(plate) in models,
            })
        pred = predict_with_models(cells, models, model_name)
        pred_frames.append(pred)
        well_frames.append(build_well_table(pred))

    pred_all = pd.concat(pred_frames, ignore_index=True)
    well_all = pd.concat(well_frames, ignore_index=True)
    residual = residual_metrics(well_all)
    cell = cell_metrics(pred_all)
    support = high_load_support(cells)
    train = pd.DataFrame(train_rows)

    pred_all.to_csv(OUT_METHOD / "Figure3_replication_model_ntwt_vs_ntwt3xwt_cell_predictions.csv", index=False)
    well_all.to_csv(OUT_METHOD / "Figure3_replication_model_ntwt_vs_ntwt3xwt_well_residuals.csv", index=False)
    residual.to_csv(OUT_METHOD / "Figure3_replication_model_ntwt_vs_ntwt3xwt_residual_metrics.csv", index=False)
    cell.to_csv(OUT_METHOD / "Figure3_replication_model_ntwt_vs_ntwt3xwt_cell_metrics.csv", index=False)
    support.to_csv(OUT_METHOD / "Figure3_replication_model_ntwt_vs_ntwt3xwt_high_load_support.csv", index=False)
    train.to_csv(OUT_METHOD / "Figure3_replication_model_ntwt_vs_ntwt3xwt_training_support.csv", index=False)
    plot_metrics(residual, support)

    print("Residual metrics:")
    print(residual.to_string(index=False))
    print("\nCell metrics:")
    print(cell.to_string(index=False))
    print("\nHigh-load support:")
    print(support.to_string(index=False))
    print("\nTraining support:")
    print(train.to_string(index=False))


if __name__ == "__main__":
    main()

