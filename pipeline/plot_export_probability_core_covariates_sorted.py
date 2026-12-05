from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from downstream_exclusions import load_downstream_replicate_exclusions

from analyze_export_probability_covariate_screen_nt_wt import (
    MAX_INF_TP,
    MIN_LIFESPAN,
    add_basic_columns,
    add_phase_dummies,
    add_well_level_covariates,
    build_preinfection_feature_matrix,
    load_summary_df,
)


ROOT = Path(r".")
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "plots"

OUT_CELLS = DATA_DIR / "export_probability_core_covariates_all_genes_selected_cells.csv"
OUT_WELL = DATA_DIR / "export_probability_core_covariates_all_genes_well_level.csv"
OUT_GENE = DATA_DIR / "export_probability_core_covariates_all_genes_gene_summary.csv"
OUT_TRAIN = DATA_DIR / "export_probability_core_covariates_training_summary.csv"
OUT_PNG = PLOTS_DIR / "export_probability_core_covariates_sorted.png"
OUT_SVG = PLOTS_DIR / "export_probability_core_covariates_sorted.svg"
OUT_CAPPED_PNG = PLOTS_DIR / "export_probability_core_covariates_sorted_ymin_minus3.png"
OUT_CAPPED_SVG = PLOTS_DIR / "export_probability_core_covariates_sorted_ymin_minus3.svg"

TRAIN_LABELS = {"nt", "wt"}
FEATURES = [
    "phase_g1",
    "phase_mid",
    "phase_g2",
    "well_infected_fraction",
    "well_replication_fraction",
]
MIN_TRAIN_CELLS = 120
EPS = 1e-6

CONTROL_COLORS = {
    "nt": "#2a9d8f",
    "np": "#2a9d8f",
    "wt": "#577590",
    "3xwt": "#355070",
    "bafa": "#7f5539",
}
SCREEN_COLOR = "#8d99ae"
LOW_N_COLOR = "#8d99ae"
VERY_LOW_N_COLOR = "#d62828"


def point_color(label: str) -> str:
    return CONTROL_COLORS.get(str(label).lower(), SCREEN_COLOR)


def filter_export_cells(df: pd.DataFrame) -> pd.DataFrame:
    plate_max = df.groupby("plate", as_index=False).agg(
        plate_max_time_index=("last_time_index", "max")
    )
    df = df.merge(plate_max, on="plate", how="left")
    pre_inf_ok = (df["infected_onset_time"] <= 2) | ((df["infected_onset_time"] - df["first_time_index"]) >= 2)
    available_after_replication = (
        np.minimum(df["last_time_index"], df["plate_max_time_index"]) - df["replicating_onset_time"]
    )
    selected = df.loc[
        (df["lifespan"] >= MIN_LIFESPAN)
        & (df["infected_ever"] == 1)
        & (df["replicating_ever"] == 1)
        & df["infected_onset_time"].notna()
        & df["replicating_onset_time"].notna()
        & (df["infected_onset_time"] <= MAX_INF_TP)
        & pre_inf_ok
        & (available_after_replication >= 20)
        & df["exporting_ever"].notna()
        & df["feature43_max_pre9"].notna()
    ].copy()
    selected["exporting_ever"] = selected["exporting_ever"].astype(int)
    selected["upper_time"] = selected["infected_onset_time"]
    selected["plate_max_time_index"] = selected["plate_max_time_index"]
    selected["available_tp_after_replication"] = available_after_replication.loc[selected.index]
    return selected


def make_model() -> object:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=0),
    )


def fit_predict(feature_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_frames = []
    train_rows = []
    for plate, grp in feature_df.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(TRAIN_LABELS)].dropna(subset=FEATURES + ["exporting_ever"])
        if len(train) < MIN_TRAIN_CELLS or train["exporting_ever"].nunique() < 2:
            train_rows.append(
                {
                    "plate": int(plate),
                    "fit_status": "too_few_nt_wt_cells_or_no_variation",
                    "n_train_cells": int(len(train)),
                    "train_export_fraction": float(train["exporting_ever"].mean()) if len(train) else np.nan,
                    "train_score": np.nan,
                }
            )
            continue
        model = make_model()
        model.fit(train[FEATURES].to_numpy(dtype=float), train["exporting_ever"].to_numpy(dtype=int))
        pred = grp.dropna(subset=FEATURES).copy()
        pred_for_model = pred.copy()
        for upstream_feature in ["well_infected_fraction", "well_replication_fraction"]:
            pred_for_model[upstream_feature] = pred_for_model[upstream_feature].clip(
                lower=float(train[upstream_feature].min()),
                upper=float(train[upstream_feature].max()),
            )
        pred["well_infected_fraction_clamped"] = pred_for_model["well_infected_fraction"]
        pred["well_replication_fraction_clamped"] = pred_for_model["well_replication_fraction"]
        pred["upstream_covariate_was_clamped"] = (
            (pred["well_infected_fraction"] != pred["well_infected_fraction_clamped"])
            | (pred["well_replication_fraction"] != pred["well_replication_fraction_clamped"])
        )
        pred["expected_export_probability"] = model.predict_proba(pred_for_model[FEATURES].to_numpy(dtype=float))[:, 1]
        pred_frames.append(pred)
        train_rows.append(
            {
                "plate": int(plate),
                "fit_status": "ok",
                "n_train_cells": int(len(train)),
                "train_export_fraction": float(train["exporting_ever"].mean()),
                "train_score": float(model.score(train[FEATURES].to_numpy(dtype=float), train["exporting_ever"].to_numpy(dtype=int))),
                "nt_wt_min_well_infected_fraction": float(train["well_infected_fraction"].min()),
                "nt_wt_max_well_infected_fraction": float(train["well_infected_fraction"].max()),
                "nt_wt_min_well_replication_fraction": float(train["well_replication_fraction"].min()),
                "nt_wt_max_well_replication_fraction": float(train["well_replication_fraction"].max()),
            }
        )
    if not pred_frames:
        raise RuntimeError("No per-plate export probability models could be fit.")
    return pd.concat(pred_frames, ignore_index=True), pd.DataFrame(train_rows)


def build_well_table(pred: pd.DataFrame) -> pd.DataFrame:
    well = (
        pred.groupby(["condition_label", "condition_label_lower", "plate", "well_id"], as_index=False)
        .agg(
            n_cells=("exporting_ever", "size"),
            n_exporting=("exporting_ever", "sum"),
            observed_fraction=("exporting_ever", "mean"),
            expected_fraction_raw=("expected_export_probability", "mean"),
            n_cells_with_clamped_upstream_covariate=("upstream_covariate_was_clamped", "sum"),
        )
        .sort_values(["plate", "well_id"])
        .reset_index(drop=True)
    )

    well["observed_fraction_smoothed_raw"] = (well["n_exporting"] + 0.5) / (well["n_cells"] + 1.0)
    well["expected_fraction_smoothed_raw"] = (
        well["expected_fraction_raw"] * well["n_cells"] + 0.5
    ) / (well["n_cells"] + 1.0)

    control = well.loc[well["condition_label_lower"].isin(TRAIN_LABELS)].copy()
    baseline_rows = []
    for plate, grp in control.groupby("plate", sort=True):
        obs = float(grp["n_exporting"].sum())
        n = float(grp["n_cells"].sum())
        exp = float((grp["expected_fraction_raw"] * grp["n_cells"]).sum())
        observed_smoothed = (obs + 0.5) / (n + 1.0)
        expected_smoothed = (exp + 0.5) / (n + 1.0)
        baseline_rows.append(
            {
                "plate": int(plate),
                "plate_control_observed_over_expected": observed_smoothed / max(expected_smoothed, EPS),
                "plate_control_log2_observed_over_expected": float(
                    np.log2(observed_smoothed / max(expected_smoothed, EPS))
                ),
            }
        )
    baseline = pd.DataFrame(baseline_rows)
    well = well.merge(baseline, on="plate", how="left")
    well["expected_fraction"] = np.clip(
        well["expected_fraction_raw"] * well["plate_control_observed_over_expected"],
        EPS,
        1.0 - EPS,
    )
    well["expected_fraction_smoothed"] = (well["expected_fraction"] * well["n_cells"] + 0.5) / (well["n_cells"] + 1.0)
    well["observed_fraction_smoothed"] = well["observed_fraction_smoothed_raw"]
    well["log2_observed_over_expected"] = np.log2(
        well["observed_fraction_smoothed"] / well["expected_fraction_smoothed"]
    )
    well["raw_log2_observed_over_expected"] = np.log2(
        well["observed_fraction_smoothed_raw"] / well["expected_fraction_smoothed_raw"]
    )
    summary_exclusions = load_downstream_replicate_exclusions("export_summary")
    well["excluded_from_summary"] = well.apply(
        lambda r: (str(r["condition_label_lower"]), int(r["plate"]), int(r["well_id"])) in summary_exclusions,
        axis=1,
    )
    return well


def summarize_genes(well: pd.DataFrame) -> pd.DataFrame:
    rows = []
    summary_well = well.loc[~well["excluded_from_summary"]].copy()
    for condition, grp in summary_well.groupby("condition_label", sort=False):
        vals = grp["log2_observed_over_expected"].to_numpy(dtype=float)
        weights = grp["n_cells"].to_numpy(dtype=float)
        rows.append(
            {
                "condition_label": condition,
                "condition_label_lower": str(grp["condition_label_lower"].iloc[0]),
                "n_wells": int(grp.shape[0]),
                "n_plates": int(grp["plate"].nunique()),
                "total_cells": int(grp["n_cells"].sum()),
                "total_exporting": int(grp["n_exporting"].sum()),
                "mean_log2_observed_over_expected": float(np.mean(vals)),
                "weighted_mean_log2_observed_over_expected": float(np.average(vals, weights=weights)) if weights.sum() > 0 else float(np.mean(vals)),
                "sd_log2_observed_over_expected": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "replicate_span": float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 0.0,
                "n_excluded_replicates": int(
                    well.loc[(well["condition_label"] == condition) & (well["excluded_from_summary"])].shape[0]
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["weighted_mean_log2_observed_over_expected", "condition_label"],
        ascending=[True, True],
    ).reset_index(drop=True)


def plot_sorted(
    well: pd.DataFrame,
    gene: pd.DataFrame,
    out_png: Path,
    out_svg: Path,
    ymin_cap: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(24, 8), dpi=220)
    xpos = np.arange(gene.shape[0])

    for i, row in gene.iterrows():
        label = row["condition_label"]
        sub = well.loc[well["condition_label"] == label].copy()
        color = point_color(label)
        y = sub["log2_observed_over_expected"].to_numpy(dtype=float)
        clipped_low = np.zeros_like(y, dtype=bool)
        if ymin_cap is not None:
            clipped_low = y < ymin_cap
            y = np.maximum(y, ymin_cap)
        xvals = np.full_like(y, xpos[i], dtype=float) + np.linspace(-0.12, 0.12, len(y))
        nvals = sub["n_cells"].to_numpy(dtype=float)
        very_low = nvals < 5
        low = (nvals < 20) & ~very_low
        excluded = sub["excluded_from_summary"].to_numpy(dtype=bool)
        normal = ~(very_low | low | excluded | clipped_low)

        if np.any(normal):
            ax.scatter(
                xvals[normal],
                y[normal],
                s=38,
                marker="o",
                color=color,
                edgecolor="none",
                alpha=0.92,
                zorder=3,
            )
        if np.any(low):
            ax.scatter(
                xvals[low],
                y[low],
                s=52,
                marker="D",
                color=LOW_N_COLOR,
                edgecolor="black",
                linewidth=0.7,
                alpha=0.98,
                zorder=4,
            )
        if np.any(very_low):
            ax.scatter(
                xvals[very_low],
                y[very_low],
                s=58,
                marker="D",
                color=VERY_LOW_N_COLOR,
                edgecolor="black",
                linewidth=0.8,
                alpha=0.98,
                zorder=5,
            )
        if np.any(clipped_low):
            ax.scatter(
                xvals[clipped_low],
                y[clipped_low],
                s=90,
                marker="v",
                color="#ffffff",
                edgecolor="#d00000",
                linewidth=1.2,
                alpha=1.0,
                zorder=7,
            )
        if np.any(excluded):
            ax.scatter(
                xvals[excluded],
                y[excluded],
                s=82,
                marker="X",
                color="#ffffff",
                edgecolor="#d00000",
                linewidth=1.2,
                alpha=1.0,
                zorder=6,
            )

        mean = row["mean_log2_observed_over_expected"]
        sd = row["sd_log2_observed_over_expected"]
        ax.vlines(xpos[i], mean - sd, mean + sd, color=color, linewidth=2.0, alpha=0.9, zorder=2)
        ax.scatter(
            [xpos[i]],
            [mean],
            s=50,
            marker="s",
            color=color,
            edgecolor="black",
            linewidth=0.8,
            zorder=5,
        )

    ax.axhline(0, color="black", linewidth=1.0, alpha=0.6)
    ax.set_xticks(xpos)
    ax.set_xticklabels(gene["condition_label"], rotation=90, fontsize=8)
    ax.set_ylabel("log2(observed / expected) export fraction")
    title = "Export Probability: Per-Plate Core Covariate Correction, Plate-Baseline Centered"
    if ymin_cap is not None:
        title += f" (y clipped at {ymin_cap:g})"
        ax.set_ylim(bottom=ymin_cap)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    ax.margins(x=0.01)

    for label in ax.get_xticklabels():
        label.set_color(point_color(label.get_text()))
        if label.get_text().lower() in {"nt", "np", "wt", "3xwt", "bafa"}:
            label.set_fontweight("bold")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SCREEN_COLOR, markersize=7, label="screen genes"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CONTROL_COLORS["nt"], markersize=7, label="nt / NP"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CONTROL_COLORS["wt"], markersize=7, label="wt"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CONTROL_COLORS["3xwt"], markersize=7, label="3xwt"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CONTROL_COLORS["bafa"], markersize=7, label="BafA"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#6c757d", markeredgecolor="black", markersize=7, label="mean"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=LOW_N_COLOR, markeredgecolor="black", markersize=7, label="5 to 19 cells"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=VERY_LOW_N_COLOR, markeredgecolor="black", markersize=7, label="< 5 cells"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#ffffff", markeredgecolor="#d00000", markersize=8, label="excluded from summary"),
    ]
    if ymin_cap is not None:
        handles.append(
            Line2D([0], [0], marker="v", color="none", markerfacecolor="#ffffff", markeredgecolor="#d00000", markersize=8, label=f"value < {ymin_cap:g}")
        )
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary = add_basic_columns(load_summary_df())
    summary = add_well_level_covariates(summary)
    selected = filter_export_cells(summary)
    feature_df = add_phase_dummies(build_preinfection_feature_matrix(selected))
    feature_df.to_csv(OUT_CELLS, index=False)

    pred, train = fit_predict(feature_df)
    well = build_well_table(pred)
    gene = summarize_genes(well)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    well.to_csv(OUT_WELL, index=False)
    gene.to_csv(OUT_GENE, index=False)
    train.to_csv(OUT_TRAIN, index=False)
    plot_sorted(well, gene, OUT_PNG, OUT_SVG)
    plot_sorted(well, gene, OUT_CAPPED_PNG, OUT_CAPPED_SVG, ymin_cap=-3.0)


if __name__ == "__main__":
    main()
