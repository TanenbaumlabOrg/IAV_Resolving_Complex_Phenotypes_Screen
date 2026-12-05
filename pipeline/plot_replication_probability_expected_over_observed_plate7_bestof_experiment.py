from __future__ import annotations

import os
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(r".")
H5_MAIN = ROOT / "data" / "screen_analysis_export_final.h5"
SUMMARY_GROUP = os.environ.get("SCREEN_ANALYSIS_SUMMARY_GROUP", "summary_with_condition_label")
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "plots"

OUT_WELL = DATA_DIR / "replication_probability_expected_over_observed_plate7_bestof_experiment_well_level.csv"
OUT_GENE = DATA_DIR / "replication_probability_expected_over_observed_plate7_bestof_experiment_gene_summary.csv"
OUT_DECISIONS = DATA_DIR / "replication_probability_expected_over_observed_plate7_bestof_experiment_decisions.csv"
OUT_PNG = PLOTS_DIR / "replication_probability_expected_over_observed_plate7_bestof_experiment_sorted.png"
OUT_SVG = PLOTS_DIR / "replication_probability_expected_over_observed_plate7_bestof_experiment_sorted.svg"

MIN_LIFESPAN = 40
MAX_INF_TP = 8
MIN_TRAIN_CELLS = 200
CONTROL_LABELS = {"nt", "wt", "3xwt"}
EXCLUDE_GENES = {"NP", "BafA"}
SPAN_THRESHOLD = 0.3

PHASE_FEATURE = "cell_cycle_phase_intensity2_gmm"
FEATURE_COLS = ["feature43_max_pre9", "phase_g1", "phase_mid", "phase_g2", "well_infected_fraction"]
CONTROL_COLORS = {
    "nt": "#2a9d8f",
    "np": "#2a9d8f",
    "wt": "#577590",
    "3xwt": "#355070",
    "bafa": "#7f5539",
}
SCREEN_COLOR = "#8d99ae"


def decode_text(ds) -> list[str]:
    arr = ds[()]
    if arr.ndim != 2:
        raise RuntimeError(f"Unexpected text shape: {arr.shape}")
    return ["".join(chr(c) for c in arr[:, i]).rstrip() for i in range(arr.shape[1])]


def load_summary_df(h5: h5py.File, group_name: str) -> pd.DataFrame:
    grp = h5[group_name]
    cols = decode_text(grp["__column_names__"])
    n_rows = int(np.squeeze(grp[cols[0]][()]).shape[0])
    data = {}
    for col in cols:
        arr = grp[col][()]
        if arr.dtype == np.uint16:
            data[col] = ["".join(chr(c) for c in arr[:, i]).rstrip() for i in range(arr.shape[1])]
        else:
            arr = np.squeeze(arr)
            if arr.shape[0] != n_rows:
                raise RuntimeError(f"Column {col} has unexpected shape {arr.shape}")
            data[col] = arr
    return pd.DataFrame(data)


def point_color(label: str) -> str:
    return CONTROL_COLORS.get(label.lower(), SCREEN_COLOR)


def prepare_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["condition_label_lower"] = out["condition_label"].str.lower()
    out["plate"] = pd.to_numeric(out["unique_plate_index"], errors="coerce").astype(np.int64)
    out["well_id"] = pd.to_numeric(out["unique_condition_index"], errors="coerce").astype(np.int64)
    out["infected_ever"] = pd.to_numeric(out["infected_ever"], errors="coerce").fillna(0).astype(int)
    out["replicating_ever"] = pd.to_numeric(out["replicating_ever"], errors="coerce").fillna(0).astype(int)
    out["infected_onset_time"] = pd.to_numeric(out["infected_onset_time"], errors="coerce")
    out["first_time_index"] = pd.to_numeric(out["first_time_index"], errors="coerce")
    out["last_time_index"] = pd.to_numeric(out["last_time_index"], errors="coerce")
    out["lifespan"] = out["last_time_index"] - out["first_time_index"] + 1
    out["feature43_max_pre9"] = pd.to_numeric(out["feature43_max_pre9"], errors="coerce")
    out[PHASE_FEATURE] = pd.to_numeric(out[PHASE_FEATURE], errors="coerce")
    return out


def build_well_infected_fraction(summary: pd.DataFrame) -> pd.DataFrame:
    eligible = summary.loc[summary["lifespan"] >= MIN_LIFESPAN].copy()
    return eligible.groupby(["plate", "well_id"], as_index=False).agg(
        well_infected_fraction=("infected_ever", "mean")
    )


def filter_replication_cells(summary: pd.DataFrame, well_frac: pd.DataFrame) -> pd.DataFrame:
    out = summary.loc[
        (summary["lifespan"] >= MIN_LIFESPAN)
        & (summary["infected_ever"] == 1)
        & (summary["infected_onset_time"] <= MAX_INF_TP)
        & summary["feature43_max_pre9"].notna()
        & summary[PHASE_FEATURE].notna()
    ].copy()
    out = out.merge(well_frac, on=["plate", "well_id"], how="left")
    out["phase_g1"] = (out[PHASE_FEATURE] == 1.0).astype(float)
    out["phase_mid"] = (out[PHASE_FEATURE] == 1.5).astype(float)
    out["phase_g2"] = (out[PHASE_FEATURE] == 2.0).astype(float)
    return out


def fit_rf(train: pd.DataFrame) -> RandomForestClassifier:
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=20,
        random_state=0,
        n_jobs=-1,
    )
    rf.fit(train[FEATURE_COLS].to_numpy(dtype=float), train["replicating_ever"].to_numpy(dtype=int))
    return rf


def fit_models(cells: pd.DataFrame) -> tuple[dict[int, RandomForestClassifier], RandomForestClassifier, RandomForestClassifier]:
    per_plate: dict[int, RandomForestClassifier] = {}
    for plate, grp in cells.groupby("plate", sort=True):
        train = grp.loc[grp["condition_label_lower"].isin(CONTROL_LABELS)].dropna(subset=FEATURE_COLS + ["replicating_ever"]).copy()
        if len(train) < MIN_TRAIN_CELLS or train["replicating_ever"].nunique() < 2:
            continue
        per_plate[int(plate)] = fit_rf(train)

    global_train = cells.loc[cells["condition_label_lower"].isin(CONTROL_LABELS)].dropna(subset=FEATURE_COLS + ["replicating_ever"]).copy()
    non7_train = global_train.loc[global_train["plate"] != 7].copy()
    if len(global_train) < MIN_TRAIN_CELLS or global_train["replicating_ever"].nunique() < 2:
        raise RuntimeError("Global consensus model failed.")
    if len(non7_train) < MIN_TRAIN_CELLS or non7_train["replicating_ever"].nunique() < 2:
        raise RuntimeError("Non-7 consensus model failed.")
    global_model = fit_rf(global_train)
    non7_model = fit_rf(non7_train)
    return per_plate, global_model, non7_model


def predict_with_model(cells: pd.DataFrame, model: RandomForestClassifier) -> pd.Series:
    return pd.Series(model.predict_proba(cells[FEATURE_COLS].to_numpy(dtype=float))[:, 1], index=cells.index)


def build_pred_cells(cells: pd.DataFrame, per_plate: dict[int, RandomForestClassifier]) -> pd.DataFrame:
    frames = []
    for plate, grp in cells.groupby("plate", sort=True):
        if plate not in per_plate:
            continue
        tmp = grp.copy()
        tmp["expected_replication_prob"] = per_plate[plate].predict_proba(tmp[FEATURE_COLS].to_numpy(dtype=float))[:, 1]
        tmp["model_source"] = f"plate_{plate}"
        frames.append(tmp)
    if not frames:
        raise RuntimeError("No per-plate predictions were generated.")
    return pd.concat(frames, ignore_index=True)


def build_well_table(pred_cells: pd.DataFrame) -> pd.DataFrame:
    well = pred_cells.groupby(
        ["condition_label", "condition_label_lower", "plate", "well_id", "model_source"], as_index=False
    ).agg(
        observed_fraction=("replicating_ever", "mean"),
        expected_fraction=("expected_replication_prob", "mean"),
        n_infected=("replicating_ever", "size"),
        n_replicating=("replicating_ever", "sum"),
    )
    well["observed_fraction_smoothed"] = (well["n_replicating"] + 0.5) / (well["n_infected"] + 1.0)
    well["expected_fraction_smoothed"] = (well["expected_fraction"] * well["n_infected"] + 0.5) / (well["n_infected"] + 1.0)
    well["log2fc_observed_over_expected"] = np.log2(
        well["observed_fraction_smoothed"] / well["expected_fraction_smoothed"]
    )
    return well


def summarize_genes(well: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition, g in well.groupby("condition_label", sort=False):
        vals = g["log2fc_observed_over_expected"].to_numpy(dtype=float)
        w = g["n_infected"].to_numpy(dtype=float)
        rows.append(
            {
                "condition_label": condition,
                "n_wells": int(g.shape[0]),
                "n_plates": int(g["plate"].nunique()),
                "total_infected": int(g["n_infected"].sum()),
                "mean_log2fc": float(np.mean(vals)),
                "weighted_mean_log2fc": float(np.average(vals, weights=w)) if np.sum(w) > 0 else float(np.mean(vals)),
                "sd_log2fc": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "span_log2fc": float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compute_gene_spans(well: pd.DataFrame) -> pd.DataFrame:
    gene = summarize_genes(well)
    return gene[["condition_label", "span_log2fc"]].copy()


def choose_plate7_overrides(
    baseline_well: pd.DataFrame,
    baseline_pred_cells: pd.DataFrame,
    global_model: RandomForestClassifier,
    plate1_model: RandomForestClassifier,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline_spans = compute_gene_spans(baseline_well)
    plate7_genes = set(baseline_well.loc[baseline_well["plate"] == 7, "condition_label"])
    targets = baseline_spans.loc[
        (baseline_spans["span_log2fc"] > SPAN_THRESHOLD)
        & baseline_spans["condition_label"].isin(plate7_genes)
        & ~baseline_spans["condition_label"].isin(EXCLUDE_GENES),
        "condition_label",
    ].tolist()

    baseline_lookup = baseline_well.rename(
        columns={
            "expected_fraction": "baseline_expected_fraction",
            "log2fc_observed_over_expected": "baseline_log2fc",
        }
    )[
        ["condition_label", "plate", "well_id", "baseline_expected_fraction", "baseline_log2fc"]
    ]

    modified_pred = baseline_pred_cells.copy()
    decisions = []
    for gene in sorted(targets):
        mask = (baseline_pred_cells["plate"] == 7) & (baseline_pred_cells["condition_label"] == gene)
        if not mask.any():
            continue

        gene_pred = baseline_pred_cells.copy()
        gene_pred_global = baseline_pred_cells.copy()
        gene_pred_plate1 = baseline_pred_cells.copy()

        gene_pred_global.loc[mask, "expected_replication_prob"] = global_model.predict_proba(
            gene_pred_global.loc[mask, FEATURE_COLS].to_numpy(dtype=float)
        )[:, 1]
        gene_pred_global.loc[mask, "model_source"] = "global_consensus"

        gene_pred_plate1.loc[mask, "expected_replication_prob"] = plate1_model.predict_proba(
            gene_pred_plate1.loc[mask, FEATURE_COLS].to_numpy(dtype=float)
        )[:, 1]
        gene_pred_plate1.loc[mask, "model_source"] = "plate_1"

        base_gene = build_well_table(gene_pred).query("condition_label == @gene")
        glob_gene = build_well_table(gene_pred_global).query("condition_label == @gene")
        p1_gene = build_well_table(gene_pred_plate1).query("condition_label == @gene")

        base_span = float(np.max(base_gene["log2fc_observed_over_expected"]) - np.min(base_gene["log2fc_observed_over_expected"]))
        glob_span = float(np.max(glob_gene["log2fc_observed_over_expected"]) - np.min(glob_gene["log2fc_observed_over_expected"]))
        p1_span = float(np.max(p1_gene["log2fc_observed_over_expected"]) - np.min(p1_gene["log2fc_observed_over_expected"]))

        if glob_span <= p1_span:
            chosen = "global_consensus"
            chosen_span = glob_span
            modified_pred.loc[mask, "expected_replication_prob"] = gene_pred_global.loc[mask, "expected_replication_prob"]
            modified_pred.loc[mask, "model_source"] = "global_consensus"
        else:
            chosen = "plate_1"
            chosen_span = p1_span
            modified_pred.loc[mask, "expected_replication_prob"] = gene_pred_plate1.loc[mask, "expected_replication_prob"]
            modified_pred.loc[mask, "model_source"] = "plate_1"

        details = build_well_table(modified_pred.loc[modified_pred["condition_label"] == gene].copy())
        details = details.merge(baseline_lookup, on=["condition_label", "plate", "well_id"], how="left")
        plate7_row = details.loc[details["plate"] == 7].iloc[0]
        decisions.append(
            {
                "condition_label": gene,
                "baseline_span": base_span,
                "global_consensus_span": glob_span,
                "plate1_span": p1_span,
                "chosen_model": chosen,
                "chosen_span": chosen_span,
                "plate7_expected_fraction_after": plate7_row["expected_fraction"],
                "plate7_expected_fraction_before": plate7_row["baseline_expected_fraction"],
                "plate7_log2fc_after": plate7_row["log2fc_observed_over_expected"],
                "plate7_log2fc_before": plate7_row["baseline_log2fc"],
                "plate7_delta_log2fc": plate7_row["log2fc_observed_over_expected"] - plate7_row["baseline_log2fc"],
            }
        )

    return modified_pred, pd.DataFrame(decisions)


def make_plot(well: pd.DataFrame, gene: pd.DataFrame) -> None:
    gene = gene.sort_values(["weighted_mean_log2fc", "condition_label"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(24, 8), dpi=220)
    xpos = np.arange(gene.shape[0])

    for i, row in gene.iterrows():
        label = row["condition_label"]
        sub = well.loc[well["condition_label"] == label].copy()
        color = point_color(label)
        y = sub["log2fc_observed_over_expected"].to_numpy(dtype=float)
        xvals = np.full_like(y, xpos[i], dtype=float) + np.linspace(-0.12, 0.12, len(y))
        nvals = sub["n_infected"].to_numpy(dtype=float)
        low20 = nvals < 20
        low50 = (nvals < 50) & ~low20
        normal = ~low20 & ~low50

        if np.any(normal):
            ax.scatter(xvals[normal], y[normal], s=38, marker="o", color=color, edgecolor="none", alpha=0.92, zorder=3)
        if np.any(low50):
            ax.scatter(xvals[low50], y[low50], s=52, marker="D", color="#8d99ae", edgecolor="black", linewidth=0.7, alpha=0.98, zorder=4)
        if np.any(low20):
            ax.scatter(xvals[low20], y[low20], s=58, marker="D", color="#d00000", edgecolor="black", linewidth=0.8, alpha=0.98, zorder=5)

        ax.vlines(xpos[i], row["mean_log2fc"] - row["sd_log2fc"], row["mean_log2fc"] + row["sd_log2fc"], color=color, linewidth=2.0, alpha=0.9, zorder=2)
        ax.scatter([xpos[i]], [row["mean_log2fc"]], s=50, marker="s", color=color, edgecolor="black", linewidth=0.8, zorder=5)

    ax.axhline(0, color="black", linewidth=1.0, alpha=0.6)
    ax.set_xticks(xpos)
    ax.set_xticklabels(gene["condition_label"], rotation=90, fontsize=8)
    ax.set_ylabel("log2(observed / expected) replication fraction")
    ax.set_title("Replication Probability: Plate-7 Best-Of Rescue Experiment")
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
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#8d99ae", markeredgecolor="black", markersize=7, label="n < 50"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#d00000", markeredgecolor="black", markersize=7, label="n < 20"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_PNG, bbox_inches="tight")
    fig.savefig(OUT_SVG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with h5py.File(H5_MAIN, "r") as h5:
        summary = load_summary_df(h5, SUMMARY_GROUP)
    summary = prepare_summary(summary)
    well_frac = build_well_infected_fraction(summary)
    cells = filter_replication_cells(summary, well_frac)
    per_plate_models, global_model, _non7_model = fit_models(cells)

    if 1 not in per_plate_models:
        raise RuntimeError("Plate 1 model is unavailable.")

    baseline_pred = build_pred_cells(cells, per_plate_models)
    modified_pred, decisions = choose_plate7_overrides(
        baseline_well=build_well_table(baseline_pred),
        baseline_pred_cells=baseline_pred,
        global_model=global_model,
        plate1_model=per_plate_models[1],
    )

    final_well = build_well_table(modified_pred)
    final_gene = summarize_genes(final_well).sort_values(["weighted_mean_log2fc", "condition_label"]).reset_index(drop=True)

    final_well.to_csv(OUT_WELL, index=False)
    final_gene.to_csv(OUT_GENE, index=False)
    decisions.to_csv(OUT_DECISIONS, index=False)
    make_plot(final_well, final_gene)


if __name__ == "__main__":
    main()
