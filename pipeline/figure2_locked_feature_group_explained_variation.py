"""Cross-validated control variation explained by locked feature groups.

Each model uses one coherent feature group, all five accepted measurement draws,
the frozen relationship pool, equal total fitting weight per well, and plate
offsets estimated from the frozen baseline pool. NT/NP wells are assigned to
plate-balanced folds and excluded from both fitting and offset estimation when
predicted. The reported percentage is the reduction in mean squared well-level
log2 residual relative to the held-out plate-baseline-only prediction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r".")
FIG2 = ROOT / "artifacts/figure_2"
REPRO = ROOT / "intermediate/reproducibility"
# The same script can live under Analysis, Final, or final.
# Its branch root is two levels above Code/Main.
OUTPUT_ROOT = Path(__file__).resolve().parents[2]
METHOD = OUTPUT_ROOT / "tables/Locked_Feature_Group_Models"
FIGURE = OUTPUT_ROOT / "figures"
CACHE = METHOD / "Reproduction"
MEMBERSHIP = FIG2 / "tables/Locked_Infection_Relationship_Pool/all_well_membership_flags.csv"
CONFIG = FIG2 / "tables/Locked_Infection_Correction_Model/locked_infection_correction_model.json"
SCREEN = ROOT / "data/screen_analysis_export_final.h5"
SUMMARY_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi_plus_ran"
STEM = "Figure2_locked_feature_group_explained_variation"

sys.path.insert(0, str(REPRO))
sys.path.insert(0, str(ROOT))
import repro_infection_locked as locked  # noqa: E402


GROUPS = {
    "Nuclear size": ["nuclear_area", "nuclear_perimeter"],
    "Nuclear shape": ["nuclear_solidity", "nuclear_extent"],
    "Local crowding\nand density": [
        "nn_distance", "density_k10", "neighbors50", "neighbors100",
        "neighbors200", "relative_crowding", "gaussian20", "gaussian50",
        "gaussian100", "neighbor_fraction",
    ],
    "Well cell count and\nnuclear occupancy": ["well_count", "occupancy"],
}

# Positive orientation means a biologically "higher" state for the group.
# Nearest-neighbor distance is reversed because smaller distances indicate
# denser local context; all other crowding metrics increase with crowding.
ORIENTATIONS = {
    "Nuclear size": np.array([1.0, 1.0]),
    "Nuclear shape": np.array([1.0, 1.0]),
    "Local crowding\nand density": np.array([-1.0] + [1.0] * 9),
    "Well cell count and\nnuclear occupancy": np.array([1.0, 1.0]),
}


def load_or_build_cache():
    cell_path = CACHE / "common_cells.csv.gz"
    array_path = CACHE / "feature_arrays.npz"
    if cell_path.exists() and array_path.exists():
        cells = pd.read_csv(cell_path)
        archive = np.load(array_path)
        return cells, [archive[f"draw{i}"] for i in range(5)]

    import screen_analysis_summary_loader as loader
    with h5py.File(SCREEN, "r") as handle:
        summary = loader.load_summary_df(handle, SUMMARY_GROUP, include_ran=True)
    cohort, cube, _, _ = locked.build_locked_cohort(SCREEN, summary)
    feature_bank, _, _ = locked.build_feature_draws(cohort, cube)
    CACHE.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(cell_path, index=False, compression="gzip")
    np.savez_compressed(array_path, **{f"draw{i}": x for i, x in enumerate(feature_bank)})
    return cohort, feature_bank


def attach_membership(cells):
    membership = pd.read_csv(MEMBERSHIP)
    keep = ["plate", "well_id", "condition_label", "baseline_allowed", "relationship_allowed"]
    frame = cells.drop(columns=["baseline_allowed", "relationship_allowed"], errors="ignore").merge(
        membership[keep], on=["plate", "well_id", "condition_label"],
        how="left", validate="many_to_one",
    )
    for column in ["baseline_allowed", "relationship_allowed"]:
        frame[column] = frame[column].fillna(False).astype(bool)
    return frame


def control_folds(frame):
    controls = frame.loc[
        frame.condition_label.str.lower().isin(["nt", "np"]),
        ["plate", "well_id", "condition_label"],
    ].drop_duplicates().sort_values(["plate", "well_id"])
    controls["fold"] = controls.groupby("plate").cumcount() % 4
    return controls.reset_index(drop=True)


def plate_targets(y, wells, plates, baseline_mask):
    targets = {}
    for plate in sorted(np.unique(plates[baseline_mask])):
        selected = baseline_mask & (plates == plate)
        weights = locked.equal_well_weights(wells[selected])
        targets[int(plate)] = float(np.average(y[selected], weights=weights))
    return targets


def predict_group(frame, feature_bank, indices, folds, c_value, orientation):
    y = frame.infected.to_numpy(int)
    wells = frame.well_id.to_numpy(int)
    plates = frame.plate.to_numpy(int)
    relationship = frame.relationship_allowed.to_numpy(bool)
    baseline = frame.baseline_allowed.to_numpy(bool)
    predictions = np.full(len(frame), np.nan)
    baseline_predictions = np.full(len(frame), np.nan)
    directional_slopes = []

    for fold in sorted(folds.fold.unique()):
        fold_wells = folds.loc[folds.fold.eq(fold), ["plate", "well_id"]]
        key = pd.MultiIndex.from_frame(fold_wells)
        cell_key = pd.MultiIndex.from_arrays([frame.plate, frame.well_id])
        test = cell_key.isin(key)
        train_relationship = relationship & ~test
        train_baseline = baseline & ~test
        targets = plate_targets(y, wells, plates, train_baseline)
        baseline_predictions[test] = np.array([targets[int(p)] for p in plates[test]])

        draw_predictions = []
        for features in feature_bank:
            x = features[:, indices]
            model = locked._fit_model(
                x[train_relationship], y[train_relationship],
                wells[train_relationship], c_value,
            )
            coefficients = model.named_steps["logisticregression"].coef_[0]
            directional_slopes.append(float(np.dot(coefficients, orientation) / len(orientation)))
            scores = locked._scores(model, x)
            offsets = locked._plate_offsets(scores, y, wells, plates, train_baseline)
            draw_predictions.append(
                locked.expit(scores[test] + np.array([offsets[int(p)] for p in plates[test]]))
            )
        predictions[test] = np.mean(draw_predictions, axis=0)
    return predictions, baseline_predictions, float(np.mean(directional_slopes))


def well_residuals(frame, expected, baseline_expected, group):
    data = frame.assign(expected=expected, baseline_expected=baseline_expected)
    data = data.loc[np.isfinite(data.expected) & np.isfinite(data.baseline_expected)]
    rows = []
    for (plate, well_id, condition), well in data.groupby(
        ["plate", "well_id", "condition_label"], sort=True
    ):
        observed = float(well.infected.mean())
        predicted = float(well.expected.mean())
        baseline = float(well.baseline_expected.mean())
        rows.append({
            "group": group.replace("\n", " "), "plate": int(plate),
            "well_id": int(well_id), "condition_label": str(condition),
            "n_cells": len(well), "observed": observed,
            "plate_baseline_expected": baseline, "group_expected": predicted,
            "baseline_log2_residual": float(np.log2(observed / baseline)),
            "group_log2_residual": float(np.log2(observed / predicted)),
        })
    return pd.DataFrame(rows)


def explained_percentage(wells):
    baseline_mse = float(np.mean(np.square(wells.baseline_log2_residual)))
    group_mse = float(np.mean(np.square(wells.group_log2_residual)))
    return 100 * (1 - group_mse / baseline_mse), baseline_mse, group_mse


def clustered_bootstrap(wells, n_boot=5000, seed=20261027):
    rng = np.random.default_rng(seed)
    plates = np.sort(wells.plate.unique())
    values = []
    for _ in range(n_boot):
        selected = rng.choice(plates, size=len(plates), replace=True)
        sample = pd.concat([wells.loc[wells.plate.eq(p)] for p in selected], ignore_index=True)
        values.append(explained_percentage(sample)[0])
    return np.quantile(values, [0.025, 0.975])


def main():
    METHOD.mkdir(parents=True, exist_ok=True)
    FIGURE.mkdir(parents=True, exist_ok=True)
    cells, feature_bank = load_or_build_cache()
    frame = attach_membership(cells)
    folds = control_folds(frame)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    feature_index = {name: i for i, name in enumerate(locked.FEATURES)}
    folds.to_csv(METHOD / (STEM + "_fold_assignment.csv"), index=False)

    all_wells = []
    rows = []
    for order, (group, names) in enumerate(GROUPS.items()):
        indices = [feature_index[name] for name in names]
        predicted, baseline_predicted, directional_slope = predict_group(
            frame, feature_bank, indices, folds, float(config["C"]), ORIENTATIONS[group]
        )
        wells = well_residuals(frame, predicted, baseline_predicted, group)
        value, baseline_mse, group_mse = explained_percentage(wells)
        low, high = clustered_bootstrap(wells, seed=20261027 + order)
        all_wells.append(wells)
        rows.append({
            "group": group.replace("\n", " "), "order": order,
            "n_features": len(names), "features": ";".join(names),
            "n_control_wells": len(wells), "baseline_mse": baseline_mse,
            "group_mse": group_mse, "explained_variation_percent": value,
            "directional_log_odds_slope": directional_slope,
            "direction": "positive" if directional_slope >= 0 else "negative",
            "cluster_bootstrap_ci95_low": float(low),
            "cluster_bootstrap_ci95_high": float(high),
        })

    summary = pd.DataFrame(rows).sort_values("order")
    well_table = pd.concat(all_wells, ignore_index=True)
    summary.to_csv(METHOD / (STEM + "_summary.csv"), index=False)
    well_table.to_csv(METHOD / (STEM + "_held_out_control_wells.csv"), index=False)

    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42,
                         "font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.1, 4.1))
    y = np.arange(len(summary))
    values = summary.explained_variation_percent.to_numpy()
    directions = summary.direction.to_numpy()
    colors = np.where(directions == "positive", "#b86679", "#9bbad0")
    ax.barh(y, values, color=colors, edgecolor="#222222", linewidth=0.9)
    ax.axvline(0, color="#222222", linewidth=0.9)
    ax.set_yticks(y, list(GROUPS.keys()))
    ax.invert_yaxis()
    ax.set_xlabel("Explained variation beyond plate baseline (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.18, zorder=0)
    span = max(5, np.nanmax(np.abs(values)) * 0.04)
    for yy, value in zip(y, values):
        ha = "left" if value >= 0 else "right"
        ax.text(value + (span if value >= 0 else -span), yy, f"{value:.1f}%",
                va="center", ha=ha, fontsize=9)
    ax.margins(x=0.14, y=0.12)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#b86679", edgecolor="#222222",
                      linewidth=0.8, label="positive association"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#9bbad0", edgecolor="#222222",
                      linewidth=0.8, label="negative association"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower right",
              bbox_to_anchor=(1.0, 1.01), ncol=2, borderaxespad=0)
    fig.tight_layout(pad=1.1)
    fig.savefig(FIGURE / (STEM + ".png"), dpi=350, facecolor="white")
    fig.savefig(FIGURE / (STEM + ".svg"), facecolor="white")
    plt.close(fig)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(FIGURE / (STEM + ".png"))


if __name__ == "__main__":
    main()
