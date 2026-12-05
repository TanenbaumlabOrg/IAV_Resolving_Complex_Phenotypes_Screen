"""Generate analysis variants of Figure 2E with the locked infection model.

The correction uses the locked 107-well relationship pool, while per-plate
offsets use only the frozen 91-well baseline pool. The adjacent feature map is
referenced to the original 63-well seed auxiliary pool, excluding NT/NP and
relationship-extension wells.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["font.family"] = "sans-serif"

ROOT = Path(r".")
SOURCE = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Locked_Infection_Correction_Model/Reproduction"
)
FIG2 = ROOT / "artifacts/figure_2"
MEMBERSHIP = FIG2 / "tables/Locked_Infection_Relationship_Pool/all_well_membership_flags.csv"
LOCKED_MODEL = FIG2 / "tables/Locked_Infection_Correction_Model/locked_infection_correction_model.json"
FIGURE_DIR = FIG2 / "figures"
METHOD_DIR = FIG2 / "tables/Figure2E_Locked_Model_Shifts"

GENES = ["SSB", "PHLDA2", "MDM2", "ANGPTL4"]
SELECTED_WELLS = [
    ("THEMIS2", 5),
    ("CRKL", 1),
    ("MDM2", 8),
    ("MYH10", 8),
]
SELECTED_GENES = [condition_label for condition_label, _ in SELECTED_WELLS]
FEATURES = [
    "nuclear_area", "nuclear_perimeter", "nuclear_solidity", "nuclear_extent",
    "nn_distance", "density_k10", "neighbors50", "neighbors100", "neighbors200",
    "relative_crowding", "gaussian20", "gaussian50", "gaussian100",
    "neighbor_fraction", "well_count", "occupancy",
]
HEATMAP_FEATURES = [("nuclear_area", "Nuclear\nsize"), ("occupancy", "Well-relative\ndensity")]
EPS = 1e-8


def equal_well_weights(wells: np.ndarray) -> np.ndarray:
    """Give every training well equal total weight regardless of cell count."""
    _, inverse, counts = np.unique(wells, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return weights / weights.mean()


def fit_model(x: np.ndarray, y: np.ndarray, wells: np.ndarray, c_value: float):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, penalty="l2", max_iter=4000, random_state=20261023),
    )
    model.fit(x, y, logisticregression__sample_weight=equal_well_weights(wells))
    return model


def model_score(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=float)
    probability = np.clip(model.predict_proba(x)[:, 1], EPS, 1 - EPS)
    return logit(probability)


def solve_plate_offsets(scores, y, wells, plates, baseline_mask) -> dict[int, float]:
    """Calibrate each plate only to frozen baseline wells."""
    offsets = {}
    for plate in sorted(np.unique(plates[baseline_mask])):
        selected = baseline_mask & (plates == plate)
        weights = equal_well_weights(wells[selected])
        target = float(np.average(y[selected], weights=weights))
        offsets[int(plate)] = float(brentq(
            lambda shift: np.average(expit(scores[selected] + shift), weights=weights) - target,
            -60, 60, xtol=1e-10,
        ))
    return offsets


def fit_locked_predictions(data: pd.DataFrame, feature_bank: list[np.ndarray], c_value: float) -> np.ndarray:
    """Fit each measurement draw separately and average final probabilities."""
    y = data.infected.to_numpy(int)
    wells = data.well_id.to_numpy(int)
    plates = data.plate.to_numpy(int)
    relationship = data.relationship_allowed.to_numpy(bool)
    baseline = data.baseline_allowed.to_numpy(bool)
    draw_predictions = []
    for x in feature_bank:
        model = fit_model(x[relationship], y[relationship], wells[relationship], c_value)
        scores = model_score(model, x)
        offsets = solve_plate_offsets(scores, y, wells, plates, baseline)
        shifted = scores + np.array([offsets[int(plate)] for plate in plates])
        draw_predictions.append(expit(shifted))
    return np.mean(draw_predictions, axis=0)


def summarize_wells(data: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    frame = data.assign(expected_cell=prediction)
    baseline_wells = []
    for (plate, well_id), well in frame.loc[frame.baseline_allowed].groupby(["plate", "well_id"]):
        baseline_wells.append({"plate": int(plate), "well_id": int(well_id), "fraction": float(well.infected.mean())})
    baseline_by_plate = pd.DataFrame(baseline_wells).groupby("plate").fraction.mean().to_dict()
    rows = []
    for (plate, well_id), well in frame.groupby(["plate", "well_id"], sort=False):
        n_cells = len(well)
        n_infected = int(well.infected.sum())
        observed = (n_infected + 0.5) / (n_cells + 1.0)
        corrected_expected = float(well.expected_cell.mean())
        raw_expected = float(baseline_by_plate[int(plate)])
        raw_effect = float(np.log2(observed / raw_expected))
        corrected_effect = float(np.log2(observed / corrected_expected))
        rows.append({
            "plate": int(plate), "well_id": int(well_id),
            "condition_label": str(well.condition_label.iloc[0]),
            "n_cells": n_cells, "n_infected": n_infected, "observed": observed,
            "raw_expected_plate_baseline": raw_expected, "corrected_expected": corrected_expected,
            "raw_log2_effect": raw_effect, "corrected_log2_effect": corrected_effect,
            "shift_toward_zero": abs(raw_effect) - abs(corrected_effect),
            "signed_correction": corrected_effect - raw_effect,
        })
    return pd.DataFrame(rows)


def robust_scale(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    center = float(np.nanmedian(values))
    scale = float(1.4826 * np.nanmedian(np.abs(values - center)))
    if not np.isfinite(scale) or scale < 1e-9:
        scale = float(np.nanstd(values, ddof=1))
    if not np.isfinite(scale) or scale < 1e-9:
        scale = 1.0
    return center, scale


def seed_referenced_feature_z(data: pd.DataFrame, feature_bank: list[np.ndarray]) -> pd.DataFrame:
    """Create plate-matched robust z scores against seed auxiliary wells only."""
    mean_features = np.mean(feature_bank, axis=0)
    feature_indices = {name: FEATURES.index(name) for name, _ in HEATMAP_FEATURES}
    frame = data[["plate", "well_id", "condition_label", "baseline_allowed"]].copy()
    for name in feature_indices:
        frame[name] = mean_features[:, feature_indices[name]]
    rows = []
    for (plate, well_id), well in frame.groupby(["plate", "well_id"], sort=False):
        row = {"plate": int(plate), "well_id": int(well_id), "condition_label": str(well.condition_label.iloc[0])}
        for name in feature_indices:
            row[name] = float(np.nanmedian(well[name]))
        rows.append(row)
    wells = pd.DataFrame(rows)
    membership = data[["plate", "well_id", "condition_label", "baseline_allowed"]].drop_duplicates()
    wells = wells.merge(membership, on=["plate", "well_id", "condition_label"], how="left", validate="one_to_one")
    seed = wells.baseline_allowed & ~wells.condition_label.str.lower().isin(["nt", "np"])
    if int(seed.sum()) != 63:
        raise RuntimeError(f"Expected 63 seed auxiliary wells, found {int(seed.sum())}")
    for name in feature_indices:
        wells[name + "_seed_robust_z"] = np.nan
        for plate in sorted(wells.plate.unique()):
            reference = wells.loc[seed & wells.plate.eq(plate), name].to_numpy(float)
            center, scale = robust_scale(reference)
            selected = wells.plate.eq(plate)
            wells.loc[selected, name + "_seed_robust_z"] = (wells.loc[selected, name] - center) / scale
    return wells


def pooled_gene_rows(anchor_wells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    z_columns = [name + "_seed_robust_z" for name, _ in HEATMAP_FEATURES]
    for gene in GENES:
        group = anchor_wells.loc[anchor_wells.condition_label.eq(gene)]
        row = {
            "row_label": gene, "condition_label": gene, "plate": np.nan, "well_id": np.nan,
            "n_cells": int(group.n_cells.sum()), "n_infected": int(group.n_infected.sum()),
            "raw_log2_effect": float(group.raw_log2_effect.mean()),
            "corrected_log2_effect": float(group.corrected_log2_effect.mean()),
            "shift_toward_zero": float(group.shift_toward_zero.mean()),
        }
        for column in z_columns:
            row[column] = float(group[column].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def mean_replicate_rows(wells: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    """Average eligible replicate-well summaries with equal weight per replicate."""
    rows = []
    z_columns = [name + "_seed_robust_z" for name, _ in HEATMAP_FEATURES]
    for gene in genes:
        group = wells.loc[wells.condition_label.eq(gene)]
        if group.empty:
            raise RuntimeError(f"No eligible wells found for {gene}")
        row = {
            "row_label": f"{gene}  (n = {len(group)})",
            "condition_label": gene,
            "plate": np.nan,
            "well_id": np.nan,
            "n_replicates": int(len(group)),
            "n_cells": int(group.n_cells.sum()),
            "n_infected": int(group.n_infected.sum()),
            "raw_log2_effect": float(group.raw_log2_effect.mean()),
            "corrected_log2_effect": float(group.corrected_log2_effect.mean()),
            "shift_toward_zero": float(group.shift_toward_zero.mean()),
        }
        for column in z_columns:
            row[column] = float(group[column].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def select_one_replicate_per_gene(anchor_wells: pd.DataFrame, largest: bool) -> pd.DataFrame:
    """Select one extreme replicate per gene while preserving the manuscript order."""
    selected = []
    for gene in GENES:
        group = anchor_wells.loc[anchor_wells.condition_label.eq(gene)]
        index = group.shift_toward_zero.idxmax() if largest else group.shift_toward_zero.idxmin()
        selected.append(anchor_wells.loc[index])
    return pd.DataFrame(selected).reset_index(drop=True)


def plot_variant(rows: pd.DataFrame, stem: str, title: str) -> None:
    n_rows = len(rows)
    fig, (ax, heat_ax) = plt.subplots(1, 2, figsize=(9.4, 4.35), gridspec_kw={"width_ratios": [2.4, 1.0]})
    y_positions = np.arange(n_rows)[::-1]
    all_effects = np.r_[rows.raw_log2_effect.to_numpy(), rows.corrected_log2_effect.to_numpy()]
    extent = max(0.75, float(np.nanmax(np.abs(all_effects))) + 0.12)
    ax.axvline(0, color="#111827", lw=1.0, alpha=0.8, zorder=1)
    for threshold in (-0.5, 0.5):
        ax.axvline(threshold, color="#991b1b", lw=0.9, ls="--", alpha=0.65, zorder=1)
    for y, row in zip(y_positions, rows.itertuples(index=False)):
        raw, corrected = float(row.raw_log2_effect), float(row.corrected_log2_effect)
        ax.annotate("", xy=(corrected, y), xytext=(raw, y), arrowprops={
            "arrowstyle": "-|>", "color": "#64748b", "lw": 1.8, "alpha": 0.82,
            "shrinkA": 7, "shrinkB": 7, "mutation_scale": 12,
        }, zorder=2)
        ax.scatter(raw, y, s=88, marker="o", facecolor="#bb6677", edgecolor="#111827", linewidth=0.75, zorder=4)
        ax.scatter(corrected, y, s=94, marker="s", facecolor="#90b4c8", edgecolor="#111827", linewidth=0.8, zorder=5)
    ax.set_yticks(y_positions, rows.row_label)
    ax.tick_params(axis="y", length=0, pad=7, labelsize=9.5)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-0.65, n_rows - 0.35)
    ax.set_xlabel("vRNP entry probability effect, log2(observed / expected)")
    ax.set_title(title, fontsize=11.5, pad=10)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.55, alpha=0.7)

    z_columns = [name + "_seed_robust_z" for name, _ in HEATMAP_FEATURES]
    matrix = rows[z_columns].to_numpy(float)
    image = heat_ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-4, vcenter=0, vmax=4), aspect="auto", zorder=1)
    for r in range(n_rows):
        for c in range(len(z_columns)):
            heat_ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=1.25, zorder=3))
    heat_ax.set_yticks([])
    heat_ax.set_xticks(np.arange(len(z_columns)), [label for _, label in HEATMAP_FEATURES])
    heat_ax.tick_params(axis="x", length=0, labelsize=8.4)
    heat_ax.set_title("State relative to seed pool", fontsize=11.0, pad=10)
    heat_ax.spines[:].set_visible(False)
    colorbar = fig.colorbar(image, ax=heat_ax, fraction=0.08, pad=0.06)
    colorbar.set_ticks([-4, -2, 0, 2, 4])
    colorbar.set_label("Plate-matched robust z", fontsize=8.2)
    colorbar.ax.tick_params(labelsize=7.7)

    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#bb6677", markeredgecolor="#111827", markersize=7.5, label="raw effect"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#90b4c8", markeredgecolor="#111827", markersize=7.5, label="corrected effect"),
        Line2D([0], [0], color="#64748b", lw=1.8, label="correction shift"),
        Line2D([0], [0], color="#991b1b", lw=0.9, ls="--", label="robust-effect threshold"),
    ]
    fig.legend(
        legend,
        [x.get_label() for x in legend],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8.1,
        bbox_to_anchor=(0.5, 0.025),
    )
    fig.subplots_adjust(left=0.15, right=0.96, top=0.86, bottom=0.20, wspace=0.38)
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_shift_component(rows: pd.DataFrame, stem: str) -> None:
    """Export the shift half as a standalone Illustrator-friendly panel."""
    fig, ax = plt.subplots(figsize=(6.8, 4.15))
    y_positions = np.arange(len(rows))[::-1]
    effects = np.r_[rows.raw_log2_effect.to_numpy(), rows.corrected_log2_effect.to_numpy()]
    extent = max(0.75, float(np.nanmax(np.abs(effects))) + 0.12)
    ax.axvline(0, color="#111827", lw=1.0, alpha=0.8, zorder=1)
    for threshold in (-0.5, 0.5):
        ax.axvline(threshold, color="#991b1b", lw=0.9, ls="--", alpha=0.65, zorder=1)
    for y, row in zip(y_positions, rows.itertuples(index=False)):
        raw, corrected = float(row.raw_log2_effect), float(row.corrected_log2_effect)
        ax.annotate("", xy=(corrected, y), xytext=(raw, y), arrowprops={
            "arrowstyle": "-|>", "color": "#64748b", "lw": 1.8, "alpha": 0.82,
            "shrinkA": 7, "shrinkB": 7, "mutation_scale": 12,
        }, zorder=2)
        ax.scatter(raw, y, s=88, marker="o", facecolor="#bb6677", edgecolor="#111827", linewidth=0.75, zorder=4)
        ax.scatter(corrected, y, s=94, marker="s", facecolor="#90b4c8", edgecolor="#111827", linewidth=0.8, zorder=5)
    ax.set_yticks(y_positions, rows.row_label)
    ax.tick_params(axis="y", length=0, pad=7, labelsize=9.5)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_xlabel("vRNP entry probability effect, log2(observed / expected)")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.55, alpha=0.7)
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#bb6677", markeredgecolor="#111827", markersize=7.5, label="raw effect"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#90b4c8", markeredgecolor="#111827", markersize=7.5, label="corrected effect"),
        Line2D([0], [0], color="#64748b", lw=1.8, label="correction shift"),
        Line2D([0], [0], color="#991b1b", lw=0.9, ls="--", label="robust-effect threshold"),
    ]
    fig.legend(legend, [item.get_label() for item in legend], loc="lower center", ncol=4, frameon=False, fontsize=7.6)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.97, bottom=0.22)
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_component(rows: pd.DataFrame, stem: str) -> None:
    """Export the seed-referenced feature map as a standalone panel."""
    columns = [name + "_seed_robust_z" for name, _ in HEATMAP_FEATURES]
    matrix = rows[columns].to_numpy(float)
    fig, ax = plt.subplots(figsize=(3.45, 4.15))
    image = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-4, vcenter=0, vmax=4), aspect="auto")
    for r in range(len(rows)):
        for c in range(len(columns)):
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=1.25, zorder=3))
    ax.set_yticks(np.arange(len(rows)), rows.row_label)
    ax.set_xticks(np.arange(len(columns)), [label for _, label in HEATMAP_FEATURES])
    ax.tick_params(length=0, labelsize=8.5)
    ax.set_title("State relative to seed pool", fontsize=11.0, pad=10)
    ax.spines[:].set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.08, pad=0.06)
    colorbar.set_ticks([-4, -2, 0, 2, 4])
    colorbar.set_label("Plate-matched robust z", fontsize=8.2)
    colorbar.ax.tick_params(labelsize=7.7)
    fig.subplots_adjust(left=0.32, right=0.87, top=0.88, bottom=0.16)
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    METHOD_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads(LOCKED_MODEL.read_text())
    if config["model_family"] != "logistic_regression" or float(config["C"]) != 0.01:
        raise RuntimeError("Locked model specification does not match the expected L2 logistic C=0.01 model")
    data = pd.read_csv(SOURCE / "common_cells.csv.gz")
    membership = pd.read_csv(MEMBERSHIP)
    data = data.merge(membership, on=["plate", "well_id", "condition_label"], how="left", validate="many_to_one")
    for column in ["baseline_allowed", "relationship_allowed"]:
        data[column] = data[column].fillna(False).astype(bool)
    with np.load(SOURCE / "feature_arrays.npz") as bank:
        feature_bank = [np.asarray(bank[f"draw{i}"][:, : len(FEATURES)], dtype=float) for i in range(5)]
    if any(not np.isfinite(x).all() for x in feature_bank):
        raise RuntimeError("Feature bank contains non-finite values")
    prediction = fit_locked_predictions(data, feature_bank, float(config["C"]))
    well_summary = summarize_wells(data, prediction)
    feature_z = seed_referenced_feature_z(data, feature_bank)
    all_wells = well_summary.merge(
        feature_z, on=["plate", "well_id", "condition_label"], how="left", validate="one_to_one")
    anchor_wells = all_wells.loc[all_wells.condition_label.isin(GENES)].copy()
    if len(anchor_wells) != 8:
        raise RuntimeError(f"Expected eight anchor wells, found {len(anchor_wells)}")
    anchor_wells["row_label"] = anchor_wells.apply(
        lambda row: f"{row.condition_label}  P{int(row.plate)} · W{int(row.well_id)}", axis=1)
    anchor_wells = anchor_wells.sort_values(["condition_label", "plate"]).reset_index(drop=True)
    pooled = pooled_gene_rows(anchor_wells)
    largest = select_one_replicate_per_gene(anchor_wells, largest=True)
    smallest = select_one_replicate_per_gene(anchor_wells, largest=False)
    selected_rows = []
    for condition_label, plate in SELECTED_WELLS:
        match = all_wells.loc[
            all_wells.condition_label.eq(condition_label) & all_wells.plate.eq(plate)
        ]
        if len(match) != 1:
            raise RuntimeError(f"Expected one well for {condition_label} on plate {plate}, found {len(match)}")
        selected_rows.append(match.iloc[0])
    selected = pd.DataFrame(selected_rows).reset_index(drop=True)
    selected["row_label"] = selected.apply(
        lambda row: f"{row.condition_label}  P{int(row.plate)} · W{int(row.well_id)}", axis=1)
    selected_means = mean_replicate_rows(all_wells, SELECTED_GENES)

    audit_columns = [
        "condition_label", "plate", "well_id", "n_cells", "n_infected", "observed",
        "raw_expected_plate_baseline", "corrected_expected", "raw_log2_effect",
        "corrected_log2_effect", "shift_toward_zero", "signed_correction",
        "nuclear_area", "nuclear_area_seed_robust_z", "occupancy", "occupancy_seed_robust_z",
    ]
    anchor_wells[audit_columns].to_csv(METHOD_DIR / "all_eight_anchor_well_shifts.csv", index=False)
    pooled.to_csv(METHOD_DIR / "pooled_equal_replicate_gene_shifts.csv", index=False)
    largest.to_csv(METHOD_DIR / "four_largest_shifts_toward_zero.csv", index=False)
    smallest.to_csv(METHOD_DIR / "four_smallest_shifts_toward_zero.csv", index=False)
    selected.to_csv(METHOD_DIR / "selected_replacement_wells.csv", index=False)
    selected_means.to_csv(METHOD_DIR / "selected_replacement_genes_mean_replicates.csv", index=False)
    feature_z.to_csv(METHOD_DIR / "all_well_seed_auxiliary_referenced_feature_z.csv", index=False)
    (METHOD_DIR / "analysis_specification.json").write_text(json.dumps({
        "correction_model": config,
        "heatmap_reference": "63 original seed auxiliary wells; NT/NP and relationship extensions excluded",
        "well_ranking": "abs(raw effect) - abs(corrected effect)",
        "pooled_display": "equal-replicate arithmetic mean of well-level log2 effects and feature z scores",
        "raw_reference": "equal-well mean infection fraction among frozen baseline wells on the same plate",
        "corrected_reference": "mean cell-level expected probability from the five-draw locked model ensemble",
    }, indent=2))
    plot_variant(pooled, "Figure2E_locked_shift_pooled", "Mean effect across replicate wells")
    plot_variant(largest, "Figure2E_locked_shift_replicates_largest_to_zero", "Largest shift replicate for each gene")
    plot_variant(smallest, "Figure2E_locked_shift_replicates_smallest_to_zero", "Smallest shift replicate for each gene")
    plot_variant(selected, "Figure2E_selected_replacement_wells_combined", "Selected individual replicate examples")
    plot_shift_component(selected, "Figure2E_selected_replacement_wells_shift")
    plot_heatmap_component(selected, "Figure2E_selected_replacement_wells_heatmap")
    plot_variant(selected_means, "Figure2E_selected_replacement_genes_mean_replicates_combined", "Mean effect across available replicate wells")
    plot_shift_component(selected_means, "Figure2E_selected_replacement_genes_mean_replicates_shift")
    plot_heatmap_component(selected_means, "Figure2E_selected_replacement_genes_mean_replicates_heatmap")
    print(anchor_wells[audit_columns].sort_values("shift_toward_zero", ascending=False).to_string(index=False))
    print(f"Wrote figures to {FIGURE_DIR}")
    print(f"Wrote audit tables to {METHOD_DIR}")


if __name__ == "__main__":
    main()
