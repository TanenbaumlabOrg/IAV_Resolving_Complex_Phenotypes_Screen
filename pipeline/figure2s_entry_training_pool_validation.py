"""Validate perturbation-derived wells in the vRNP-entry correction pool.

Three increasingly broad relationship-training pools are compared with the
locked five-draw L2-logistic model and identical blocked folds:

1. retained NT/NP wells only;
2. the frozen 91-well seed/baseline pool;
3. the frozen 107-well relationship pool.

The first panel tests held-out NT/NP wells. The second measures how much of the
screen's central well-level feature range each pool covers. The third measures
variation in the shared covariate response over the 12 blocked refits. Frozen
pool membership is not reselected inside each fold, so this is an internal
modeling diagnostic rather than external validation of pool selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(r".")
CACHE = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Locked_Infection_Correction_Model/Reproduction"
)
FOLDS = ROOT / "intermediate/reproducibility/design/entry_pool_validation"
MEMBERSHIP = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Locked_Infection_Relationship_Pool/all_well_membership_flags.csv"
)
CONFIG = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Locked_Infection_Correction_Model/locked_infection_correction_model.json"
)
FIGURE_DIR = ROOT / "artifacts/figure_2/figures/supplementary"
METHOD_DIR = (
    ROOT
    / "artifacts/figure_2/tables/supplementary"
    / "Entry_Training_Pool_Validation"
)
STEM = "Figure2S_entry_training_pool_validation"

FEATURES = [
    "nuclear_area", "nuclear_perimeter", "nuclear_solidity", "nuclear_extent",
    "nn_distance", "density_k10", "neighbors50", "neighbors100", "neighbors200",
    "relative_crowding", "gaussian20", "gaussian50", "gaussian100",
    "neighbor_fraction", "well_count", "occupancy",
]
FEATURE_GROUPS = {
    "nuclear_area": "Nuclear morphology",
    "nuclear_perimeter": "Nuclear morphology",
    "nuclear_solidity": "Nuclear morphology",
    "nuclear_extent": "Nuclear morphology",
    "nn_distance": "Local cell context",
    "density_k10": "Local cell context",
    "neighbors50": "Local cell context",
    "neighbors100": "Local cell context",
    "neighbors200": "Local cell context",
    "relative_crowding": "Local cell context",
    "gaussian20": "Local cell context",
    "gaussian50": "Local cell context",
    "gaussian100": "Local cell context",
    "neighbor_fraction": "Local cell context",
    "well_count": "Well density",
    "occupancy": "Well density",
}
POOL_ORDER = ["controls_only", "seed_pool", "final_pool"]
POOL_LABELS = {
    "controls_only": "NT/NP only\n(28 wells)",
    "seed_pool": "Seed pool\n(91 wells)",
    "final_pool": "Final pool\n(107 wells)",
}
POOL_COLORS = {
    "controls_only": "#9aa9b8",
    "seed_pool": "#d99a5f",
    "final_pool": "#2f8f83",
}
INK = "#172033"
MUTED = "#697386"
GRID = "#d9dee7"
N_DRAWS = 5
N_REPEATS = 3
N_FOLDS = 4
EPS = 1e-8


def equal_well_weights(wells: np.ndarray) -> np.ndarray:
    """Give every training well equal total weight regardless of cell count."""
    _, inverse, counts = np.unique(wells, return_inverse=True, return_counts=True)
    weight = 1.0 / counts[inverse]
    return weight / weight.mean()


def fit_model(x: np.ndarray, y: np.ndarray, wells: np.ndarray, c_value: float):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, penalty="l2", max_iter=4000, random_state=20261023),
    )
    model.fit(x, y, logisticregression__sample_weight=equal_well_weights(wells))
    return model


def solve_offsets(
    scores: np.ndarray,
    y: np.ndarray,
    wells: np.ndarray,
    plates: np.ndarray,
    baseline_mask: np.ndarray,
) -> dict[int, float]:
    """Calibrate one training-only intercept per represented plate."""
    offsets: dict[int, float] = {}
    for plate in sorted(np.unique(plates[baseline_mask])):
        selected = baseline_mask & (plates == plate)
        weight = equal_well_weights(wells[selected])
        target = float(np.average(y[selected], weights=weight))
        offsets[int(plate)] = float(
            brentq(
                lambda shift: np.average(expit(scores[selected] + shift), weights=weight) - target,
                -60,
                60,
                xtol=1e-10,
            )
        )
    return offsets


def well_means(values: np.ndarray, codes: np.ndarray, n_wells: int) -> np.ndarray:
    return np.bincount(codes, weights=values, minlength=n_wells) / np.bincount(
        codes, minlength=n_wells
    )


def load_inputs():
    data = pd.read_csv(CACHE / "common_cells.csv.gz")
    membership = pd.read_csv(MEMBERSHIP)
    data = data.merge(
        membership,
        on=["plate", "well_id", "condition_label"],
        how="left",
        validate="many_to_one",
    )
    for column in ["baseline_allowed", "relationship_allowed"]:
        data[column] = data[column].fillna(False).astype(bool)
    data["condition_key"] = data.condition_label.astype(str).str.lower()
    data["retained_control"] = data.baseline_allowed & data.condition_key.isin(["nt", "np"])
    with np.load(CACHE / "feature_arrays.npz") as bank:
        feature_bank = [np.asarray(bank[f"draw{i}"][:, : len(FEATURES)], dtype=float) for i in range(N_DRAWS)]
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config["features"] != FEATURES or float(config["C"]) != 0.01:
        raise RuntimeError("The frozen model specification differs from this validation script")
    return data, feature_bank, float(config["C"])


def cross_validate(data: pd.DataFrame, feature_bank: list[np.ndarray], c_value: float):
    """Run common blocked folds and retain held-out controls and response curves."""
    y = data.infected.to_numpy(int)
    wells = data.well_id.to_numpy(int)
    plates = data.plate.to_numpy(int)
    control = data.retained_control.to_numpy(bool)
    seed = data.baseline_allowed.to_numpy(bool)
    final = data.relationship_allowed.to_numpy(bool)
    pool_masks = {"controls_only": control, "seed_pool": seed, "final_pool": final}
    baseline_masks = {"controls_only": control, "seed_pool": seed, "final_pool": seed}

    key_frame = data[["plate", "well_id", "condition_label"]]
    well_codes, well_index = pd.factorize(pd.MultiIndex.from_frame(key_frame[["plate", "well_id"]]))
    well_lookup = key_frame.groupby(well_codes, sort=True).first().reset_index(drop=True)
    n_wells = len(well_lookup)
    control_rows: list[dict[str, object]] = []
    response_rows: list[dict[str, object]] = []
    coefficient_rows: list[dict[str, object]] = []

    for repeat in range(N_REPEATS):
        manifest = pd.read_csv(FOLDS / f"fold_manifest_repeat{repeat}.csv")
        aligned = key_frame[["plate", "well_id"]].merge(
            manifest[["plate", "well_id", "fold"]],
            on=["plate", "well_id"],
            how="left",
            validate="many_to_one",
        )
        if aligned.fold.isna().any():
            raise RuntimeError(f"Fold manifest {repeat} does not cover the locked cohort")
        fold_values = aligned.fold.to_numpy(int)
        for fold in range(N_FOLDS):
            test = fold_values == fold
            for pool in POOL_ORDER:
                relationship_train = pool_masks[pool] & ~test
                baseline_train = baseline_masks[pool] & ~test
                represented_plates = np.unique(plates[baseline_train])
                evaluate = test & control & np.isin(plates, represented_plates)
                draw_predictions: list[np.ndarray] = []
                draw_responses: list[np.ndarray] = []
                for draw, x in enumerate(feature_bank):
                    model = fit_model(x[relationship_train], y[relationship_train], wells[relationship_train], c_value)
                    scores = np.asarray(model.decision_function(x), dtype=float)
                    offsets = solve_offsets(scores, y, wells, plates, baseline_train)
                    draw_predictions.append(
                        expit(scores[evaluate] + np.array([offsets[int(p)] for p in plates[evaluate]]))
                    )

                    # Center the shared response before comparing refits so that
                    # plate-specific intercepts cannot masquerade as instability.
                    mean_score = well_means(scores, well_codes, n_wells)
                    draw_responses.append(expit(mean_score - np.median(mean_score)))
                    coefficients = model.named_steps["logisticregression"].coef_.ravel()
                    for feature, coefficient in zip(FEATURES, coefficients):
                        coefficient_rows.append(
                            {
                                "pool": pool,
                                "repeat": repeat,
                                "fold": fold,
                                "draw": draw,
                                "feature": feature,
                                "coefficient": float(coefficient),
                            }
                        )

                ensemble_prediction = np.mean(draw_predictions, axis=0)
                ensemble_response = np.mean(draw_responses, axis=0)
                for code, row in well_lookup.iterrows():
                    response_rows.append(
                        {
                            "pool": pool,
                            "repeat": repeat,
                            "fold": fold,
                            "plate": int(row.plate),
                            "well_id": int(row.well_id),
                            "condition_label": str(row.condition_label),
                            "centered_expected_probability": float(ensemble_response[code]),
                        }
                    )

                eval_frame = data.loc[evaluate, ["plate", "well_id", "condition_label", "infected"]].copy()
                eval_frame["expected"] = ensemble_prediction
                for (plate, well_id), group in eval_frame.groupby(["plate", "well_id"], sort=True):
                    n = len(group)
                    k = int(group.infected.sum())
                    observed = (k + 0.5) / (n + 1.0)
                    expected = float(group.expected.mean())
                    control_rows.append(
                        {
                            "pool": pool,
                            "repeat": repeat,
                            "fold": fold,
                            "plate": int(plate),
                            "well_id": int(well_id),
                            "condition_label": str(group.condition_label.iloc[0]),
                            "n_cells": int(n),
                            "observed": observed,
                            "expected": expected,
                            "log2_effect": float(np.log2(observed / expected)),
                            "absolute_log2_effect": float(abs(np.log2(observed / expected))),
                        }
                    )
    return (
        pd.DataFrame(control_rows),
        pd.DataFrame(response_rows),
        pd.DataFrame(coefficient_rows),
    )


def feature_coverage(data: pd.DataFrame, feature_bank: list[np.ndarray]) -> pd.DataFrame:
    """Measure overlap with the screen's central 90% well-level feature range."""
    x = np.mean(np.stack(feature_bank, axis=0), axis=0)
    keys = pd.MultiIndex.from_frame(data[["plate", "well_id"]])
    codes, unique_keys = pd.factorize(keys)
    well_rows = []
    for code, (plate, well_id) in enumerate(unique_keys):
        idx = codes == code
        row = {"plate": int(plate), "well_id": int(well_id)}
        row.update({feature: float(np.median(x[idx, j])) for j, feature in enumerate(FEATURES)})
        well_rows.append(row)
    wells = pd.DataFrame(well_rows).merge(
        data[["plate", "well_id", "baseline_allowed", "relationship_allowed", "retained_control"]]
        .drop_duplicates(["plate", "well_id"]),
        on=["plate", "well_id"],
        how="left",
        validate="one_to_one",
    )
    masks = {
        "controls_only": wells.retained_control,
        "seed_pool": wells.baseline_allowed,
        "final_pool": wells.relationship_allowed,
    }
    rows = []
    for feature in FEATURES:
        screen_low, screen_high = np.quantile(wells[feature], [0.05, 0.95])
        denominator = screen_high - screen_low
        for pool in POOL_ORDER:
            pool_low, pool_high = np.quantile(wells.loc[masks[pool], feature], [0.05, 0.95])
            overlap = max(0.0, min(screen_high, pool_high) - max(screen_low, pool_low))
            if denominator <= np.finfo(float).eps:
                coverage = np.nan
                coverage_status = "invariant_screen_range"
            else:
                coverage = float(np.clip(overlap / denominator, 0, 1))
                coverage_status = "defined"
            rows.append(
                {
                    "pool": pool,
                    "feature": feature,
                    "feature_group": FEATURE_GROUPS[feature],
                    "screen_q05": screen_low,
                    "screen_q95": screen_high,
                    "pool_q05": pool_low,
                    "pool_q95": pool_high,
                    "central_range_coverage": coverage,
                    "coverage_status": coverage_status,
                }
            )
    return pd.DataFrame(rows)


def add_box_and_points(ax: plt.Axes, table: pd.DataFrame, value: str, connect: str | None = None):
    positions = np.arange(len(POOL_ORDER))
    values = [table.loc[table.pool.eq(pool), value].to_numpy(float) for pool in POOL_ORDER]
    box = ax.boxplot(
        values,
        positions=positions,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 1.6},
        whiskerprops={"color": INK, "linewidth": 0.9},
        capprops={"color": INK, "linewidth": 0.9},
        boxprops={"edgecolor": INK, "linewidth": 0.9},
    )
    for patch, pool in zip(box["boxes"], POOL_ORDER):
        patch.set_facecolor(POOL_COLORS[pool])
        patch.set_alpha(0.42)
    if connect is not None:
        pivot = table.pivot(index=connect, columns="pool", values=value).reindex(columns=POOL_ORDER)
        for row in pivot.dropna().to_numpy(float):
            ax.plot(positions, row, color="#b9c0ca", linewidth=0.45, alpha=0.42, zorder=1)
    rng = np.random.default_rng(20261103)
    for position, pool in zip(positions, POOL_ORDER):
        sub = table.loc[table.pool.eq(pool), value].to_numpy(float)
        jitter = rng.uniform(-0.13, 0.13, size=len(sub))
        ax.scatter(
            position + jitter,
            sub,
            s=16,
            color=POOL_COLORS[pool],
            edgecolor=INK,
            linewidth=0.35,
            alpha=0.78,
            zorder=3,
        )
    ax.set_xticks(positions, [POOL_LABELS[p] for p in POOL_ORDER])
    ax.tick_params(axis="x", labelsize=8.0)


def make_plot(control: pd.DataFrame, coverage: pd.DataFrame, response: pd.DataFrame):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    METHOD_DIR.mkdir(parents=True, exist_ok=True)

    control_mean = (
        control.groupby(["pool", "plate", "well_id", "condition_label"], as_index=False)
        .absolute_log2_effect.mean()
    )
    control_mean["well_key"] = control_mean.plate.astype(str) + ":" + control_mean.well_id.astype(str)
    stability = (
        response.groupby(["pool", "plate", "well_id", "condition_label"], as_index=False)
        .centered_expected_probability.std()
        .rename(columns={"centered_expected_probability": "response_sd"})
    )

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.05), constrained_layout=True)

    add_box_and_points(axes[0], control_mean, "absolute_log2_effect", connect="well_key")
    axes[0].set_ylabel("Held-out control error\n|log2(observed / expected)|", fontsize=9.3)
    axes[0].set_title("A  Genuine controls", loc="left", fontsize=10.6, fontweight="bold", pad=9)
    medians = control_mean.groupby("pool").absolute_log2_effect.median()
    axes[0].text(
        0.02,
        0.98,
        "median: " + "  ".join(f"{medians[p]:.2f}" for p in POOL_ORDER),
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=MUTED,
    )

    add_box_and_points(axes[1], coverage, "central_range_coverage", connect="feature")
    axes[1].set_ylabel("Feature-domain coverage\n(fraction of central screen range)", fontsize=9.3)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_yticks(np.linspace(0, 1, 6), [f"{int(v * 100)}%" for v in np.linspace(0, 1, 6)])
    axes[1].set_title("B  Measured feature space", loc="left", fontsize=10.6, fontweight="bold", pad=9)

    add_box_and_points(axes[2], stability, "response_sd")
    axes[2].set_ylabel("Response variation across refits\nSD of centered expected probability", fontsize=9.3)
    axes[2].set_title("C  Model stability", loc="left", fontsize=10.6, fontweight="bold", pad=9)

    for ax in axes:
        ax.grid(axis="y", color=GRID, linewidth=0.65, alpha=0.75, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(0.9)
        ax.tick_params(axis="y", labelsize=8.2, width=0.8, length=3.5)
    fig.suptitle(
        "Perturbation-derived reference wells expand model support without degrading held-out controls",
        fontsize=12.0,
        fontweight="bold",
    )
    note = (
        "Same final L2-logistic model, five measurement draws and blocked folds. "
        "Plate offsets use training-only baseline wells; final-pool extensions never set offsets."
    )
    fig.text(0.5, -0.015, note, ha="center", va="top", fontsize=7.2, color=MUTED)
    for suffix in ["png", "svg", "pdf"]:
        fig.savefig(FIGURE_DIR / f"{STEM}.{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)

    control.to_csv(METHOD_DIR / f"{STEM}_held_out_control_predictions.csv", index=False)
    control_mean.to_csv(METHOD_DIR / f"{STEM}_held_out_control_summary.csv", index=False)
    coverage.to_csv(METHOD_DIR / f"{STEM}_feature_coverage.csv", index=False)
    response.to_csv(METHOD_DIR / f"{STEM}_refit_responses.csv", index=False)
    stability.to_csv(METHOD_DIR / f"{STEM}_response_stability.csv", index=False)
    summary = pd.DataFrame(
        [
            {
                "pool": pool,
                "n_relationship_wells": {"controls_only": 28, "seed_pool": 91, "final_pool": 107}[pool],
                "median_held_out_control_abs_effect": float(medians[pool]),
                "median_feature_coverage": float(coverage.loc[coverage.pool.eq(pool), "central_range_coverage"].median()),
                "median_response_sd": float(stability.loc[stability.pool.eq(pool), "response_sd"].median()),
            }
            for pool in POOL_ORDER
        ]
    )
    summary.to_csv(METHOD_DIR / f"{STEM}_summary.csv", index=False)
    (METHOD_DIR / f"{STEM}_README.md").write_text(
        "# Entry training-pool validation\n\n"
        "This diagnostic compares frozen NT/NP-only, seed-pool and final-pool memberships "
        "with the locked five-draw L2-logistic model and common blocked folds. Held-out "
        "controls are excluded from relationship fitting and plate-offset estimation in "
        "their fold. Pool membership itself remains frozen and was not reselected inside "
        "folds; this therefore validates model behavior, not the complete selection process.\n\n"
        "Feature-domain coverage is summarized across the 15 variable covariates. The "
        "neighbors50 feature is invariant at the well-summary level, so its range coverage "
        "is undefined and it is omitted from that panel only.\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(FIGURE_DIR / f"{STEM}.png")


def main():
    data, feature_bank, c_value = load_inputs()
    control, response, coefficients = cross_validate(data, feature_bank, c_value)
    coverage = feature_coverage(data, feature_bank)
    METHOD_DIR.mkdir(parents=True, exist_ok=True)
    coefficients.to_csv(METHOD_DIR / f"{STEM}_standardized_coefficients.csv", index=False)
    make_plot(control, coverage, response)


if __name__ == "__main__":
    main()
