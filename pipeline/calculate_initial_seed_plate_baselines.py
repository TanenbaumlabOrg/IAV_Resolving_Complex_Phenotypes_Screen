"""Calculate plate-specific infection baselines from the initial seed pool.

The reference set combines retained plate-matched NT/NP wells with the
auxiliary wells selected by the final state-and-infection compatibility
strategy. The primary model reference is the equal-well mean infection
fraction, matching the equal-total-weight-per-well fitting objective. A pooled
cell estimate is retained as a descriptive diagnostic.

The additional equal-well and control-only summaries are diagnostics. For
cross-validated model evaluation, the reference pool and baseline must be
recomputed from the training partition rather than read from these full-data
outputs.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(r".")
WELL_SOURCE = (
    ROOT
    / "data/infection_probability_well_frame_rf_no_intensity_t1_t20_hit_scoring_well_level.csv"
)
SEED_POOL = (
    ROOT
    / "artifacts/figure_2/tables/Initial_Reference_Seed_Pool"
    / "selected_auxiliary_wells_hybrid_preferred.csv"
)
OUT = (
    ROOT
    / "artifacts/figure_2/tables/Initial_Reference_Seed_Pool"
)

CONTROL_LABELS = {"nt", "np"}
KNOWN_CONTROL_OUTLIER_WELL = 245
MIN_WELL_CELLS = 10
MIN_CONDITION_CELLS = 31
INTERVAL_DRAWS = 500_000
INTERVAL_SEED = 20261025


def jeffreys_mean(infected, total):
    return (infected + 0.5) / (total + 1.0)


def pooled_jeffreys_interval(infected, total, alpha=0.05):
    rng = np.random.default_rng(INTERVAL_SEED + infected + total)
    draws = rng.beta(
        infected + 0.5,
        total - infected + 0.5,
        size=INTERVAL_DRAWS,
    )
    return np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])


def equal_well_jeffreys_interval(frame, plate, alpha=0.05):
    """Posterior interval for an equal-well mean, conditional on these wells."""
    rng = np.random.default_rng(INTERVAL_SEED + int(plate))
    draws = np.column_stack(
        [
            rng.beta(
                int(row.n_infected) + 0.5,
                int(row.n_cells - row.n_infected) + 0.5,
                size=INTERVAL_DRAWS,
            )
            for row in frame.itertuples()
        ]
    )
    return np.quantile(draws.mean(axis=1), [alpha / 2.0, 1.0 - alpha / 2.0])


def pooled_probability(frame):
    infected = int(frame.n_infected.sum())
    total = int(frame.n_cells.sum())
    return float(jeffreys_mean(infected, total))


def load_reference_wells():
    wells = pd.read_csv(WELL_SOURCE)
    wells["condition_lower"] = wells.condition_label.astype(str).str.lower()
    wells = wells.loc[
        ~wells.condition_lower.isin({"bafa", "p1_11b"})
        & wells.n_cells.ge(MIN_WELL_CELLS)
    ].copy()
    totals = wells.groupby("condition_label").n_cells.sum()
    wells = wells.loc[
        wells.condition_label.isin(totals[totals.ge(MIN_CONDITION_CELLS)].index)
    ].copy()

    controls = wells.loc[wells.condition_lower.isin(CONTROL_LABELS)].copy()
    controls = controls.loc[
        controls.well_id.ne(KNOWN_CONTROL_OUTLIER_WELL)
    ].copy()
    controls["reference_type"] = "NT/NP control"

    selected = pd.read_csv(SEED_POOL)
    key = ["condition_label", "plate", "well_id"]
    if selected.duplicated(key).any():
        raise RuntimeError("The selected auxiliary seed pool contains duplicate wells")

    auxiliary = selected[key].merge(
        wells[
            key + ["n_cells", "n_infected", "obs_frac", "condition_lower"]
        ],
        on=key,
        how="left",
        validate="one_to_one",
    )
    if auxiliary[["n_cells", "n_infected", "obs_frac"]].isna().any().any():
        raise RuntimeError("At least one selected auxiliary well is absent from the source")
    auxiliary["reference_type"] = "compatible auxiliary"

    if controls[key].merge(auxiliary[key], on=key).shape[0]:
        raise RuntimeError("Control and auxiliary reference wells overlap")

    columns = key + [
        "n_cells",
        "n_infected",
        "obs_frac",
        "condition_lower",
        "reference_type",
    ]
    reference = pd.concat(
        [controls[columns], auxiliary[columns]], ignore_index=True
    ).sort_values(["plate", "reference_type", "condition_label", "well_id"])

    if set(reference.plate.unique()) != set(range(1, 9)):
        raise RuntimeError("The reference pool does not cover all eight plates")
    return reference.reset_index(drop=True)


def summarize(reference):
    rows = []
    for plate, frame in reference.groupby("plate", sort=True):
        controls = frame.loc[frame.reference_type.eq("NT/NP control")]
        auxiliary = frame.loc[frame.reference_type.eq("compatible auxiliary")]
        infected = int(frame.n_infected.sum())
        total = int(frame.n_cells.sum())
        pooled_lower, pooled_upper = pooled_jeffreys_interval(infected, total)
        model_lower, model_upper = equal_well_jeffreys_interval(frame, plate)
        well_probabilities = jeffreys_mean(
            frame.n_infected.to_numpy(float), frame.n_cells.to_numpy(float)
        )
        model_baseline = float(frame.obs_frac.mean())
        control_model_baseline = float(controls.obs_frac.mean())
        auxiliary_model_baseline = float(auxiliary.obs_frac.mean())
        rows.append(
            dict(
                plate=int(plate),
                n_reference_wells=int(len(frame)),
                n_control_wells=int(len(controls)),
                n_auxiliary_wells=int(len(auxiliary)),
                n_auxiliary_genes=int(auxiliary.condition_label.nunique()),
                n_reference_cells=total,
                n_infected=infected,
                raw_pooled_fraction=float(infected / total),
                model_reference_baseline=model_baseline,
                model_reference_ci95_low=float(model_lower),
                model_reference_ci95_high=float(model_upper),
                equal_well_jeffreys_mean=float(np.mean(well_probabilities)),
                equal_well_median=float(np.median(well_probabilities)),
                equal_well_sd=float(np.std(well_probabilities, ddof=1)),
                control_only_model_reference=control_model_baseline,
                auxiliary_only_model_reference=auxiliary_model_baseline,
                combined_minus_control_model_reference=float(
                    model_baseline - control_model_baseline
                ),
                log2_combined_over_control_model_reference=float(
                    np.log2(model_baseline / control_model_baseline)
                ),
                pooled_cell_jeffreys_baseline=pooled_probability(frame),
                pooled_cell_ci95_low=float(pooled_lower),
                pooled_cell_ci95_high=float(pooled_upper),
                control_only_pooled_cell_baseline=pooled_probability(controls),
                auxiliary_only_pooled_cell_baseline=pooled_probability(auxiliary),
                max_single_well_cell_weight=float(frame.n_cells.max() / total),
            )
        )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference = load_reference_wells()
    summary = summarize(reference)

    reference.to_csv(
        OUT / "plate_infection_baseline_reference_wells.csv", index=False
    )
    summary.to_csv(
        OUT / "plate_infection_baselines_initial_seed_pool.csv", index=False
    )
    metadata = {
        "primary_baseline": "Arithmetic mean of the per-well raw infection fractions, matching equal total weight per well in model fitting",
        "reference_pool": "Retained NT/NP controls plus preferred compatible auxiliary wells",
        "control_outlier_exclusion": KNOWN_CONTROL_OUTLIER_WELL,
        "eligibility": {
            "minimum_cells_per_well": MIN_WELL_CELLS,
            "minimum_cells_per_condition": MIN_CONDITION_CELLS,
            "excluded_labels": ["BafA", "P1_11B"],
        },
        "interval": "Central 95% interval for the equal-well mean from 500,000 deterministic, well-specific Jeffreys posterior draws; this propagates binary sampling uncertainty conditional on the selected wells",
        "pooled_cell_diagnostic": "Jeffreys posterior mean of pooled infected and eligible-cell counts: (k + 0.5) / (n + 1)",
        "modeling_note": "Recalculate pool membership and baselines within training folds for cross-validated evaluation; these full-data values are for final fitting and descriptive reference.",
    }
    (OUT / "plate_infection_baseline_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
