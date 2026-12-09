"""HDF5-derived continuous-kinetic inference reported with Figure 5."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from repro_hierarchical import prepare_corrected_cell_inputs
from repro_probability import export, infection, replication


warnings.filterwarnings(
    "ignore",
    message=r"`sklearn\.utils\.parallel\.delayed` should be used with .*",
    category=UserWarning,
)


BASE = "artifacts/figure_5"
CODE = f"{BASE}/pipeline"
COHORT_REL = (
    f"{BASE}/tables/supplementary/"
    "Complete_from_tp1_exportp075_discardedclass_metric_comparison_n14_boot2000"
)
OUTPUT_REL = f"{BASE}/tables/supplementary/Kinetic_Inference"

EXPORT_MORPH = [
    "area_nucleus",
    "area_bbox_nucleus",
    "equivalent_diameter_area_nucleus",
    "perimeter_nucleus",
    "solidity_nucleus",
    "extent_nucleus",
]
EXPORT_CONTEXT = [
    "nn_distance_context",
    "local_density_k10_context",
    "crowding_count_r50_context",
    "crowding_count_r100_context",
    "crowding_count_r200_context",
    "local_cell_crowding_r100_context",
    "gaussian_density_sigma20_context",
    "gaussian_density_sigma50_context",
    "gaussian_density_sigma100_context",
    "near_edge_40px_context",
    "frame_cell_count_context",
    "local_fraction_r100_context",
]
CONTEXT_GROUP = "derived_feature_versions/population_context_within_well_v2_20261016"
RAN_SOURCE = "targeted_insertions/RAN_20260223_condition10/row_level"
RAN_CONTEXT = (
    "targeted_insertions/RAN_20260223_condition10/"
    "population_context_feature_data"
)

# These three model specifications were selected during the analysis-development
# stage and are now fixed manuscript inputs. Reproduction refits their parameters
# to the supplied HDF5 measurements; it does not repeat candidate-model selection.
FINAL_TIMING_CANDIDATES = {
    "entry": "local_context__hgb_leaf25",
    "replication": "load__ridge_a300",
    "export": "load__ridge_a300",
}


def _fixed_candidate_selector(module, candidate_name: str):
    """Return a ``run_sweep`` replacement that selects one frozen candidate.

    The historical preparation functions call ``run_sweep`` before fitting.
    Replacing only that selection hook preserves their measurement and fitting
    code while preventing execution of the exploratory candidate grid.
    """

    def select(frame, candidates, reference, response_column, label):
        matches = [candidate for candidate in candidates if candidate.name == candidate_name]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one frozen {label} timing candidate named "
                f"{candidate_name!r}; found {len(matches)}"
            )
        selected = matches[0]
        fold_map = module.balanced_fold_map(frame, reference)
        # Downstream code reads this small manifest through its historical CSV
        # interface. It contains the fixed candidate only, not a model sweep.
        manifest = pd.DataFrame(
            [
                {
                    "candidate": selected.name,
                    "family": selected.family,
                    "feature_set": selected.name.split("__", 1)[0],
                    "features": ";".join(selected.features),
                    "n_features": len(selected.features),
                    "parameter": selected.parameter,
                    "selected_one_se": True,
                    "minimum_cv_error": True,
                    "selection_status": "fixed final manuscript specification",
                }
            ]
        )
        return selected, manifest, fold_map

    return select


def _decode_text(dataset) -> list[str]:
    array = dataset[()]
    return [
        "".join(chr(int(value)) for value in array[:, index]).rstrip()
        for index in range(array.shape[1])
    ]


def _export_feature_sources(h5: h5py.File):
    """Yield row-level measurements and aligned validated context matrices."""
    yield h5, h5[f"{CONTEXT_GROUP}/root/population_context_feature_data"]
    if RAN_SOURCE in h5 and f"{CONTEXT_GROUP}/{RAN_CONTEXT}" in h5:
        yield h5[RAN_SOURCE], h5[f"{CONTEXT_GROUP}/{RAN_CONTEXT}"]


def _attach_export_state_features(run) -> Path:
    """Rebuild pre-event export measurements required by the fixed model.

    The probability model deliberately persists only its five accepted model
    variables. Reconstruct the broader measurement table here because the fixed
    timing preparation shares the original feature-building implementation.
    For each cell, all jointly valid observations through the accepted upper
    time are averaged.
    """
    path = run.work / (
        "data/export_probability_core_covariates_all_genes_selected_cells_updated.csv"
    )
    cells = pd.read_csv(path)
    required = EXPORT_MORPH + EXPORT_CONTEXT
    if set(required).issubset(cells.columns):
        return path

    selected = (
        cells[["cell_id", "upper_time"]]
        .drop_duplicates("cell_id")
        .sort_values("cell_id")
        .reset_index(drop=True)
    )
    cell_ids = selected.cell_id.to_numpy(np.int64)
    upper_time = selected.upper_time.to_numpy(float)
    sums = np.zeros((len(selected), len(required)), dtype=np.float64)
    counts = np.zeros(len(selected), dtype=np.int64)

    with h5py.File(run.screen, "r") as h5:
        if h5[CONTEXT_GROUP].attrs.get("status") != "validated_complete":
            raise RuntimeError("Validated within-well population context is unavailable")
        main_names = _decode_text(h5["variable_names"])
        context_names = json.loads(h5[CONTEXT_GROUP].attrs["feature_names_json"])
        main_rows = [main_names.index(name) for name in EXPORT_MORPH]
        context_rows = [context_names.index(name) for name in EXPORT_CONTEXT]

        for source, context in _export_feature_sources(h5):
            n_observations = source["unique_cell_label_all"].shape[1]
            for start in range(0, n_observations, 250_000):
                stop = min(start + 250_000, n_observations)
                observed_ids = np.asarray(
                    source["unique_cell_label_all"][0, start:stop], dtype=np.int64
                )
                observed_time = np.asarray(
                    source["time_index"][0, start:stop], dtype=float
                )
                positions = np.searchsorted(cell_ids, observed_ids)
                matched = positions < len(cell_ids)
                matched[matched] &= cell_ids[positions[matched]] == observed_ids[matched]
                matched &= observed_time <= upper_time[np.minimum(positions, len(cell_ids) - 1)]
                if not matched.any():
                    continue

                columns = np.flatnonzero(matched)
                cell_positions = positions[matched]
                morphology = np.column_stack([
                    np.asarray(source["feature_data"][row, start:stop])[columns]
                    for row in main_rows
                ])
                local_context = np.column_stack([
                    np.asarray(context[row, start:stop])[columns]
                    for row in context_rows
                ])
                values = np.column_stack([morphology, local_context]).astype(float)
                complete = np.isfinite(values).all(axis=1)
                if not complete.any():
                    continue
                np.add.at(sums, cell_positions[complete], values[complete])
                np.add.at(counts, cell_positions[complete], 1)

    if (counts == 0).any():
        missing = selected.loc[counts == 0, "cell_id"].tolist()
        raise RuntimeError(
            f"{len(missing)} export timing cells lack a jointly valid pre-event state"
        )
    means = sums / counts[:, None]
    features = selected[["cell_id"]].copy()
    for index, name in enumerate(required):
        features[name] = means[:, index]
    cells = cells.drop(columns=required, errors="ignore").merge(
        features, on="cell_id", how="left", validate="one_to_one"
    )
    if cells[required].isna().any().any():
        raise RuntimeError("HDF-derived export state features did not align one-to-one")
    cells.to_csv(path, index=False)
    return path


def _write_timing_inputs(run) -> dict[str, object]:
    """Refit the three fixed timing models from HDF5-derived cell tables."""
    infection(run)
    replication(run)
    export(run)
    prepare_corrected_cell_inputs(run, ("entry",))
    _attach_export_state_features(run)

    buffered_input = run.load(f"{CODE}/timing_export_input.py")
    buffered_input.main()

    entry = run.load(f"{CODE}/timing_entry_model.py")
    entry.run_sweep = _fixed_candidate_selector(
        entry, FINAL_TIMING_CANDIDATES["entry"]
    )
    entry_timed, _, _, entry_info, entry_sweep = entry.prepare_entry()
    entry_info["selection"] = "fixed final manuscript specification; parameters refitted"
    entry.OUT.mkdir(parents=True, exist_ok=True)
    entry_timed.to_csv(
        entry.OUT / "entry_timed_cells_with_expected.csv.gz",
        index=False,
        compression="gzip",
    )
    entry_sweep.to_csv(entry.OUT / "entry_covariate_model_sweep.csv", index=False)

    buffered = run.load(
        f"{CODE}/timing_downstream_models.py"
    )
    buffered.run_sweep = _fixed_candidate_selector(
        buffered, FINAL_TIMING_CANDIDATES["replication"]
    )
    buffered.OUT.mkdir(parents=True, exist_ok=True)
    replication_timed, _, _, replication_info, replication_sweep = (
        buffered.prepare_replication()
    )
    export_timed, _, _, export_info, export_sweep = buffered.prepare_export(
        buffered.base.load_summary()
    )
    replication_info["selection"] = "fixed final manuscript specification; parameters refitted"
    export_info["selection"] = "fixed final manuscript specification; parameters refitted"
    replication_timed.to_csv(
        buffered.OUT / "replication_timed_cells_with_expected.csv.gz",
        index=False,
        compression="gzip",
    )
    export_timed.to_csv(
        buffered.OUT / "export_timed_cells_with_expected.csv.gz",
        index=False,
        compression="gzip",
    )
    replication_sweep.to_csv(
        buffered.OUT / "replication_covariate_model_sweep.csv", index=False
    )
    export_sweep.to_csv(
        buffered.OUT / "export_covariate_model_sweep.csv", index=False
    )
    return {
        "entry": entry_info,
        "replication": replication_info,
        "export": export_info,
    }


def _build_frozen_cohort(run) -> tuple[Path, dict[str, object]]:
    """Build the complete-trajectory cohort without accepted result tables."""
    builder = run.load(
        f"{CODE}/kinetic_cohort.py"
    )
    builder.ROUTE_SOURCE = (
        run.work
        / "intermediate/kinetic_classes/Kinetic_Only/"
        "kinetic_only_k7_success_cells_with_routes.csv"
    )
    builder.MODEL_PATH = (
        run.out / "refitted_export_classifier/mdl_rf_export_selfnorm_3feature_psi.joblib"
    )
    builder.H5_PATH = run.screen
    engine = builder.load_module("final_complete_tp1_metric_engine", builder.ENGINE_PATH)
    _, _, candidates_map, _, candidates = (
        builder.expanded_cohort(engine)
    )

    discarded = candidates.known_discarded_cell.astype(str).str.lower().eq("true")
    inference = candidates.loc[
        candidates.model_export_prob.gt(0.75) & ~discarded
    ].copy()
    if len(inference) != 9_950:
        raise RuntimeError(f"Expected 9,950 inference cells, found {len(inference)}")
    output = run.work / OUTPUT_REL
    output.mkdir(parents=True, exist_ok=True)
    membership = output / "kinetic_inference_cell_membership.csv"
    inference[[
        "cell_id", "condition_key", "plate", "well_id",
        "entry_coordinate", "replication_coordinate", "export_coordinate",
    ]].to_csv(membership, index=False)
    return membership, {
        "covariate_candidates": {
            stage: candidate.name for stage, candidate in candidates_map.items()
        },
    }


def reproduce_kinetic_inference(run) -> dict[str, object]:
    """Run the prespecified 30,000-draw pooled-control Manhattan score."""
    timing_models = _write_timing_inputs(run)
    _, cohort = _build_frozen_cohort(run)
    output = run.work / OUTPUT_REL

    scoring = run.load(
        f"{CODE}/kinetic_final_test.py"
    )
    scoring.OUT = output / "Scoring"
    scoring.main()

    results = pd.read_csv(
        scoring.OUT / "kinetic_manhattan_perturbation_results_boot30000.csv"
    )
    family_mask = results.in_gene_bh_family.astype(str).str.lower().eq("true")
    family = results.loc[family_mask].copy()
    hits = family.loc[family.q_bh_within_metric.lt(0.05)].copy()
    summary = {
        "status": "complete",
        "estimand": (
            "whether pooled corrected single-cell dynamics under a perturbation "
            "differ from the pooled corrected siControl distribution"
        ),
        "cohort_rows": 9_950,
        "minimum_cells": 14,
        "distance": "Manhattan energy distance",
        "entry_weight": 1 / 3,
        "null_draws": 30_000,
        "null_sampling": "unrestricted pooled siControl cells with replacement",
        "inferential_scope": (
            "conditional comparison of observed single-cell trajectory distributions; "
            "the cell-exchangeable null is not a well-random-effect perturbation test"
        ),
        "multiple_testing": "Benjamini-Hochberg across 97 eligible perturbations",
        "eligible_family": int(len(family)),
        "bh_hits": int(len(hits)),
        "bh_hit_names": hits.condition.tolist(),
        "eligible_single_well_perturbations": int(family.n_wells.eq(1).sum()),
        "single_well_bh_hits": int(hits.n_wells.eq(1).sum()),
        "nt_well_exclusion": "none; all retained NT wells contribute to the pooled reference",
        "timing_models": timing_models,
        **cohort,
    }
    (output / "kinetic_inference_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
