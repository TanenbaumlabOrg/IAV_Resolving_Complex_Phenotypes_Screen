"""Whole-dynamics audit using complete trajectories that start at TP1.

The cohort has no minimum lifespan. A cell must start at TP1, complete entry,
replication and export with ordered annotated onsets, pass the frozen export
classifier threshold (P(export) >= 0.75), and not be one of the 97 trajectories
that were manually reviewed and frozen as unreliable. Newly predicted members
of the seventh k-means class are retained in the primary cohort; excluding all
such assignments is a separate sensitivity cohort. The current well-aware
metric engine is then used unchanged.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler


ROOT = Path(r".")
HERE = ROOT / "pipeline"
ENGINE_PATH = HERE / "kinetic_metric_engine.py"
ROUTE_SOURCE = ROOT / "intermediate/kinetic_classes/Kinetic_Only/kinetic_only_k7_success_cells_with_routes.csv"
SUMMARY_SCRIPT = HERE / "class_initial_fit.py"
MODEL_PATH = ROOT / "Phenotype_predict_scripts/mdl_rf_export_selfnorm_3feature_psi.joblib"
H5_PATH = ROOT / "data/screen_analysis_export_final.h5"
OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Complete_from_tp1_exportp075_discardedclass_metric_comparison_n14_boot2000"
)
DISCARDED_ROUTE = "early_slow_rep_fast_export"
EXPORT_THRESHOLD = 0.75


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def moving_mean_matlab(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    output = np.empty(len(values), dtype=float)
    left = (window - 1) // 2
    right = window - 1 - left
    for index in range(len(values)):
        start = max(0, index - left)
        stop = min(len(values), index + right + 1)
        output[index] = np.nanmean(values[start:stop])
    return output


def baseline_mean3(values: np.ndarray) -> float:
    baseline = float(np.nanmean(values[: min(3, len(values))])) if len(values) else 1.0
    return 1.0 if not np.isfinite(baseline) or abs(baseline) < 1e-6 else baseline


def export_features(signal: np.ndarray, infection_onset_mask: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=float).reshape(-1)
    positions = np.flatnonzero(np.asarray(infection_onset_mask).reshape(-1) == 1)
    if len(positions):
        onset = int(positions[0])
        start = onset + 2 if onset + 2 < len(signal) else min(onset + 1, len(signal) - 1)
        signal = signal[start:]
    if not len(signal):
        signal = np.array([0.0])
    signal = signal / baseline_mean3(signal)
    delta3 = np.full_like(signal, np.nan)
    delta3[3:] = signal[3:] - signal[:-3]
    window_difference = moving_mean_matlab(signal, 4) - moving_mean_matlab(signal, 20)
    return np.array(
        [np.nanmean(signal), np.nanmean(delta3), np.nanmax(window_difference)],
        dtype=float,
    )


def export_probabilities(cell_ids: np.ndarray) -> pd.DataFrame:
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    signal_name = str(
        bundle.get("signal_column_name", "intensity_mean-1_nucleus")
    )
    feature_names = bundle.get(
        "feature_names",
        [
            "mean_signal_T00_div_mean3",
            "mean_signal_T03_div_mean3",
            "max_window_rank1_w4_div_mean3",
        ],
    )
    with h5py.File(H5_PATH, "r") as handle:
        variable_names = [
            "".join(chr(int(value)) for value in handle["variable_names"][:, index]).rstrip()
            for index in range(handle["variable_names"].shape[1])
        ]
        normalized_names = [name.replace("-", "_") for name in variable_names]
        normalized_signal = signal_name.replace("-", "_")
        if normalized_signal not in normalized_names:
            raise KeyError(
                f"Required export signal is absent from the screen HDF5: {signal_name}"
            )
        signal_column = normalized_names.index(normalized_signal)
        row_cell = np.asarray(handle["unique_cell_label_all"]).reshape(-1).astype(np.int64)
        time_index = np.asarray(handle["time_index"]).reshape(-1)
        signal = np.asarray(handle["feature_data"])[signal_column, :].astype(float)
        if "phenotype_prediction_rerun_psi" in handle and "ann_inf" in handle["phenotype_prediction_rerun_psi"]:
            infection = np.asarray(handle["phenotype_prediction_rerun_psi/ann_inf"])[1, :].astype(float)
        else:
            infection = np.asarray(handle["ann_inf"])[1, :].astype(float)
    selected = np.flatnonzero(np.isin(row_cell, cell_ids))
    selected = selected[np.lexsort((time_index[selected], row_cell[selected]))]
    selected_cells = row_cell[selected]
    rows = []
    start = 0
    while start < len(selected):
        cell_id = int(selected_cells[start])
        stop = start + 1
        while stop < len(selected) and selected_cells[stop] == cell_id:
            stop += 1
        positions = selected[start:stop]
        features = export_features(signal[positions], infection[positions])
        rows.append({"cell_id": cell_id, **dict(zip(feature_names, features, strict=True))})
        start = stop
    frame = pd.DataFrame(rows)
    matrix = np.nan_to_num(
        frame[feature_names].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0
    )
    if hasattr(model, "predict_proba"):
        frame["model_export_prob"] = model.predict_proba(matrix)[:, 1]
    else:
        frame["model_export_prob"] = model.predict(matrix).astype(float)
    return frame


def frozen_route_classifier(candidates: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    source = pd.read_csv(ROUTE_SOURCE)
    source["cell_id"] = pd.to_numeric(source.unique_cell_label_all).round().astype(np.int64)
    features = ["inf_tp", "log2_rep_delay", "log2_exp_delay"]
    matrix = source[features].to_numpy(float)
    low = np.nanpercentile(matrix, 1, axis=0)
    high = np.nanpercentile(matrix, 99, axis=0)
    scaler = RobustScaler().fit(np.clip(matrix, low, high))
    scaled = scaler.transform(np.clip(matrix, low, high))
    model = KMeans(n_clusters=7, n_init=80, random_state=20260831).fit(scaled)
    names = sorted(source.k7_route.astype(str).unique())
    confusion = np.zeros((7, len(names)), dtype=int)
    labels = model.labels_
    for cluster in range(7):
        for name_index, name in enumerate(names):
            confusion[cluster, name_index] = int(
                np.count_nonzero((labels == cluster) & source.k7_route.astype(str).eq(name))
            )
    row_indices, column_indices = linear_sum_assignment(-confusion)
    mapping = {int(row): names[int(column)] for row, column in zip(row_indices, column_indices, strict=True)}
    reproduced = pd.Series(labels).map(mapping).to_numpy(str)
    accuracy = float(np.mean(reproduced == source.k7_route.astype(str).to_numpy()))
    if accuracy < 0.99:
        raise RuntimeError(
            f"Frozen k=7 reconstruction reproduced only {accuracy:.3%} of saved assignments"
        )

    candidate_matrix = candidates[features].to_numpy(float)
    candidate_scaled = scaler.transform(np.clip(candidate_matrix, low, high))
    candidates = candidates.copy()
    candidates["frozen_k7_route"] = pd.Series(model.predict(candidate_scaled)).map(mapping).to_numpy()
    known_discarded = set(source.loc[source.k7_route.eq(DISCARDED_ROUTE), "cell_id"].astype(int))
    candidates["known_discarded_cell"] = candidates.cell_id.isin(known_discarded)
    candidates["predicted_discarded_class"] = candidates.frozen_k7_route.eq(DISCARDED_ROUTE)
    audit = {
        "frozen_k7_training_rows": int(len(source)),
        "frozen_k7_reproduction_accuracy": accuracy,
        "known_discarded_ids": len(known_discarded),
        "candidate_known_discarded_ids": int(candidates.known_discarded_cell.sum()),
        "candidate_predicted_discarded_class": int(candidates.predicted_discarded_class.sum()),
        "newly_predicted_discarded_cells": int(
            (candidates.predicted_discarded_class & ~candidates.known_discarded_cell).sum()
        ),
    }
    return candidates, audit


def expanded_cohort(engine):
    base = engine.load_module("complete_tp1_base", engine.BASE_PATH)
    complete, covariate_candidates, _, _, _ = base.build_adjusted_complete()
    summary_module = load_module("complete_tp1_summary", SUMMARY_SCRIPT)
    summary = summary_module.load_summary()
    numeric = [
        "unique_cell_label_all",
        "first_time_index",
        "last_time_index",
        "infected_ever",
        "replicating_ever",
        "exporting_ever",
        "infected_onset_time",
        "replicating_onset_time",
        "exporting_onset_time",
    ]
    for column in numeric:
        summary[column] = pd.to_numeric(summary[column], errors="coerce")
    summary["cell_id"] = summary.unique_cell_label_all.round().astype(np.int64)
    metadata = summary[["cell_id", *numeric[1:]]].copy()
    merged = complete.merge(metadata, on="cell_id", how="left", validate="one_to_one")
    complete_mask = (
        merged.first_time_index.eq(1)
        & merged.infected_ever.eq(1)
        & merged.replicating_ever.eq(1)
        & merged.exporting_ever.eq(1)
        & merged.infected_onset_time.notna()
        & merged.replicating_onset_time.notna()
        & merged.exporting_onset_time.notna()
        & merged.replicating_onset_time.ge(merged.infected_onset_time)
        & merged.exporting_onset_time.ge(merged.replicating_onset_time)
    )
    candidates = merged.loc[complete_mask].copy()
    candidates["inf_tp"] = candidates.infected_onset_time.astype(float)
    candidates["rep_delay_tp"] = (
        candidates.replicating_onset_time - candidates.infected_onset_time
    ).clip(lower=0)
    candidates["exp_delay_tp"] = (
        candidates.exporting_onset_time - candidates.replicating_onset_time
    ).clip(lower=0)
    candidates["log2_rep_delay"] = np.log2(1 + candidates.rep_delay_tp)
    candidates["log2_exp_delay"] = np.log2(1 + candidates.exp_delay_tp)
    probabilities = export_probabilities(candidates.cell_id.to_numpy(np.int64))
    candidates = candidates.merge(probabilities, on="cell_id", how="left", validate="one_to_one")
    candidates, route_audit = frozen_route_classifier(candidates)
    threshold_mask = candidates.model_export_prob.ge(EXPORT_THRESHOLD)
    all_predicted_class_excluded = candidates.loc[
        threshold_mask & ~candidates.predicted_discarded_class
    ].copy()
    curated_ids_excluded = candidates.loc[
        threshold_mask & ~candidates.known_discarded_cell
    ].copy()
    audit = {
        "complete_adjusted_rows": int(len(complete)),
        "start_tp1_complete_export_rows": int(len(candidates)),
        "export_probability_available": int(candidates.model_export_prob.notna().sum()),
        "export_probability_pass": int(threshold_mask.sum()),
        "all_predicted_class_exclusion_sensitivity_rows": int(
            len(all_predicted_class_excluded)
        ),
        "primary_curated_id_exclusion_rows": int(len(curated_ids_excluded)),
        "primary_exclusion_rule": (
            "exclude the frozen list of 97 manually reviewed unreliable cell IDs; "
            "do not exclude newly predicted seventh-class assignments"
        ),
        "trajectory_length_min": int(
            (curated_ids_excluded.last_time_index - curated_ids_excluded.first_time_index + 1).min()
        ),
        "trajectory_length_median": float(
            (curated_ids_excluded.last_time_index - curated_ids_excluded.first_time_index + 1).median()
        ),
        "trajectory_length_max": int(
            (curated_ids_excluded.last_time_index - curated_ids_excluded.first_time_index + 1).max()
        ),
        **route_audit,
    }
    return (
        all_predicted_class_excluded,
        curated_ids_excluded,
        covariate_candidates,
        audit,
        candidates,
    )


def evaluate(engine, table: pd.DataFrame, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    controls = table.loc[table.condition_key.eq("nt")].copy()
    control_well_counts = controls.groupby("plate").well_id.nunique()
    supported_plates = set(control_well_counts.loc[control_well_counts.ge(2)].index.astype(int))
    unsupported_plates = sorted(
        map(int, set(table.plate.astype(int).unique()) - supported_plates)
    )
    analysis_table = table.loc[table.plate.astype(int).isin(supported_plates)].copy()
    analysis_table.to_csv(output / "analysis_membership_supported_control_plates.csv", index=False)
    controls = analysis_table.loc[analysis_table.condition_key.eq("nt")].copy()
    wells_by_plate = engine.control_wells(controls)
    calibration = engine.heldout_control_calibration(controls, wells_by_plate)
    perturbations = analysis_table.loc[~analysis_table.condition_key.isin(engine.EXCLUDED)].copy()
    eligible = {
        condition: block
        for condition, block in perturbations.groupby("condition_key", sort=True)
        if len(block) >= engine.MIN_TOTAL_CELLS
    }
    pooled_rows, direct_rows = [], []
    for index, (condition, block) in enumerate(sorted(eligible.items()), start=1):
        pooled_rows.extend(engine.evaluate_pooled(condition, block, controls, wells_by_plate))
        direct_rows.extend(engine.evaluate_direct(condition, block, controls, wells_by_plate))
        if index % 5 == 0 or index == len(eligible):
            print(f"PROGRESS conditions={index}/{len(eligible)}", flush=True)
    pooled = engine.adjust_results(pd.DataFrame(pooled_rows))
    direct = engine.adjust_results(pd.DataFrame(direct_rows))
    summary, calibration_summary = engine.summaries(pooled, direct, calibration)
    pooled.to_csv(output / "pooled_matched_plates_results.csv", index=False)
    direct.to_csv(output / "direct_plate_matched_results.csv", index=False)
    calibration.to_csv(output / "heldout_nt_well_calibration.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    calibration_summary.to_csv(output / "heldout_nt_well_calibration_summary.csv", index=False)
    combined = pd.concat([pooled, direct], ignore_index=True)
    combined["raw_hit"] = combined.p_empirical.lt(0.05)
    combined["bh_hit"] = combined.q_bh.lt(0.05)
    combined.to_csv(output / "all_results_with_hit_membership.csv", index=False)
    combined.loc[combined.bh_hit].to_csv(output / "bh_hit_list.csv", index=False)
    return summary, calibration_summary, len(eligible), len(controls), unsupported_plates, len(analysis_table)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    engine = load_module("complete_tp1_metric_engine", ENGINE_PATH)
    try:
        final, known_only, covariate_candidates, cohort_audit, candidates = expanded_cohort(engine)
        candidates.to_csv(OUT / "complete_tp1_candidate_cell_audit.csv", index=False)
        final.to_csv(OUT / "complete_tp1_exportp075_discardedclass_cells.csv", index=False)
        known_only[["cell_id", "condition_key", "plate", "well_id"]].to_csv(
            OUT / "known_discarded_ids_only_sensitivity_membership.csv", index=False
        )
        (
            summary,
            calibration_summary,
            eligible,
            controls,
            unsupported_plates,
            analysis_rows,
        ) = evaluate(engine, final, OUT)
        specification = {
            "cohort_rule": (
                "first_time_index == 1; entry, replication and export completed with "
                "ordered annotated onsets; no minimum lifespan; frozen export classifier "
                "probability >= 0.75; frozen original k=7 discarded-class prediction removed"
            ),
            "known_discarded_ids_only_sensitivity_rows": len(known_only),
            "minimum_cells_per_perturbation": engine.MIN_TOTAL_CELLS,
            "resampling_draws": engine.N_DRAWS,
            "eligible_perturbations": eligible,
            "nt_control_cells": controls,
            "analysis_rows_after_control_support": analysis_rows,
            "unsupported_plates_excluded_from_inference": unsupported_plates,
            "unsupported_plate_reason": (
                "fewer than two eligible NT wells; the prespecified distinct-well null "
                "cannot be formed without reverting to within-well pseudo-replication"
            ),
            "cohort_audit": cohort_audit,
            "inference": "unchanged current well-aware pooled and direct plate-matched engines",
            "frozen_covariate_candidates": {
                stage: candidate.name for stage, candidate in covariate_candidates.items()
            },
        }
        (OUT / "analysis_specification.json").write_text(
            json.dumps(specification, indent=2) + "\n", encoding="utf-8"
        )
        (OUT / "run_metadata.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": time.perf_counter() - started,
                    "source_script": str(Path(__file__).resolve()),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("\nCOHORT AUDIT")
        print(json.dumps(cohort_audit, indent=2))
        print("\nSUMMARY")
        print(summary.to_string(index=False))
        print("\nCALIBRATION")
        print(calibration_summary.to_string(index=False))
    except Exception as error:
        (OUT / "run_metadata.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "failed_utc": datetime.now(timezone.utc).isoformat(),
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
