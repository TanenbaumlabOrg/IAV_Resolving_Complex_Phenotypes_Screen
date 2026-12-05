"""Held-out control calibration for joint kinetic statistics.

This analysis audit asks whether stage-wise covariate models make the existing
joint kinetic statistics more stable across independent siControl wells. It
does not test perturbations or select models based on perturbation results.

The Manhattan statistic remains city-block energy and the dependency statistic
remains the L2 distance between three Kendall tau-b values. Both are evaluated
on the coordinate definitions used in the current complete-trajectory analysis:
entry acquisition index, log2(1 + replication delay), and log2(1 + export
delay). Predictions are fitted only on reference cells while withholding one
siControl well at a time.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau


ROOT = Path(r".")
HERE = Path(__file__).resolve().parent
SWEEP_PATH = HERE / "timing_downstream_models.py"
ENTRY_TIMED = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Timing_control_only_covariate_resweep/entry_timed_cells_with_expected.csv.gz"
)
REPLICATION_TIMED = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Timing_control_only_covariate_resweep_buffered_load/"
    "replication_timed_cells_with_expected.csv.gz"
)
EXPORT_TIMED = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Timing_control_only_covariate_resweep_buffered_load/"
    "export_timed_cells_with_expected.csv.gz"
)
ENTRY_SWEEP = ENTRY_TIMED.parent / "entry_covariate_model_sweep.csv"
REPLICATION_SWEEP = REPLICATION_TIMED.parent / "replication_covariate_model_sweep.csv"
EXPORT_SWEEP = EXPORT_TIMED.parent / "export_covariate_model_sweep.csv"
CURATED = ROOT / (
    "artifacts/figure_5/class_analysis/tables/"
    "curated6_success_cells_exportp075_oldroute1_removed.csv"
)
OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Joint_timing_metric_reference_calibration"
)

STAGES = ("entry", "replication", "export")
COORDINATES = ("entry_coordinate", "replication_coordinate", "export_coordinate")


def load_sweep_module():
    spec = importlib.util.spec_from_file_location("timing_sweep_buffered", SWEEP_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def candidate_from_row(module, row: pd.Series):
    features = tuple(str(row.features).split(";")) if pd.notna(row.features) else ()
    return module.Candidate(str(row.candidate), str(row.family), features, float(row.parameter))


def selected_candidates(module, path: Path) -> dict[str, object]:
    table = pd.read_csv(path)
    selected = table.loc[table.selected_one_se]
    minimum = table.loc[table.minimum_cv_error]
    if len(selected) != 1 or len(minimum) != 1:
        raise RuntimeError(f"Expected one selected and one minimum-error candidate in {path}")
    return {
        "one_se": candidate_from_row(module, selected.iloc[0]),
        "minimum_error": candidate_from_row(module, minimum.iloc[0]),
    }


def prepare_stage_frames() -> dict[str, pd.DataFrame]:
    entry = pd.read_csv(ENTRY_TIMED)
    entry["cell_id"] = pd.to_numeric(entry.cell_id, errors="raise").astype(np.int64)
    entry["target"] = pd.to_numeric(entry.onset, errors="coerce")
    entry["condition_key"] = entry.condition_key.astype(str).str.lower()

    replication = pd.read_csv(REPLICATION_TIMED)
    replication = replication.rename(columns={"unique_cell_label_all": "cell_id"})
    replication["cell_id"] = pd.to_numeric(replication.cell_id, errors="raise").astype(np.int64)
    replication["target"] = np.log2(
        1.0 + pd.to_numeric(replication.time_rep_minus_inf, errors="coerce").clip(lower=0)
    )
    replication["condition_key"] = replication.condition_key.astype(str).str.lower()

    export = pd.read_csv(EXPORT_TIMED)
    export["cell_id"] = pd.to_numeric(export.cell_id, errors="raise").astype(np.int64)
    export["target"] = np.log2(
        1.0 + pd.to_numeric(export.time_exp_minus_rep, errors="coerce").clip(lower=0)
    )
    export["condition_key"] = export.condition_key.astype(str).str.lower()
    return {"entry": entry, "replication": replication, "export": export}


def reference_mask(stage: str, frame: pd.DataFrame) -> np.ndarray:
    if stage == "entry":
        return frame.condition_key.isin({"nt", "np"}).to_numpy()
    return frame.condition_key.eq("nt").to_numpy()


def fitted_predictions(module, frame: pd.DataFrame, candidate, stage: str, heldout_well: int) -> np.ndarray:
    features = list(candidate.features)
    complete = frame[features + ["target"]].notna().all(axis=1).to_numpy()
    reference = reference_mask(stage, frame) & complete
    train = reference & frame.well_id.ne(heldout_well).to_numpy()
    if train.sum() == 0:
        return np.full(len(frame), np.nan)
    wells = frame.well_id.to_numpy(int)
    plates = frame.plate.to_numpy(int)
    y = frame.target.to_numpy(float)
    model = module.fit_estimator(candidate, frame.loc[train, features].to_numpy(float), y[train], wells[train])
    train_prediction = model.predict(frame.loc[train, features].to_numpy(float))
    offsets, fallback = module.estimate_offsets(y[train], train_prediction, plates[train], wells[train])
    predictable = frame[features].notna().all(axis=1).to_numpy()
    predicted = np.full(len(frame), np.nan)
    predicted[predictable] = module.apply_offsets(
        model.predict(frame.loc[predictable, features].to_numpy(float)),
        plates[predictable], offsets, fallback,
    )
    return predicted


def robust_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = np.quantile(values, 0.75, axis=0) - np.quantile(values, 0.25, axis=0)
    fallback = np.std(values, axis=0, ddof=1)
    scale = np.where(scale > 0, scale, fallback)
    scale = np.where(scale > 0, scale, 1.0)
    return center, scale


def cityblock_energy(test: np.ndarray, reference: np.ndarray) -> float:
    cross = cdist(test, reference, metric="cityblock").mean()
    within_test = cdist(test, test, metric="cityblock").mean()
    within_reference = cdist(reference, reference, metric="cityblock").mean()
    return float(max(0.0, 2.0 * cross - within_test - within_reference))


def tau_vector(values: np.ndarray) -> np.ndarray:
    return np.asarray([
        kendalltau(values[:, 0], values[:, 1], variant="b").statistic,
        kendalltau(values[:, 0], values[:, 2], variant="b").statistic,
        kendalltau(values[:, 1], values[:, 2], variant="b").statistic,
    ], dtype=float)


def calculate_metrics(test: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    center, scale = robust_scale(reference)
    test_scaled = (test - center) / scale
    reference_scaled = (reference - center) / scale
    cityblock = cityblock_energy(test_scaled, reference_scaled)
    dependency = float(np.linalg.norm(tau_vector(test_scaled) - tau_vector(reference_scaled)))
    return cityblock, dependency


def complete_nt_cells() -> pd.DataFrame:
    curated = pd.read_csv(CURATED)
    curated["cell_id"] = pd.to_numeric(curated.cell_id, errors="raise").astype(np.int64)
    curated["condition_key"] = curated.condition_label.astype(str).str.lower()
    return curated.loc[curated.condition_key.eq("nt"), ["cell_id", "plate", "well_id"]].drop_duplicates()


def coordinate_table(
    frames: dict[str, pd.DataFrame], module, candidates: dict[str, dict[str, object]],
    representation: str, heldout_well: int, complete_nt: pd.DataFrame,
) -> pd.DataFrame:
    tables = []
    for stage, coordinate in zip(STAGES, COORDINATES):
        frame = frames[stage]
        values = frame[["cell_id", "target"]].rename(columns={"target": coordinate})
        if representation != "raw":
            predicted = fitted_predictions(module, frame, candidates[stage][representation], stage, heldout_well)
            values[coordinate] = values[coordinate] - predicted
        tables.append(values)
    output = complete_nt
    for table in tables:
        output = output.merge(table, on="cell_id", how="left", validate="one_to_one")
    return output.dropna(subset=list(COORDINATES)).copy()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    module = load_sweep_module()
    frames = prepare_stage_frames()
    candidates = {
        "entry": selected_candidates(module, ENTRY_SWEEP),
        "replication": selected_candidates(module, REPLICATION_SWEEP),
        "export": selected_candidates(module, EXPORT_SWEEP),
    }
    complete_nt = complete_nt_cells()
    holdout_wells = sorted(complete_nt.well_id.unique())
    rows = []
    for heldout_well in holdout_wells:
        for representation in ("raw", "one_se", "minimum_error"):
            values = coordinate_table(frames, module, candidates, representation, heldout_well, complete_nt)
            test = values.loc[values.well_id.eq(heldout_well), COORDINATES].to_numpy(float)
            reference = values.loc[values.well_id.ne(heldout_well), COORDINATES].to_numpy(float)
            if len(test) < 10 or len(reference) < 30:
                continue
            cityblock, dependency = calculate_metrics(test, reference)
            rows.append({
                "heldout_well": int(heldout_well),
                "heldout_plate": int(test.shape[0] and values.loc[values.well_id.eq(heldout_well), "plate"].iloc[0]),
                "representation": representation,
                "n_heldout_cells": len(test),
                "n_reference_cells": len(reference),
                "cityblock_energy": cityblock,
                "dependency_tau_distance": dependency,
            })
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "heldout_nt_joint_metric_calibration.csv", index=False)
    summary = results.groupby("representation", as_index=False).agg(
        n_wells=("heldout_well", "nunique"),
        mean_cityblock_energy=("cityblock_energy", "mean"),
        median_cityblock_energy=("cityblock_energy", "median"),
        mean_dependency_tau_distance=("dependency_tau_distance", "mean"),
        median_dependency_tau_distance=("dependency_tau_distance", "median"),
    )
    raw = summary.loc[summary.representation.eq("raw")].iloc[0]
    summary["cityblock_change_vs_raw_pct"] = 100 * (
        summary.mean_cityblock_energy / raw.mean_cityblock_energy - 1
    )
    summary["dependency_change_vs_raw_pct"] = 100 * (
        summary.mean_dependency_tau_distance / raw.mean_dependency_tau_distance - 1
    )
    summary.to_csv(OUT / "heldout_nt_joint_metric_calibration_summary.csv", index=False)

    labels = {
        "raw": "Raw",
        "one_se": "Stage-wise\none-SE",
        "minimum_error": "Stage-wise\nminimum error",
    }
    order = ["raw", "one_se", "minimum_error"]
    colors = {"raw": "#aeb6c1", "one_se": "#4f81a6", "minimum_error": "#d28d40"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=240)
    for axis, column, title in zip(
        axes,
        ["cityblock_energy", "dependency_tau_distance"],
        ["Manhattan full-distance", "Dependency distance"],
    ):
        pivot = results.pivot(index="heldout_well", columns="representation", values=column).reindex(columns=order)
        for _, row in pivot.iterrows():
            axis.plot(range(len(order)), row.to_numpy(float), color="#b9c0c8", linewidth=0.8, alpha=0.8, zorder=1)
        for position, representation in enumerate(order):
            values = pivot[representation].dropna().to_numpy(float)
            axis.scatter(
                np.full(len(values), position), values, s=24, color=colors[representation],
                edgecolor="#263238", linewidth=0.35, zorder=2,
            )
            axis.plot(
                [position - 0.13, position + 0.13], [np.median(values)] * 2,
                color="#263238", linewidth=1.4, zorder=3,
            )
        axis.set_xticks(range(len(order)), [labels[item] for item in order])
        axis.set_title(title)
        axis.set_ylabel("Held-out NT-well distance to remaining NT cells")
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Reference-only calibration of joint timing metrics", y=1.02)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"heldout_nt_joint_metric_calibration.{suffix}", bbox_inches="tight")
    plt.close(fig)

    details = {stage: {name: candidate.name for name, candidate in block.items()} for stage, block in candidates.items()}
    (OUT / "analysis_parameters.json").write_text(json.dumps({
        "scope": "conditional held-out NT-well calibration; no perturbation testing",
        "complete_trajectory_cohort": str(CURATED),
        "entry_reference": "siControl plus siNP",
        "replication_export_reference": "siControl",
        "joint_statistics": {
            "manhattan": "city-block energy",
            "dependency": "L2 distance between the three pairwise Kendall tau-b values",
        },
        "coordinate_definitions": {
            "entry": "acquisition index",
            "replication": "log2(1 + delay in acquisition intervals)",
            "export": "log2(1 + delay in acquisition intervals)",
        },
        "candidate_bundles": details,
        "selection_note": "Stage candidates were fixed from earlier reference-only timing sweeps; this audit does not reselect them within each outer held-out well.",
    }, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
