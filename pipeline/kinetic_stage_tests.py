"""Well-aware, plate-matched tests of five continuous kinetic phenotypes.

Covariate *selection* is frozen from the reference-only sweep.  Model
parameters are refitted here on the applicable reference cells.  Each
perturbation is compared with the NT wells on its matching plates.  Whole
reference wells are the upper resampling unit; cells are resampled only
within a selected well to match the tested support.  Consequently, cells
improve precision but do not become independent biological replicates.

The stage tests use univariate energy distance for entry timing, replication
delay, and export delay.  The joint tests use all cells with complete timing
coordinates, without the route-analysis curation: (i) city-block energy in
the three-dimensional timing space and (ii) the distance between the three
Kendall tau-b dependency vectors.  Stage tests are eligible at >=20 cells in
the relevant stage; joint tests require >=20 complete trajectories.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau


ROOT = Path(r".")
CODE_DIR = ROOT / "pipeline"
CALIBRATION = CODE_DIR / "kinetic_reference_calibration.py"
OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Hierarchical_five_timing_tests_complete_n20"
)
STAGES = ("entry", "replication", "export")
COORDINATES = ("entry_coordinate", "replication_coordinate", "export_coordinate")
EXCLUDED = {"nt", "np", "wt", "3xwt", "bafa", "bafa+nt", "bafa+np"}
MIN_CELLS = 20
N_BOOTSTRAPS = 20_000
SEED = 20261127
CHUNK = 100


def load_calibration_module():
    spec = importlib.util.spec_from_file_location("joint_timing_calibration", CALIBRATION)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bh_adjust(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate((ranked * len(values) / np.arange(1, len(values) + 1))[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return (SEED + zlib.crc32(payload)) % (2**32 - 1)


def off_diagonal_mean(matrix: np.ndarray) -> float:
    n = matrix.shape[0]
    if n < 2:
        return np.nan
    return float((matrix.sum() - np.trace(matrix)) / (n * (n - 1)))


def energy_u(values: np.ndarray, reference: np.ndarray, metric: str) -> float:
    return float(
        2.0 * cdist(values, reference, metric=metric).mean()
        - off_diagonal_mean(cdist(values, values, metric=metric))
        - off_diagonal_mean(cdist(reference, reference, metric=metric))
    )


def tau_vector(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            kendalltau(values[:, 0], values[:, 1], variant="b").statistic,
            kendalltau(values[:, 0], values[:, 2], variant="b").statistic,
            kendalltau(values[:, 1], values[:, 2], variant="b").statistic,
        ],
        dtype=float,
    )


def metric_against_references(
    values: np.ndarray, references: list[np.ndarray], metric_name: str, distance: str
) -> float:
    if metric_name == "dependency":
        value_tau = tau_vector(values)
        return float(np.mean([np.linalg.norm(value_tau - tau_vector(reference)) for reference in references]))
    return float(np.mean([energy_u(values, reference, distance) for reference in references]))


def simulate_null(
    sources: list[np.ndarray],
    references: list[np.ndarray],
    n_cells: int,
    metric_name: str,
    distance: str,
    seed: int,
) -> np.ndarray:
    """Plate-matched hierarchical null: select a reference well, then cells."""
    rng = np.random.default_rng(seed)
    source_choices = rng.integers(0, len(sources), size=N_BOOTSTRAPS)
    result = np.empty(N_BOOTSTRAPS, dtype=float)
    if metric_name == "dependency":
        reference_taus = [tau_vector(reference) for reference in references]
        for source_index, source in enumerate(sources):
            positions = np.flatnonzero(source_choices == source_index)
            for start in range(0, len(positions), CHUNK):
                take = positions[start : start + CHUNK]
                sampled = rng.integers(0, len(source), size=(len(take), n_cells))
                for position, indices in zip(take, sampled, strict=True):
                    sampled_tau = tau_vector(source[indices])
                    result[position] = float(np.mean([np.linalg.norm(sampled_tau - tau) for tau in reference_taus]))
        return result

    for source_index, source in enumerate(sources):
        positions = np.flatnonzero(source_choices == source_index)
        if not len(positions):
            continue
        source_distance = cdist(source, source, metric=distance)
        reference_parts = [
            (cdist(source, reference, metric=distance), off_diagonal_mean(cdist(reference, reference, metric=distance)))
            for reference in references
        ]
        for start in range(0, len(positions), CHUNK):
            take = positions[start : start + CHUNK]
            indices = rng.integers(0, len(source), size=(len(take), n_cells))
            within_blocks = source_distance[indices[:, :, None], indices[:, None, :]]
            within = (within_blocks.sum(axis=(1, 2)) - np.trace(within_blocks, axis1=1, axis2=2)) / (
                n_cells * (n_cells - 1)
            )
            terms = []
            for source_reference, reference_within in reference_parts:
                cross = source_reference[indices].mean(axis=(1, 2))
                terms.append(2.0 * cross - within - reference_within)
            result[take] = np.mean(np.vstack(terms), axis=0)
    return result


def candidate_bundles(calibration, sweep_module) -> dict[str, object]:
    return {
        "entry": calibration.selected_candidates(sweep_module, calibration.ENTRY_SWEEP)["one_se"],
        "replication": calibration.selected_candidates(sweep_module, calibration.REPLICATION_SWEEP)["one_se"],
        "export": calibration.selected_candidates(sweep_module, calibration.EXPORT_SWEEP)["one_se"],
    }


def full_predictions(calibration, sweep_module, frame: pd.DataFrame, candidate, stage: str) -> np.ndarray:
    """Refit frozen covariate family on this run's references; no outcome selection."""
    features = list(candidate.features)
    valid = frame[features + ["target"]].notna().all(axis=1).to_numpy()
    reference = calibration.reference_mask(stage, frame) & valid
    wells = frame.well_id.to_numpy(int)
    plates = frame.plate.to_numpy(int)
    y = frame.target.to_numpy(float)
    model = sweep_module.fit_estimator(candidate, frame.loc[reference, features].to_numpy(float), y[reference], wells[reference])
    train_prediction = model.predict(frame.loc[reference, features].to_numpy(float))
    offsets, fallback = sweep_module.estimate_offsets(
        y[reference], train_prediction, plates[reference], wells[reference]
    )
    predictable = frame[features].notna().all(axis=1).to_numpy()
    prediction = np.full(len(frame), np.nan)
    prediction[predictable] = sweep_module.apply_offsets(
        model.predict(frame.loc[predictable, features].to_numpy(float)),
        plates[predictable],
        offsets,
        fallback,
    )
    return prediction


def stage_tables(calibration, sweep_module) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    frames = calibration.prepare_stage_frames()
    candidates = candidate_bundles(calibration, sweep_module)
    result = {}
    for stage, frame in frames.items():
        table = frame[["cell_id", "plate", "well_id", "condition_key", "target"]].copy()
        table["raw"] = table["target"]
        table["adjusted"] = table["target"] - full_predictions(
            calibration, sweep_module, frame, candidates[stage], stage
        )
        table = table.replace([np.inf, -np.inf], np.nan).dropna(subset=["raw", "adjusted"])
        result[stage] = table
    return result, candidates


def joint_table(stages: dict[str, pd.DataFrame]) -> pd.DataFrame:
    first = stages["entry"][["cell_id", "plate", "well_id", "condition_key"]].copy()
    output = first
    for stage, coordinate in zip(STAGES, COORDINATES, strict=True):
        table = stages[stage][["cell_id", "raw", "adjusted"]].rename(
            columns={"raw": f"{coordinate}_raw", "adjusted": f"{coordinate}_adjusted"}
        )
        output = output.merge(table, on="cell_id", how="inner", validate="one_to_one")
    return output


def plate_references(data: pd.DataFrame, value_columns: list[str]) -> dict[int, list[np.ndarray]]:
    refs: dict[int, list[np.ndarray]] = {}
    for plate, block in data.loc[data.condition_key.eq("nt")].groupby("plate"):
        wells = [well[value_columns].to_numpy(float) for _, well in block.groupby("well_id") if len(well) >= 2]
        if len(wells) == 2:
            refs[int(plate)] = wells
    return refs


def run_one_test(
    data: pd.DataFrame,
    value_columns: list[str],
    metric_name: str,
    distance: str,
    test_name: str,
) -> pd.DataFrame:
    refs = plate_references(data, value_columns)
    cache: dict[tuple[int, int, str], np.ndarray] = {}
    rows = []
    candidates = data.loc[~data.condition_key.isin(EXCLUDED)].copy()
    for condition, block in candidates.groupby("condition_key", sort=True):
        components, nulls, details = [], [], []
        for plate, replicate in block.groupby("plate", sort=True):
            values = replicate[value_columns].to_numpy(float)
            if len(values) < 2 or int(plate) not in refs:
                continue
            observed = metric_against_references(values, refs[int(plate)], metric_name, distance)
            key = (int(plate), len(values), metric_name)
            if key not in cache:
                cache[key] = simulate_null(
                    refs[int(plate)],
                    refs[int(plate)],
                    len(values),
                    metric_name,
                    distance,
                    stable_seed(test_name, *key),
                )
            components.append(observed)
            nulls.append(cache[key])
            details.append({"plate": int(plate), "n_cells": len(values), "statistic": observed})
        n_cells = int(sum(item["n_cells"] for item in details))
        if n_cells < MIN_CELLS or len(components) < 2:
            continue
        observed = float(np.mean(components))
        null = np.mean(np.vstack(nulls), axis=0)
        p_empirical = float((np.count_nonzero(null >= observed - 1e-12) + 1) / (N_BOOTSTRAPS + 1))
        rows.append(
            {
                "condition": condition.upper(),
                "n_cells": n_cells,
                "n_replicates": len(components),
                "statistic": observed,
                "null_median": float(np.median(null)),
                "excess_over_null": observed - float(np.median(null)),
                "p_empirical": p_empirical,
                "replicate_details": json.dumps(details, separators=(",", ":")),
            }
        )
    result = pd.DataFrame(rows).sort_values(["p_empirical", "condition"]).reset_index(drop=True)
    result["q_bh"] = bh_adjust(result.p_empirical.to_numpy())
    result["test"] = test_name
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    calibration = load_calibration_module()
    sweep_module = calibration.load_sweep_module()
    stages, candidates = stage_tables(calibration, sweep_module)
    outputs = []
    for stage in STAGES:
        for representation in ("raw", "adjusted"):
            table = stages[stage][["plate", "well_id", "condition_key", representation]].rename(columns={representation: "value"})
            outputs.append(
                run_one_test(table, ["value"], "energy", "euclidean", f"{stage}_{representation}")
            )

    complete = joint_table(stages)
    for representation in ("raw", "adjusted"):
        values = [f"{coordinate}_{representation}" for coordinate in COORDINATES]
        table = complete[["plate", "well_id", "condition_key", *values]].rename(
            columns=dict(zip(values, COORDINATES, strict=True))
        )
        outputs.append(run_one_test(table, list(COORDINATES), "energy", "cityblock", f"manhattan_{representation}"))
        outputs.append(run_one_test(table, list(COORDINATES), "dependency", "euclidean", f"dependency_{representation}"))

    results = pd.concat(outputs, ignore_index=True)
    results.to_csv(OUT / "hierarchical_five_timing_tests_n20.csv", index=False)
    config = {
        "minimum_cells": MIN_CELLS,
        "bootstrap_draws": N_BOOTSTRAPS,
        "reference_for_inference": "plate-matched siControl wells only",
        "covariate_selection": "frozen one-standard-error candidates from reference-only sweep",
        "parameter_fitting": "refit on current reference cells; control validation should hold out evaluated well",
        "stage_tests": "univariate energy distance",
        "joint_tests": {
            "manhattan": "city-block energy distance using all complete trajectories",
            "dependency": "L2 distance between three Kendall tau-b association vectors using all complete trajectories",
        },
        "replicate_handling": "equal-weight mean across replicate wells; null samples control wells first, then cells",
        "eligibility": ">=20 relevant cells and >=2 informative replicate wells",
        "candidates": {stage: candidate.name for stage, candidate in candidates.items()},
    }
    (OUT / "analysis_specification.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    summary = (
        results.groupby("test", sort=False)
        .agg(n_conditions=("condition", "size"), min_p=("p_empirical", "min"), bh_hits=("q_bh", lambda x: int((x < 0.05).sum())))
        .reset_index()
    )
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
