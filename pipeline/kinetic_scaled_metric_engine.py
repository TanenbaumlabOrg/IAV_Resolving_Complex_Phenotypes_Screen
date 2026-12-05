"""Exploratory comparison of seven complete-trajectory kinetic metrics.

This script is intentionally separate from the validated five-test workflow.
It asks whether pooled perturbation trajectories differ from pooled siControl
trajectories on the corresponding plates after the frozen stage-wise covariate
models have been applied. Entry, replication and export coordinates are put on
a common control-derived robust scale before any multivariate statistic is
calculated.

For each perturbation, the null preserves its observed number of cells from
each plate. Independent pseudo-perturbation and pseudo-reference samples are
drawn from matched siControl cells. The seven metric families are adjusted
separately with Benjamini-Hochberg; they are not combined into a hit call.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import traceback
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf


ROOT = Path(r".")
HERE = ROOT / "pipeline"
CORE_PATH = HERE / "kinetic_stage_tests.py"
OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Pooled_scaled_metric_comparison_complete_n14_boot2000"
)

COORDINATES = ("entry_coordinate", "replication_coordinate", "export_coordinate")
POINT_METRICS = {
    "manhattan_energy": "cityblock",
    "euclidean_energy": "euclidean",
    "chebyshev_energy": "chebyshev",
    "mahalanobis_energy": "mahalanobis",
}
DIVERGENCE_METRICS = (
    "bhattacharyya_distance",
    "kl_perturbation_to_control",
    "jensen_shannon_divergence",
)
METRICS = tuple(POINT_METRICS) + DIVERGENCE_METRICS
EXCLUDED = {"nt", "np", "wt", "3xwt", "bafa", "bafa+nt", "bafa+np"}
MIN_CELLS = 14
N_DRAWS = 2_000
SEED = 20261130
CHUNK = 100
DENSITY_FLOOR = 1e-12


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return (SEED + zlib.crc32(payload)) % (2**32 - 1)


def bh_adjust(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate(
        (ranked * len(values) / np.arange(1, len(values) + 1))[::-1]
    )[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def robust_center_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Control-only median/IQR scaling with a standard-deviation fallback."""
    center = np.nanmedian(values, axis=0)
    scale = np.nanquantile(values, 0.75, axis=0) - np.nanquantile(values, 0.25, axis=0)
    fallback = np.nanstd(values, axis=0, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return center, scale


def kernel_matrix(source: np.ndarray, evaluation: np.ndarray, bandwidth: float) -> np.ndarray:
    squared = cdist(source / bandwidth, evaluation / bandwidth, metric="sqeuclidean")
    return np.exp(-0.5 * squared)


def divergence_statistics(test: np.ndarray, control: np.ndarray, bandwidth: float) -> dict[str, float]:
    """Plug-in KDE divergences integrated over the two empirical supports."""
    evaluation = np.vstack([test, control])
    p = kernel_matrix(test, evaluation, bandwidth).mean(axis=0)
    q = kernel_matrix(control, evaluation, bandwidth).mean(axis=0)
    p = np.maximum(p, DENSITY_FLOOR)
    q = np.maximum(q, DENSITY_FLOOR)
    mixture = 0.5 * (p + q)
    n_test = len(test)
    p_positions = slice(0, n_test)
    q_positions = slice(n_test, len(evaluation))

    kl = float(np.mean(np.log(p[p_positions] / q[p_positions])))
    js = float(
        0.5 * np.mean(np.log(p[p_positions] / mixture[p_positions]))
        + 0.5 * np.mean(np.log(q[q_positions] / mixture[q_positions]))
    )
    ratio = 2.0 * np.sqrt(p * q) / (p + q)
    coefficient = float(
        0.5 * np.mean(ratio[p_positions]) + 0.5 * np.mean(ratio[q_positions])
    )
    return {
        "bhattacharyya_distance": float(
            -np.log(np.clip(coefficient, DENSITY_FLOOR, 1.0))
        ),
        "kl_perturbation_to_control": max(0.0, kl),
        "jensen_shannon_divergence": max(0.0, js),
    }


def bootstrap_indices(
    rng: np.random.Generator,
    control_plates: np.ndarray,
    plate_counts: dict[int, int],
) -> np.ndarray:
    parts = []
    for plate in sorted(plate_counts):
        positions = np.flatnonzero(control_plates == plate)
        if not len(positions):
            raise RuntimeError(f"No siControl cells available on plate {plate}")
        parts.append(rng.choice(positions, size=(N_DRAWS, plate_counts[plate]), replace=True))
    return np.concatenate(parts, axis=1)


def index_counts(indices: np.ndarray, n_values: int) -> np.ndarray:
    counts = np.zeros((len(indices), n_values), dtype=np.float32)
    rows = np.repeat(np.arange(len(indices)), indices.shape[1])
    np.add.at(counts, (rows, indices.ravel()), 1.0)
    counts /= indices.shape[1]
    return counts


def sampled_within_mean(distance: np.ndarray, indices: np.ndarray) -> np.ndarray:
    result = np.empty(len(indices), dtype=float)
    for start in range(0, len(indices), CHUNK):
        take = indices[start : start + CHUNK]
        blocks = distance[take[:, :, None], take[:, None, :]]
        result[start : start + len(take)] = blocks.mean(axis=(1, 2))
    return result


def sampled_row_mean(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.take_along_axis(values, indices, axis=1).mean(axis=1)


def null_divergences(
    kernel_control: np.ndarray,
    q_density: np.ndarray,
    test_indices: np.ndarray,
    reference_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    outputs = {name: np.empty(N_DRAWS, dtype=float) for name in DIVERGENCE_METRICS}
    for start in range(0, N_DRAWS, CHUNK):
        stop = min(start + CHUNK, N_DRAWS)
        take_test = test_indices[start:stop]
        take_reference = reference_indices[start:stop]
        p = np.maximum(kernel_control[take_test].mean(axis=1), DENSITY_FLOOR)
        q = q_density[start:stop]
        mixture = 0.5 * (p + q)

        kl = np.take_along_axis(np.log(p / q), take_test, axis=1).mean(axis=1)
        js_p = np.take_along_axis(np.log(p / mixture), take_test, axis=1).mean(axis=1)
        js_q = np.take_along_axis(np.log(q / mixture), take_reference, axis=1).mean(axis=1)
        ratio = 2.0 * np.sqrt(p * q) / (p + q)
        bc_p = np.take_along_axis(ratio, take_test, axis=1).mean(axis=1)
        bc_q = np.take_along_axis(ratio, take_reference, axis=1).mean(axis=1)

        outputs["kl_perturbation_to_control"][start:stop] = np.maximum(0.0, kl)
        outputs["jensen_shannon_divergence"][start:stop] = np.maximum(
            0.0, 0.5 * (js_p + js_q)
        )
        outputs["bhattacharyya_distance"][start:stop] = -np.log(
            np.clip(0.5 * (bc_p + bc_q), DENSITY_FLOOR, 1.0)
        )
    return outputs


@dataclass
class PlateSetCache:
    plates: tuple[int, ...]
    control_scaled: np.ndarray
    control_plates: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    bandwidth: float
    reference_indices: np.ndarray
    reference_weights: np.ndarray
    point_distances: dict[str, np.ndarray]
    reference_cross: dict[str, np.ndarray]
    reference_within: dict[str, np.ndarray]
    kernel_control: np.ndarray
    q_density: np.ndarray


def make_cache(control: pd.DataFrame, plates: tuple[int, ...], seed_label: str) -> PlateSetCache:
    values = control.loc[:, COORDINATES].to_numpy(float)
    center, scale = robust_center_scale(values)
    scaled = (values - center) / scale
    plate_vector = control.plate.to_numpy(int)
    reference_counts = {
        int(plate): int(np.count_nonzero(plate_vector == plate)) for plate in plates
    }
    rng = np.random.default_rng(stable_seed(seed_label, "reference", *plates))
    reference_indices = bootstrap_indices(rng, plate_vector, reference_counts)
    reference_weights = index_counts(reference_indices, len(scaled))

    precision = LedoitWolf().fit(scaled).precision_
    point_distances = {
        "manhattan_energy": cdist(scaled, scaled, metric="cityblock"),
        "euclidean_energy": cdist(scaled, scaled, metric="euclidean"),
        "chebyshev_energy": cdist(scaled, scaled, metric="chebyshev"),
        "mahalanobis_energy": cdist(scaled, scaled, metric="mahalanobis", VI=precision),
    }
    reference_cross = {}
    reference_within = {}
    for name, distance in point_distances.items():
        cross = reference_weights @ distance.T
        reference_cross[name] = cross
        reference_within[name] = np.sum(reference_weights * cross, axis=1)

    bandwidth = float(np.clip(0.75 * len(scaled) ** (-1.0 / 7.0), 0.30, 0.80))
    kernel_control = kernel_matrix(scaled, scaled, bandwidth)
    q_density = np.maximum(reference_weights @ kernel_control, DENSITY_FLOOR)
    return PlateSetCache(
        plates=plates,
        control_scaled=scaled,
        control_plates=plate_vector,
        center=center,
        scale=scale,
        bandwidth=bandwidth,
        reference_indices=reference_indices,
        reference_weights=reference_weights,
        point_distances=point_distances,
        reference_cross=reference_cross,
        reference_within=reference_within,
        kernel_control=kernel_control,
        q_density=q_density,
    )


def evaluate_case(
    condition: str,
    test: pd.DataFrame,
    cache: PlateSetCache,
    seed_label: str,
) -> list[dict[str, object]]:
    test_values = test.loc[:, COORDINATES].to_numpy(float)
    test_scaled = (test_values - cache.center) / cache.scale
    plate_counts = {
        int(plate): int(count) for plate, count in test.groupby("plate").size().items()
    }
    rng = np.random.default_rng(stable_seed(seed_label, condition, *cache.plates))
    test_indices = bootstrap_indices(rng, cache.control_plates, plate_counts)

    precision = LedoitWolf().fit(cache.control_scaled).precision_
    observed_distances = {
        "manhattan_energy": (
            cdist(test_scaled, cache.control_scaled, metric="cityblock"),
            cdist(test_scaled, test_scaled, metric="cityblock"),
        ),
        "euclidean_energy": (
            cdist(test_scaled, cache.control_scaled, metric="euclidean"),
            cdist(test_scaled, test_scaled, metric="euclidean"),
        ),
        "chebyshev_energy": (
            cdist(test_scaled, cache.control_scaled, metric="chebyshev"),
            cdist(test_scaled, test_scaled, metric="chebyshev"),
        ),
        "mahalanobis_energy": (
            cdist(test_scaled, cache.control_scaled, metric="mahalanobis", VI=precision),
            cdist(test_scaled, test_scaled, metric="mahalanobis", VI=precision),
        ),
    }
    observed: dict[str, float] = {}
    nulls: dict[str, np.ndarray] = {}
    for name, (cross, within_test) in observed_distances.items():
        observed[name] = float(
            max(
                0.0,
                2.0 * cross.mean() - within_test.mean() - cache.point_distances[name].mean(),
            )
        )
        null_within = sampled_within_mean(cache.point_distances[name], test_indices)
        null_cross = sampled_row_mean(cache.reference_cross[name], test_indices)
        nulls[name] = np.maximum(
            0.0,
            2.0 * null_cross - null_within - cache.reference_within[name],
        )

    observed.update(divergence_statistics(test_scaled, cache.control_scaled, cache.bandwidth))
    nulls.update(
        null_divergences(
            cache.kernel_control,
            cache.q_density,
            test_indices,
            cache.reference_indices,
        )
    )

    rows = []
    for metric in METRICS:
        null = nulls[metric]
        statistic = observed[metric]
        p_value = float((np.count_nonzero(null >= statistic - 1e-12) + 1) / (N_DRAWS + 1))
        rows.append(
            {
                "condition": condition.upper(),
                "metric": metric,
                "n_cells": len(test),
                "n_plates": len(plate_counts),
                "plates": ";".join(map(str, sorted(plate_counts))),
                "cells_per_plate": ";".join(
                    f"{plate}:{plate_counts[plate]}" for plate in sorted(plate_counts)
                ),
                "n_matched_control_cells": len(cache.control_scaled),
                "kde_bandwidth": cache.bandwidth,
                "statistic": statistic,
                "null_mean": float(np.mean(null)),
                "null_median": float(np.median(null)),
                "null_sd": float(np.std(null, ddof=1)),
                "null_q95": float(np.quantile(null, 0.95)),
                "p_empirical": p_value,
            }
        )
    return rows


def build_adjusted_complete():
    core = load_module("hierarchical_five_timing_core", CORE_PATH)
    calibration = core.load_calibration_module()
    sweep_module = calibration.load_sweep_module()
    stages, candidates = core.stage_tables(calibration, sweep_module)
    complete = core.joint_table(stages)
    rename = {f"{coordinate}_adjusted": coordinate for coordinate in COORDINATES}
    columns = ["cell_id", "plate", "well_id", "condition_key", *rename]
    complete = complete.loc[:, columns].rename(columns=rename)
    complete["condition_key"] = complete.condition_key.astype(str).str.lower()
    complete = complete.replace([np.inf, -np.inf], np.nan).dropna(subset=list(COORDINATES))
    return complete, candidates, core, calibration, sweep_module


def run_perturbations(complete: pd.DataFrame) -> pd.DataFrame:
    controls = complete.loc[complete.condition_key.eq("nt")].copy()
    perturbations = complete.loc[~complete.condition_key.isin(EXCLUDED)].copy()
    eligible = {
        condition: block
        for condition, block in perturbations.groupby("condition_key", sort=True)
        if len(block) >= MIN_CELLS
    }
    grouped: dict[tuple[int, ...], list[tuple[str, pd.DataFrame]]] = {}
    for condition, block in eligible.items():
        plates = tuple(sorted(map(int, block.plate.unique())))
        grouped.setdefault(plates, []).append((condition, block))

    rows: list[dict[str, object]] = []
    total = sum(map(len, grouped.values()))
    done = 0
    for plates, cases in sorted(grouped.items()):
        matched = controls.loc[controls.plate.isin(plates)].copy()
        cache = make_cache(matched, plates, "perturbation")
        print(
            f"PLATE_SET plates={plates} conditions={len(cases)} controls={len(matched)}",
            flush=True,
        )
        for condition, block in cases:
            rows.extend(evaluate_case(condition, block, cache, "perturbation"))
            done += 1
            if done % 5 == 0 or done == total:
                print(f"PROGRESS perturbations={done}/{total}", flush=True)
        del cache

    result = pd.DataFrame(rows)
    result["q_bh"] = np.nan
    result["rank_within_metric"] = np.nan
    for metric, positions in result.groupby("metric").groups.items():
        positions = np.asarray(list(positions), dtype=int)
        result.loc[positions, "q_bh"] = bh_adjust(
            result.loc[positions, "p_empirical"].to_numpy(float)
        )
        result.loc[positions, "rank_within_metric"] = (
            result.loc[positions, "p_empirical"].rank(method="min").to_numpy(float)
        )
    result["rank_within_metric"] = result.rank_within_metric.astype(int)
    return result.sort_values(["metric", "p_empirical", "condition"]).reset_index(drop=True)


def run_heldout_controls(calibration, sweep_module) -> pd.DataFrame:
    """Outer-held-out siControl-well calibration of all seven statistics."""
    frames = calibration.prepare_stage_frames()
    candidates = {
        "entry": calibration.selected_candidates(sweep_module, calibration.ENTRY_SWEEP),
        "replication": calibration.selected_candidates(sweep_module, calibration.REPLICATION_SWEEP),
        "export": calibration.selected_candidates(sweep_module, calibration.EXPORT_SWEEP),
    }
    complete_nt = calibration.complete_nt_cells()
    rows: list[dict[str, object]] = []
    for heldout_well in sorted(complete_nt.well_id.unique()):
        values = calibration.coordinate_table(
            frames,
            sweep_module,
            candidates,
            "one_se",
            int(heldout_well),
            complete_nt,
        )
        test = values.loc[values.well_id.eq(heldout_well)].copy()
        if test.empty:
            continue
        plate = int(test.plate.iloc[0])
        reference = values.loc[
            values.plate.eq(plate) & values.well_id.ne(heldout_well)
        ].copy()
        if len(test) < MIN_CELLS or len(reference) < MIN_CELLS:
            continue
        cache = make_cache(reference, (plate,), f"heldout_{heldout_well}")
        case_rows = evaluate_case(
            f"NT_well_{heldout_well}", test, cache, f"heldout_{heldout_well}"
        )
        for row in case_rows:
            row["heldout_well"] = int(heldout_well)
            row["heldout_plate"] = plate
        rows.extend(case_rows)
        print(
            f"HELDOUT_CONTROL well={heldout_well} plate={plate} "
            f"test={len(test)} reference={len(reference)}",
            flush=True,
        )
    result = pd.DataFrame(rows)
    result["q_bh"] = np.nan
    for metric, positions in result.groupby("metric").groups.items():
        positions = np.asarray(list(positions), dtype=int)
        result.loc[positions, "q_bh"] = bh_adjust(
            result.loc[positions, "p_empirical"].to_numpy(float)
        )
    return result.sort_values(["metric", "p_empirical", "condition"]).reset_index(drop=True)


def write_outputs(
    perturbations: pd.DataFrame,
    heldout: pd.DataFrame,
    candidates: dict[str, object],
    elapsed: float,
) -> None:
    perturbations.to_csv(OUT / "pooled_scaled_metric_comparison_n14.csv", index=False)
    heldout.to_csv(OUT / "heldout_siControl_metric_calibration.csv", index=False)

    summary = (
        perturbations.groupby("metric", sort=False)
        .agg(
            n_conditions=("condition", "size"),
            minimum_p=("p_empirical", "min"),
            minimum_q=("q_bh", "min"),
            raw_p_lt_0p05=("p_empirical", lambda values: int((values < 0.05).sum())),
            bh_q_lt_0p05=("q_bh", lambda values: int((values < 0.05).sum())),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "summary.csv", index=False)

    calibration_summary = (
        heldout.groupby("metric", sort=False)
        .agg(
            n_heldout_wells=("heldout_well", "nunique"),
            raw_p_lt_0p05=("p_empirical", lambda values: int((values < 0.05).sum())),
            bh_q_lt_0p05=("q_bh", lambda values: int((values < 0.05).sum())),
            median_p=("p_empirical", "median"),
            minimum_p=("p_empirical", "min"),
        )
        .reset_index()
    )
    calibration_summary.to_csv(OUT / "heldout_siControl_metric_calibration_summary.csv", index=False)

    raw_membership = perturbations.assign(hit=perturbations.p_empirical.lt(0.05)).pivot(
        index="condition", columns="metric", values="hit"
    )
    raw_membership.to_csv(OUT / "raw_p_lt_0p05_membership.csv")
    raw_membership.astype(int).T.dot(raw_membership.astype(int)).to_csv(
        OUT / "raw_p_lt_0p05_overlap_counts.csv"
    )

    specification = {
        "status": "exploratory; does not modify the validated five-test workflow",
        "minimum_complete_trajectories": MIN_CELLS,
        "resampling_draws": N_DRAWS,
        "tested_population": "complete covariate-adjusted trajectories pooled across perturbation wells",
        "reference_population": "siControl trajectories pooled from the perturbation's plates",
        "scaling": "per comparison, control-only median centering and IQR scaling; SD fallback",
        "null": (
            "independent pseudo-perturbation and pseudo-reference samples from matched siControl; "
            "the perturbation and reference plate compositions and sample sizes are preserved"
        ),
        "metrics": {
            "manhattan_energy": "cumulative stage-wise displacement (city-block energy)",
            "euclidean_energy": "overall joint displacement (Euclidean energy)",
            "chebyshev_energy": "largest single-stage alteration (Chebyshev energy)",
            "mahalanobis_energy": "joint displacement relative to control covariance (Ledoit-Wolf precision)",
            "bhattacharyya_distance": "loss of KDE distribution overlap",
            "kl_perturbation_to_control": "directional KDE divergence from perturbation to control",
            "jensen_shannon_divergence": "symmetric bounded KDE divergence",
        },
        "kde": {
            "kernel": "isotropic Gaussian after robust scaling",
            "bandwidth": "control-only Scott rule in 3D, clipped to 0.30-0.80 robust units",
            "integration": "plug-in expectation over empirical component centers",
            "density_floor": DENSITY_FLOOR,
        },
        "multiple_testing": "Benjamini-Hochberg separately within each metric family",
        "family_combination": "none; no union hit call is made",
        "resolution_note": (
            "with 2,000 draws, the conservative minimum p-value is 1/2001; "
            "this exploratory run may be unable to cross BH q<0.05 for approximately 105 tests"
        ),
        "heldout_control_calibration": (
            "each siControl well is excluded while stage-wise covariate models are refit; "
            "the held-out well is then compared with the other siControl well on its plate"
        ),
        "frozen_covariate_candidates": {
            stage: candidate.name for stage, candidate in candidates.items()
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
                "elapsed_seconds": elapsed,
                "source_script": str(Path(__file__).resolve()),
                "output_directory": str(OUT),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\nPERTURBATION SUMMARY", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("\nHELD-OUT CONTROL SUMMARY", flush=True)
    print(calibration_summary.to_string(index=False), flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    running = {
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "resampling_draws": N_DRAWS,
        "source_script": str(Path(__file__).resolve()),
        "output_directory": str(OUT),
    }
    (OUT / "run_metadata.json").write_text(
        json.dumps(running, indent=2) + "\n", encoding="utf-8"
    )
    try:
        complete, candidates, core, calibration, sweep_module = build_adjusted_complete()
        print(
            f"COMPLETE_TRAJECTORIES rows={len(complete)} conditions={complete.condition_key.nunique()}",
            flush=True,
        )
        perturbations = run_perturbations(complete)
        heldout = run_heldout_controls(calibration, sweep_module)
        write_outputs(
            perturbations,
            heldout,
            candidates,
            time.perf_counter() - started,
        )
    except BaseException as error:
        failed = dict(running)
        failed.update(
            {
                "status": "failed",
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.perf_counter() - started,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": traceback.format_exc(),
            }
        )
        (OUT / "run_metadata.json").write_text(
            json.dumps(failed, indent=2) + "\n", encoding="utf-8"
        )
        raise


if __name__ == "__main__":
    main()
