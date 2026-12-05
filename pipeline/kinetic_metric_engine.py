"""Route-eligible comparison of multivariate infection timing distributions.

This exploratory analysis uses exactly the successful-cell cohort retained for
the six-class route analysis. It does not use class labels. Instead, it tests
the three continuous, covariate-adjusted timing coordinates with four energy
distances and a stabilized Bhattacharyya distance.

Two reference schemes are reported separately:

1. pooled matched plates: perturbation cells are pooled across replicates and
   compared with siControl cells pooled only from the same plates;
2. direct plate matching: each replicate is compared with siControl cells on
   its own plate, then informative plate statistics are averaged equally.

All null draws contrast distinct siControl wells. This preserves real
well-to-well variation and avoids treating a resample from one pooled control
distribution as an independent well. The Bhattacharyya estimator uses
leave-one-out Gaussian KDE with the control-calibrated three-fold bandwidth.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import traceback
import zlib
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf


ROOT = Path(r".")
HERE = ROOT / "pipeline"
BASE_PATH = HERE / "kinetic_scaled_metric_engine.py"
CURATED = ROOT / (
    "artifacts/figure_5/class_analysis/tables/"
    "curated6_success_cells_exportp075_oldroute1_removed.csv"
)
OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Route_eligible_metric_comparison_n14_boot2000_wellaware"
)

COORDINATES = ("entry_coordinate", "replication_coordinate", "export_coordinate")
ENERGY_METRICS = {
    "manhattan_energy": "cityblock",
    "euclidean_energy": "euclidean",
    "chebyshev_energy": "chebyshev",
    "mahalanobis_energy": "mahalanobis",
}
BHATTACHARYYA = "bhattacharyya_loo_kde_h3"
METRICS = (*ENERGY_METRICS, BHATTACHARYYA)
EXCLUDED = {"nt", "np", "wt", "3xwt", "bafa", "bafa+nt", "bafa+np"}
MIN_TOTAL_CELLS = 14
MIN_DIRECT_CELLS_PER_PLATE = 2
N_DRAWS = 2_000
SEED = 20261130
FLOOR = 1e-12
BHATTACHARYYA_BANDWIDTH_MULTIPLIER = 3.0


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
    center = np.nanmedian(values, axis=0)
    scale = np.nanquantile(values, 0.75, axis=0) - np.nanquantile(values, 0.25, axis=0)
    fallback = np.nanstd(values, axis=0, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return center, scale


def off_diagonal_mean(matrix: np.ndarray) -> float:
    n = len(matrix)
    if n < 2:
        return np.nan
    return float((matrix.sum() - np.trace(matrix)) / (n * (n - 1)))


def energy_distance(
    left: np.ndarray,
    right: np.ndarray,
    metric: str,
    precision: np.ndarray | None = None,
) -> float:
    kwargs = {"VI": precision} if metric == "mahalanobis" else {}
    cross = cdist(left, right, metric=metric, **kwargs).mean()
    within_left = off_diagonal_mean(cdist(left, left, metric=metric, **kwargs))
    within_right = off_diagonal_mean(cdist(right, right, metric=metric, **kwargs))
    return float(max(0.0, 2.0 * cross - within_left - within_right))


def bhattacharyya_loo(left: np.ndarray, right: np.ndarray, bandwidth: float) -> float:
    """Symmetric empirical Bhattacharyya distance using leave-one-out KDE."""
    n_left, n_right = len(left), len(right)
    if n_left < 2 or n_right < 2:
        return np.nan
    squared_ll = cdist(left / bandwidth, left / bandwidth, metric="sqeuclidean")
    squared_lr = cdist(left / bandwidth, right / bandwidth, metric="sqeuclidean")
    squared_rr = cdist(right / bandwidth, right / bandwidth, metric="sqeuclidean")
    k_ll = np.exp(-0.5 * squared_ll)
    k_lr = np.exp(-0.5 * squared_lr)
    k_rr = np.exp(-0.5 * squared_rr)
    p_left = np.maximum((k_ll.sum(axis=1) - 1.0) / (n_left - 1), FLOOR)
    q_left = np.maximum(k_lr.mean(axis=1), FLOOR)
    p_right = np.maximum(k_lr.mean(axis=0), FLOOR)
    q_right = np.maximum((k_rr.sum(axis=1) - 1.0) / (n_right - 1), FLOOR)
    bridge_left = 2.0 * np.sqrt(p_left * q_left) / (p_left + q_left)
    bridge_right = 2.0 * np.sqrt(p_right * q_right) / (p_right + q_right)
    coefficient = 0.5 * bridge_left.mean() + 0.5 * bridge_right.mean()
    return float(-np.log(np.clip(coefficient, FLOOR, 1.0)))


class FixedTransform:
    def __init__(self, reference: np.ndarray, n_test: int):
        self.center, self.scale = robust_center_scale(reference)
        scaled_reference = (reference - self.center) / self.scale
        self.precision = LedoitWolf().fit(scaled_reference).precision_
        n_effective = min(n_test, len(reference))
        base = float(np.clip(0.75 * n_effective ** (-1.0 / 7.0), 0.30, 0.80))
        self.bandwidth = BHATTACHARYYA_BANDWIDTH_MULTIPLIER * base

    def apply(self, values: np.ndarray) -> np.ndarray:
        return (values - self.center) / self.scale


def statistics(
    left: np.ndarray,
    right: np.ndarray,
    transform: FixedTransform,
) -> dict[str, float]:
    left_scaled = transform.apply(left)
    right_scaled = transform.apply(right)
    output = {
        name: energy_distance(
            left_scaled,
            right_scaled,
            metric,
            transform.precision if metric == "mahalanobis" else None,
        )
        for name, metric in ENERGY_METRICS.items()
    }
    output[BHATTACHARYYA] = bhattacharyya_loo(
        left_scaled, right_scaled, transform.bandwidth
    )
    return output


def route_adjusted_table() -> tuple[pd.DataFrame, dict[str, object], dict[str, int]]:
    base = load_module("route_metric_base", BASE_PATH)
    complete, candidates, _, _, _ = base.build_adjusted_complete()
    curated = pd.read_csv(CURATED)
    curated["cell_id"] = pd.to_numeric(curated.cell_id, errors="raise").astype(np.int64)
    curated["route_condition_key"] = curated.condition_label_lower.astype(str).str.lower()
    mask = curated[["cell_id", "route_condition_key"]].drop_duplicates("cell_id")
    merged = mask.merge(complete, on="cell_id", how="left", validate="one_to_one")
    missing = int(merged.loc[:, list(COORDINATES)].isna().any(axis=1).sum())
    merged = merged.dropna(subset=list(COORDINATES)).copy()
    mismatch = merged.route_condition_key.ne(merged.condition_key).sum()
    if mismatch:
        raise RuntimeError(f"{mismatch} route/cohort condition labels disagree")
    audit = {
        "curated_rows": int(len(mask)),
        "adjusted_route_rows": int(len(merged)),
        "missing_adjusted_coordinates": missing,
    }
    return merged, candidates, audit


def control_wells(controls: pd.DataFrame) -> dict[int, list[np.ndarray]]:
    output: dict[int, list[np.ndarray]] = {}
    for plate, plate_block in controls.groupby("plate", sort=True):
        wells = [
            block.loc[:, COORDINATES].to_numpy(float)
            for _, block in plate_block.groupby("well_id", sort=True)
        ]
        if len(wells) < 2:
            raise RuntimeError(f"Plate {plate} has fewer than two route-eligible NT wells")
        output[int(plate)] = wells
    return output


def sample_distinct_wells(
    rng: np.random.Generator,
    wells: list[np.ndarray],
    n_left: int,
    n_right: int,
) -> tuple[np.ndarray, np.ndarray]:
    order = rng.choice(len(wells), size=2, replace=False)
    left_source, right_source = wells[int(order[0])], wells[int(order[1])]
    left = left_source[rng.integers(0, len(left_source), size=n_left)]
    right = right_source[rng.integers(0, len(right_source), size=n_right)]
    return left, right


def empirical_rows(
    condition: str,
    scheme: str,
    observed: dict[str, float],
    nulls: dict[str, np.ndarray],
    details: dict[str, object],
) -> list[dict[str, object]]:
    rows = []
    for metric in METRICS:
        null = nulls[metric]
        statistic = observed[metric]
        p_value = (np.count_nonzero(null >= statistic - 1e-12) + 1) / (N_DRAWS + 1)
        rows.append(
            {
                "condition": condition.upper(),
                "reference_scheme": scheme,
                "metric": metric,
                **details,
                "statistic": statistic,
                "null_mean": float(np.mean(null)),
                "null_median": float(np.median(null)),
                "null_sd": float(np.std(null, ddof=1)),
                "null_q95": float(np.quantile(null, 0.95)),
                "p_empirical": float(p_value),
            }
        )
    return rows


def evaluate_pooled(
    condition: str,
    block: pd.DataFrame,
    controls: pd.DataFrame,
    wells_by_plate: dict[int, list[np.ndarray]],
) -> list[dict[str, object]]:
    plate_counts = {int(k): int(v) for k, v in block.groupby("plate").size().items()}
    plates = tuple(sorted(plate_counts))
    reference = controls.loc[controls.plate.isin(plates), COORDINATES].to_numpy(float)
    test = block.loc[:, COORDINATES].to_numpy(float)
    reference_counts = {
        plate: int(controls.plate.eq(plate).sum()) for plate in plates
    }
    transform = FixedTransform(reference, len(test))
    observed = statistics(test, reference, transform)
    nulls = {metric: np.empty(N_DRAWS, dtype=float) for metric in METRICS}
    rng = np.random.default_rng(stable_seed("pooled", condition))
    for draw in range(N_DRAWS):
        left_parts, right_parts = [], []
        for plate in plates:
            left, right = sample_distinct_wells(
                rng,
                wells_by_plate[plate],
                plate_counts[plate],
                reference_counts[plate],
            )
            left_parts.append(left)
            right_parts.append(right)
        values = statistics(
            np.vstack(left_parts), np.vstack(right_parts), transform
        )
        for metric in METRICS:
            nulls[metric][draw] = values[metric]
    details = {
        "n_cells": len(test),
        "n_plates": len(plates),
        "plates": ";".join(map(str, plates)),
        "cells_per_plate": ";".join(
            f"{plate}:{plate_counts[plate]}" for plate in plates
        ),
        "n_matched_control_cells": len(reference),
        "retained_cells_per_plate": ";".join(
            f"{plate}:{plate_counts[plate]}" for plate in plates
        ),
        "bhattacharyya_bandwidth": transform.bandwidth,
    }
    return empirical_rows(condition, "pooled_matched_plates", observed, nulls, details)


def evaluate_direct(
    condition: str,
    block: pd.DataFrame,
    controls: pd.DataFrame,
    wells_by_plate: dict[int, list[np.ndarray]],
) -> list[dict[str, object]]:
    components = []
    for plate, replicate in block.groupby("plate", sort=True):
        plate = int(plate)
        if len(replicate) < MIN_DIRECT_CELLS_PER_PLATE:
            continue
        reference = controls.loc[controls.plate.eq(plate), COORDINATES].to_numpy(float)
        test = replicate.loc[:, COORDINATES].to_numpy(float)
        transform = FixedTransform(reference, len(test))
        components.append(
            {
                "plate": plate,
                "test": test,
                "reference": reference,
                "transform": transform,
                "observed": statistics(test, reference, transform),
            }
        )
    retained = sum(len(item["test"]) for item in components)
    if retained < MIN_TOTAL_CELLS or not components:
        return []
    observed = {
        metric: float(np.mean([item["observed"][metric] for item in components]))
        for metric in METRICS
    }
    nulls = {metric: np.empty(N_DRAWS, dtype=float) for metric in METRICS}
    rng = np.random.default_rng(stable_seed("direct", condition))
    for draw in range(N_DRAWS):
        draw_values = {metric: [] for metric in METRICS}
        for item in components:
            left, right = sample_distinct_wells(
                rng,
                wells_by_plate[item["plate"]],
                len(item["test"]),
                len(item["reference"]),
            )
            values = statistics(left, right, item["transform"])
            for metric in METRICS:
                draw_values[metric].append(values[metric])
        for metric in METRICS:
            nulls[metric][draw] = float(np.mean(draw_values[metric]))
    plates = [item["plate"] for item in components]
    details = {
        "n_cells": retained,
        "n_plates": len(components),
        "plates": ";".join(map(str, plates)),
        "cells_per_plate": ";".join(
            f"{item['plate']}:{len(item['test'])}" for item in components
        ),
        "n_matched_control_cells": int(
            sum(len(item["reference"]) for item in components)
        ),
        "retained_cells_per_plate": ";".join(
            f"{item['plate']}:{len(item['test'])}" for item in components
        ),
        "bhattacharyya_bandwidth": float(
            np.mean([item["transform"].bandwidth for item in components])
        ),
    }
    return empirical_rows(condition, "direct_plate_matched", observed, nulls, details)


def heldout_control_calibration(
    controls: pd.DataFrame,
    wells_by_plate: dict[int, list[np.ndarray]],
) -> pd.DataFrame:
    rows = []
    plates = sorted(wells_by_plate)
    for plate, plate_block in controls.groupby("plate", sort=True):
        plate = int(plate)
        for well_id, heldout in plate_block.groupby("well_id", sort=True):
            partner = plate_block.loc[plate_block.well_id.ne(well_id)]
            left = heldout.loc[:, COORDINATES].to_numpy(float)
            right = partner.loc[:, COORDINATES].to_numpy(float)
            if len(left) < 2 or len(right) < 2:
                continue
            transform = FixedTransform(right, len(left))
            observed = statistics(left, right, transform)
            nulls = {metric: np.empty(N_DRAWS, dtype=float) for metric in METRICS}
            donors = [donor for donor in plates if donor != plate]
            rng = np.random.default_rng(stable_seed("heldout", plate, well_id))
            for draw in range(N_DRAWS):
                donor = int(rng.choice(donors))
                null_left, null_right = sample_distinct_wells(
                    rng, wells_by_plate[donor], len(left), len(right)
                )
                values = statistics(null_left, null_right, transform)
                for metric in METRICS:
                    nulls[metric][draw] = values[metric]
            details = {
                "n_cells": len(left),
                "n_plates": 1,
                "plates": str(plate),
                "cells_per_plate": f"{plate}:{len(left)}",
                "n_matched_control_cells": len(right),
                "retained_cells_per_plate": f"{plate}:{len(left)}",
                "bhattacharyya_bandwidth": transform.bandwidth,
                "heldout_plate": plate,
                "heldout_well": int(well_id),
            }
            rows.extend(
                empirical_rows(
                    f"NT_well_{well_id}",
                    "heldout_nt_leave_one_plate_out",
                    observed,
                    nulls,
                    details,
                )
            )
        print(f"CONTROL_CALIBRATION plate={plate}", flush=True)
    output = pd.DataFrame(rows)
    output["q_bh"] = np.nan
    for metric, positions in output.groupby("metric").groups.items():
        positions = np.asarray(list(positions), dtype=int)
        output.loc[positions, "q_bh"] = bh_adjust(
            output.loc[positions, "p_empirical"].to_numpy(float)
        )
    return output


def adjust_results(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["q_bh"] = np.nan
    frame["rank_within_metric"] = np.nan
    for metric, positions in frame.groupby("metric").groups.items():
        positions = np.asarray(list(positions), dtype=int)
        frame.loc[positions, "q_bh"] = bh_adjust(
            frame.loc[positions, "p_empirical"].to_numpy(float)
        )
        frame.loc[positions, "rank_within_metric"] = (
            frame.loc[positions, "p_empirical"].rank(method="min").to_numpy(float)
        )
    frame["rank_within_metric"] = frame.rank_within_metric.astype(int)
    return frame.sort_values(["metric", "p_empirical", "condition"]).reset_index(drop=True)


def summaries(
    pooled: pd.DataFrame,
    direct: pd.DataFrame,
    calibration: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined = pd.concat([pooled, direct], ignore_index=True)
    summary = (
        combined.groupby(["reference_scheme", "metric"], sort=False)
        .agg(
            n_conditions=("condition", "size"),
            raw_p_lt_0p05=("p_empirical", lambda x: int(x.lt(0.05).sum())),
            bh_q_lt_0p05=("q_bh", lambda x: int(x.lt(0.05).sum())),
            minimum_p=("p_empirical", "min"),
            minimum_q=("q_bh", "min"),
        )
        .reset_index()
    )
    calibration_summary = (
        calibration.groupby("metric", sort=False)
        .agg(
            n_heldout_wells=("heldout_well", "nunique"),
            raw_p_lt_0p05=("p_empirical", lambda x: int(x.lt(0.05).sum())),
            bh_q_lt_0p05=("q_bh", lambda x: int(x.lt(0.05).sum())),
            median_p=("p_empirical", "median"),
            minimum_p=("p_empirical", "min"),
        )
        .reset_index()
    )
    return summary, calibration_summary


def plot_overview(pooled: pd.DataFrame, direct: pd.DataFrame, output: Path) -> None:
    combined = pd.concat([pooled, direct], ignore_index=True)
    counts = (
        combined.assign(hit=combined.q_bh.lt(0.05))
        .groupby(["reference_scheme", "metric"], sort=False)
        .hit.sum()
        .unstack(0)
        .reindex(METRICS)
        .fillna(0)
    )
    labels = {
        "manhattan_energy": "Manhattan",
        "euclidean_energy": "Euclidean",
        "chebyshev_energy": "Chebyshev",
        "mahalanobis_energy": "Mahalanobis",
        BHATTACHARYYA: "Bhattacharyya",
    }
    fig, ax = plt.subplots(figsize=(7.4, 3.8), dpi=220)
    x = np.arange(len(counts))
    width = 0.36
    schemes = ["pooled_matched_plates", "direct_plate_matched"]
    colors = ["#2a9d8f", "#4f6d8a"]
    for offset, scheme, color, label in zip(
        (-width / 2, width / 2),
        schemes,
        colors,
        ("Pooled matched plates", "Direct plate matched"),
    ):
        values = counts.get(scheme, pd.Series(0, index=counts.index)).to_numpy(float)
        ax.bar(x + offset, values, width, color=color, label=label)
        for xpos, value in zip(x + offset, values):
            ax.text(xpos, value + 0.25, f"{int(value)}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [labels[item] for item in counts.index], rotation=20, ha="right")
    ax.set_ylabel("BH discoveries (q < 0.05)")
    ax.set_title("Route-eligible whole-dynamics tests")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(1.0, ax.get_ylim()[1] + 1.0))
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    (OUT / "run_metadata.json").write_text(
        json.dumps(
            {
                "status": "running",
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "resampling_draws": N_DRAWS,
                "source_script": str(Path(__file__).resolve()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    try:
        table, candidates, cohort_audit = route_adjusted_table()
        controls = table.loc[table.condition_key.eq("nt")].copy()
        wells_by_plate = control_wells(controls)
        support = (
            table.groupby(["condition_key", "plate", "well_id"], as_index=False)
            .size()
            .rename(columns={"size": "n_route_eligible_cells"})
        )
        support.to_csv(OUT / "route_eligible_cell_support.csv", index=False)
        print(
            f"ROUTE_COHORT rows={len(table)} controls={len(controls)} "
            f"conditions={table.condition_key.nunique()} plates={table.plate.nunique()}",
            flush=True,
        )

        calibration = heldout_control_calibration(controls, wells_by_plate)
        calibration.to_csv(OUT / "heldout_nt_well_calibration.csv", index=False)

        perturbations = table.loc[~table.condition_key.isin(EXCLUDED)].copy()
        eligible = {
            condition: block
            for condition, block in perturbations.groupby("condition_key", sort=True)
            if len(block) >= MIN_TOTAL_CELLS
        }
        pooled_rows, direct_rows = [], []
        total = len(eligible)
        for index, (condition, block) in enumerate(sorted(eligible.items()), start=1):
            pooled_rows.extend(evaluate_pooled(condition, block, controls, wells_by_plate))
            direct_rows.extend(evaluate_direct(condition, block, controls, wells_by_plate))
            if index % 5 == 0 or index == total:
                print(f"PROGRESS conditions={index}/{total}", flush=True)

        pooled = adjust_results(pd.DataFrame(pooled_rows))
        direct = adjust_results(pd.DataFrame(direct_rows))
        pooled.to_csv(OUT / "pooled_matched_plates_results.csv", index=False)
        direct.to_csv(OUT / "direct_plate_matched_results.csv", index=False)
        summary, calibration_summary = summaries(pooled, direct, calibration)
        summary.to_csv(OUT / "summary.csv", index=False)
        calibration_summary.to_csv(OUT / "heldout_nt_well_calibration_summary.csv", index=False)

        combined = pd.concat([pooled, direct], ignore_index=True)
        membership = combined.assign(
            bh_hit=combined.q_bh.lt(0.05),
            raw_hit=combined.p_empirical.lt(0.05),
        )
        membership.to_csv(OUT / "all_results_with_hit_membership.csv", index=False)
        membership.loc[membership.bh_hit].to_csv(OUT / "bh_hit_list.csv", index=False)
        plot_overview(pooled, direct, OUT / "route_eligible_metric_bh_hit_counts")

        specification = {
            "status": "exploratory; metrics and reference schemes remain separate",
            "route_cohort": str(CURATED),
            "route_filter": (
                "same successful-cell cohort used for the curated six-class analysis: "
                "old route 1 removed and export probability at least 0.75"
            ),
            "minimum_total_cells": MIN_TOTAL_CELLS,
            "minimum_cells_per_plate_for_direct_scheme": MIN_DIRECT_CELLS_PER_PLATE,
            "resampling_draws": N_DRAWS,
            "coordinates": (
                "current stage-wise covariate-adjusted entry, replication-delay and "
                "export-delay coordinates; class assignments are not used"
            ),
            "scaling": "matched siControl median centering and IQR scaling; SD fallback",
            "reference_schemes": {
                "pooled_matched_plates": (
                    "pool perturbation replicates; reference includes route-eligible "
                    "siControl cells only from plates carrying that perturbation"
                ),
                "direct_plate_matched": (
                    "test each informative perturbation plate against route-eligible "
                    "siControl on the same plate; combine plate statistics with equal weight"
                ),
            },
            "null": (
                "every null contrast samples pseudo-perturbation and pseudo-reference "
                "cells from distinct siControl wells while preserving target sample sizes"
            ),
            "metrics": {
                "manhattan_energy": "cumulative stage-wise displacement",
                "euclidean_energy": "overall joint displacement",
                "chebyshev_energy": "largest single-stage displacement",
                "mahalanobis_energy": (
                    "joint displacement relative to matched-control covariance; "
                    "Ledoit-Wolf precision"
                ),
                BHATTACHARYYA: (
                    "loss of multivariate distribution overlap; leave-one-out Gaussian "
                    "KDE with three-fold control-calibrated bandwidth"
                ),
            },
            "energy_estimator": "off-diagonal within-sample means (unbiased U-statistic form)",
            "multiple_testing": "Benjamini-Hochberg separately within each metric and reference scheme",
            "cohort_audit": cohort_audit,
            "frozen_covariate_candidates": {
                stage: candidate.name for stage, candidate in candidates.items()
            },
        }
        (OUT / "analysis_specification.json").write_text(
            json.dumps(specification, indent=2) + "\n", encoding="utf-8"
        )
        elapsed = time.perf_counter() - started
        (OUT / "run_metadata.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": elapsed,
                    "resampling_draws": N_DRAWS,
                    "source_script": str(Path(__file__).resolve()),
                    "output_directory": str(OUT),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("\nSUMMARY", flush=True)
        print(summary.to_string(index=False), flush=True)
        print("\nHELDOUT CONTROL CALIBRATION", flush=True)
        print(calibration_summary.to_string(index=False), flush=True)
        print(f"ELAPSED_SECONDS={elapsed:.1f}", flush=True)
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
