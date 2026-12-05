"""Metric-specific one-third entry-weight trial of pooled kinetic distances.

The frozen cohort contains 9,950 complete trajectories with model P(export)
>= 0.75 after removal of a frozen list of 97 manually reviewed unreliable
trajectories. Newly predicted seventh-class assignments are retained. It
does not impose the route-analysis requirement of more than 70 tracked time
points. Entry contributes one third under each metric's geometry: a one-third
linear multiplier for Manhattan and Chebyshev, a square-root one-third
multiplier for Euclidean, and the equivalent weighted precision matrix for
Mahalanobis. Manhattan, Euclidean, Chebyshev and shrinkage-Mahalanobis energy
distances use the same deliberately cell-exchangeable null: draw N cells
without any plate, well or replicate-origin restriction from the pooled NT
reference, where N is the perturbation's total retained-cell count. Direct
empirical p-values are reported without remapping; BH adjustment is separate
within each metric.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf


ROOT = Path(r".")
CODE = ROOT / "pipeline"
BASE_SCRIPT = CODE / "kinetic_sampling_engine.py"
OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Complete9950_fully_pooled_metricweightedentry1over3_boot5000"
)
ENTRY_WEIGHT = 1.0 / 3.0
LINEAR_WEIGHTS = np.array([ENTRY_WEIGHT, 1.0, 1.0])
QUADRATIC_WEIGHTS = np.array([np.sqrt(ENTRY_WEIGHT), 1.0, 1.0])
METRICS = {
    "manhattan_energy": "cityblock",
    "euclidean_energy": "euclidean",
    "chebyshev_energy": "chebyshev",
    "mahalanobis_energy": "mahalanobis",
}
N_DRAWS = 5_000
SEED = 20261130


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_complete_9950_cohort() -> pd.DataFrame:
    """Load the exact frozen 9,950-cell complete-trajectory cohort."""
    frame = base.load_cohort()
    if len(frame) != 9_950:
        raise RuntimeError(f"Expected frozen 9,950-cell cohort, found {len(frame)}")
    if not np.isfinite(frame.loc[:, base.COORDS].to_numpy(float)).all():
        raise RuntimeError("The 9,950-cell cohort contains non-finite coordinates")
    return frame


def scale_from_reference(
    target: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center = np.median(reference, axis=0)
    spread = np.quantile(reference, 0.75, axis=0) - np.quantile(reference, 0.25, axis=0)
    fallback = np.std(reference, axis=0, ddof=1)
    spread = np.where(np.isfinite(spread) & (spread > 0), spread, fallback)
    spread = np.where(np.isfinite(spread) & (spread > 0), spread, 1.0)
    return (target - center) / spread, (reference - center) / spread, center, spread


def transform_for_metric(values: np.ndarray, metric_name: str) -> np.ndarray:
    if metric_name in {"manhattan_energy", "chebyshev_energy"}:
        return values * LINEAR_WEIGHTS
    if metric_name == "euclidean_energy":
        return values * QUADRATIC_WEIGHTS
    return values


def metric_kwargs(reference: np.ndarray, metric_name: str) -> dict[str, np.ndarray]:
    if metric_name != "mahalanobis_energy":
        return {}
    precision = LedoitWolf().fit(reference).precision_
    weight = np.diag(QUADRATIC_WEIGHTS)
    return {"VI": weight @ precision @ weight}


def metric_distances(reference: np.ndarray) -> dict[str, np.ndarray]:
    output = {}
    for name, scipy_name in METRICS.items():
        transformed = transform_for_metric(reference, name)
        output[name] = cdist(
            transformed,
            transformed,
            metric=scipy_name,
            **metric_kwargs(reference, name),
        )
    return output


def observed_energy(
    target: np.ndarray,
    reference: np.ndarray,
    reference_distance: np.ndarray,
    metric_name: str,
    metric: str,
) -> float:
    transformed_target = transform_for_metric(target, metric_name)
    transformed_reference = transform_for_metric(reference, metric_name)
    kwargs = metric_kwargs(reference, metric_name)
    value = 2 * cdist(
        transformed_target, transformed_reference, metric=metric, **kwargs
    ).mean()
    value -= cdist(
        transformed_target, transformed_target, metric=metric, **kwargs
    ).mean()
    value -= reference_distance.mean()
    return float(max(0.0, value))


def sample_indices(
    n_cells: int,
    n_reference: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw cell-exchangeable pseudo-perturbations from pooled NT."""
    return rng.choice(n_reference, size=(N_DRAWS, n_cells), replace=True)


def null_energy(
    indices: np.ndarray,
    reference_distance: np.ndarray,
) -> np.ndarray:
    cross_to_reference = reference_distance.mean(axis=1)
    within_reference = float(reference_distance.mean())
    total = indices.shape[1]
    chunk = max(1, min(128, int(8_000_000 / max(total * total, 1))))
    output = np.empty(len(indices), float)
    for start in range(0, len(indices), chunk):
        stop = min(start + chunk, len(indices))
        block = indices[start:stop]
        cross = cross_to_reference[block].mean(axis=1)
        within = reference_distance[
            block[:, :, None], block[:, None, :]
        ].mean(axis=(1, 2))
        output[start:stop] = np.maximum(0.0, 2 * cross - within - within_reference)
    return output


def evaluate_case(
    target: pd.DataFrame,
    reference_frame: pd.DataFrame,
    seed: int,
) -> list[dict[str, object]]:
    raw_target = target.loc[:, base.COORDS].to_numpy(float)
    raw_reference = reference_frame.loc[:, base.COORDS].to_numpy(float)
    target_values, reference, _, _ = scale_from_reference(raw_target, raw_reference)
    indices = sample_indices(
        len(target), len(reference), np.random.default_rng(seed)
    )
    distances = metric_distances(reference)
    rows = []
    for name, scipy_name in METRICS.items():
        observed = observed_energy(
            target_values, reference, distances[name], name, scipy_name
        )
        null = null_energy(indices, distances[name])
        exceedances = int(np.count_nonzero(null >= observed - 1e-15))
        rows.append({
            "metric": name,
            "observed_statistic": observed,
            "null_mean": float(null.mean()),
            "null_median": float(np.median(null)),
            "null_q95": float(np.quantile(null, 0.95)),
            "null_q99": float(np.quantile(null, 0.99)),
            "exceedances": exceedances,
            "p_fully_pooled_nt": (exceedances + 1) / (N_DRAWS + 1),
            "p_at_monte_carlo_floor": exceedances == 0,
        })
    return rows


def perturbation_run(frame: pd.DataFrame) -> pd.DataFrame:
    nt = frame.loc[frame.condition_key.eq("nt")].copy()
    counts = frame.groupby("condition_key").size()
    conditions = sorted(
        condition for condition, count in counts.items()
        if count >= base.MIN_CELLS and condition not in base.SKIP_AS_TARGET
    )
    rows = []
    for index, condition in enumerate(conditions):
        target = frame.loc[frame.condition_key.eq(condition)].copy()
        print(
            f"[perturbation {index + 1:3d}/{len(conditions):3d}] "
            f"{condition:20s} n={len(target):4d}",
            flush=True,
        )
        case_rows = evaluate_case(target, nt, SEED + 1_000 + index)
        counts_by_origin = target.groupby("replicate_origin").size()
        for row in case_rows:
            row.update({
                "condition": condition,
                "n_cells": len(target),
                "n_wells": int(target.well_key.nunique()),
                "single_well_result": int(target.well_key.nunique()) == 1,
                "n1_cells": int(counts_by_origin.get("n1", 0)),
                "n2_cells": int(counts_by_origin.get("n2", 0)),
                "plates": ";".join(map(str, sorted(target.plate.unique()))),
                "in_gene_bh_family": condition not in base.EXCLUDED_FROM_GENE_FAMILY,
            })
            rows.append(row)
    results = pd.DataFrame(rows)
    results["q_bh_within_metric"] = np.nan
    results["rank_within_metric"] = np.nan
    for metric, positions in results.groupby("metric").groups.items():
        metric_rows = results.loc[positions]
        family_positions = metric_rows.index[metric_rows.in_gene_bh_family]
        results.loc[family_positions, "q_bh_within_metric"] = base.bh(
            results.loc[family_positions, "p_fully_pooled_nt"].to_numpy(float)
        )
        results.loc[positions, "rank_within_metric"] = results.loc[
            positions, "p_fully_pooled_nt"
        ].rank(method="min", ascending=True)
    results["rank_within_metric"] = results.rank_within_metric.astype(int)
    return results.sort_values(
        ["metric", "p_fully_pooled_nt", "observed_statistic"],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def summarize_perturbations(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, block in results.loc[results.in_gene_bh_family].groupby(
        "metric", sort=False
    ):
        rows.append({
            "metric": metric,
            "gene_family_size": len(block),
            "raw_p_lt_0p05": int(np.count_nonzero(block.p_fully_pooled_nt < 0.05)),
            "bh_q_lt_0p05": int(np.count_nonzero(block.q_bh_within_metric < 0.05)),
            "floor_censored_genes": int(np.count_nonzero(block.p_at_monte_carlo_floor)),
            "bh_hits": ";".join(
                block.loc[block.q_bh_within_metric.lt(0.05), "condition"].tolist()
            ),
        })
    return pd.DataFrame(rows)


def main() -> None:
    global base
    started = time.time()
    base = load_module("random_well_four_metric_base", BASE_SCRIPT)
    frame = load_complete_9950_cohort()
    perturbations = perturbation_run(frame)
    perturbation_summary = summarize_perturbations(perturbations)

    OUT.mkdir(parents=True, exist_ok=True)
    perturbations.to_csv(OUT / "perturbation_four_metric_results_boot5000.csv", index=False)
    perturbation_summary.to_csv(OUT / "perturbation_four_metric_summary.csv", index=False)
    specification = {
        "status": "metric-specific one-third entry-weight pooled trial",
        "cohort_rows": len(frame),
        "cohort_rule": (
            "complete trajectories; model P(export) >= 0.75; frozen list of 97 "
            "manually reviewed unreliable trajectories removed; newly predicted "
            "seventh-class assignments retained; no lifespan >70 restriction"
        ),
        "minimum_cells": base.MIN_CELLS,
        "draws_per_case": N_DRAWS,
        "metrics": list(METRICS),
        "entry_weight": {
            "manhattan_component": ENTRY_WEIGHT,
            "euclidean_squared_component": ENTRY_WEIGHT,
            "chebyshev_component_multiplier": ENTRY_WEIGHT,
            "mahalanobis_weighted_precision_diagonal": ENTRY_WEIGHT,
        },
        "null": (
            "N unrestricted cell draws with replacement from pooled NT, where N equals "
            "the perturbation's total retained-cell count; plate, well and replicate "
            "origin are ignored"
        ),
        "p_value": "direct empirical probability; no remapping",
        "inferential_scope": (
            "conditional comparison of the observed single-cell distribution with "
            "pooled NT; it does not model perturbation-well random effects"
        ),
        "nt_reference": (
            "all retained NT cells from all 15 NT wells; no NT well is excluded"
        ),
        "pooling_validation": (
            "performed separately by balanced within-versus-between-well sampling "
            "and within-versus-between-plate similarity diagnostics"
        ),
        "multiple_testing": "BH separately within each metric family",
        "elapsed_seconds": time.time() - started,
    }
    (OUT / "analysis_specification.json").write_text(
        json.dumps(specification, indent=2) + "\n", encoding="utf-8"
    )
    print("\nPERTURBATION SUMMARY\n" + perturbation_summary.to_string(index=False), flush=True)
    for metric in METRICS:
        block = perturbations.loc[
            perturbations.metric.eq(metric)
            & perturbations.in_gene_bh_family
            & perturbations.q_bh_within_metric.lt(0.05)
        ]
        print(f"\n{metric.upper()} BH HITS\n" + block[[
            "condition", "n_cells", "observed_statistic",
            "p_fully_pooled_nt", "q_bh_within_metric",
        ]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
