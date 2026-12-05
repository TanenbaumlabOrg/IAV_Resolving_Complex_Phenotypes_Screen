"""Final Figure 5 class-resolution calculations.

Only the two diagnostics displayed in the manuscript are computed here:

1. silhouette scores after giving every experimental well equal cell weight;
2. reduction in reconstruction error for held-out wells and held-out plates.

The exploratory gap statistic, GMM information criteria, prediction-strength,
stability, and segmented-elbow calculations used during development are not
part of figure reproduction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits


FEATURES = ("inf_tp", "log2_rep_delay", "log2_exp_delay")
K_VALUES = tuple(range(2, 11))
BALANCED_SEED = 20261103
RECONSTRUCTION_SEED = 20261014


def _scaled_matrix(data: pd.DataFrame) -> np.ndarray:
    """Clip at the 1st/99th percentiles and robust-scale timing coordinates."""
    raw = data.loc[:, FEATURES].to_numpy(float)
    low, high = np.percentile(raw, [1, 99], axis=0)
    clipped = np.clip(raw, low, high)
    return RobustScaler().fit_transform(clipped)


def balanced_silhouette(
    data: pd.DataFrame, repeats: int = 80, cells_per_well: int = 5
) -> pd.DataFrame:
    """Calculate compactness with identical representation from every well."""
    matrix = _scaled_matrix(data)
    groups = (
        data.unique_plate_index.astype(str) + ":" + data.well_id.astype(str)
    ).to_numpy()
    group_indices = [np.flatnonzero(groups == group) for group in pd.unique(groups)]
    rng = np.random.default_rng(BALANCED_SEED + 20)
    rows: list[dict[str, float | int]] = []

    with threadpool_limits(limits=1):
        for repeat in range(repeats):
            selected = np.concatenate(
                [
                    rng.choice(
                        indices,
                        size=cells_per_well,
                        replace=len(indices) < cells_per_well,
                    )
                    for indices in group_indices
                ]
            )
            sample = matrix[selected]
            for k in K_VALUES:
                model = KMeans(
                    n_clusters=k,
                    n_init=40,
                    random_state=BALANCED_SEED + repeat * 20 + k,
                ).fit(sample)
                rows.append(
                    {
                        "repeat": repeat,
                        "k": k,
                        "silhouette": float(
                            silhouette_score(sample, model.labels_)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _fit_for_reconstruction(
    raw: np.ndarray, train: np.ndarray, k: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit on one partition and return labels/errors for every input cell."""
    low, high = np.percentile(raw[train], [1, 99], axis=0)
    scaler = RobustScaler().fit(np.clip(raw[train], low, high))
    scaled = scaler.transform(np.clip(raw, low, high))
    model = KMeans(n_clusters=k, n_init=120, random_state=seed).fit(scaled[train])
    return model.predict(scaled), model.transform(scaled).min(axis=1) ** 2


def heldout_reconstruction(data: pd.DataFrame) -> pd.DataFrame:
    """Measure reconstruction error on held-out wells and held-out plates."""
    raw = data.loc[:, FEATURES].to_numpy(float)
    group_series = (
        data.unique_plate_index.astype(str) + ":" + data.well_id.astype(str)
    )
    groups = group_series.to_numpy()
    plates = data.unique_plate_index.to_numpy()
    rng = np.random.default_rng(RECONSTRUCTION_SEED)

    # Freeze the 30 plate-balanced half-well partitions once and reuse them for
    # every k, so incremental reductions compare identical held-out cells.
    splits: list[np.ndarray] = []
    for _ in range(30):
        mask = np.zeros(len(data), dtype=bool)
        for plate in np.unique(plates):
            wells = np.array(sorted(pd.unique(groups[plates == plate])))
            chosen = rng.choice(wells, size=len(wells) // 2, replace=False)
            mask |= group_series.isin(chosen).to_numpy()
        splits.append(mask)

    rows: list[dict[str, float | int | str]] = []
    with threadpool_limits(limits=1):
        for k in range(1, 11):
            for repeat, first in enumerate(splits):
                second = ~first
                _, first_error = _fit_for_reconstruction(
                    raw, first, k, RECONSTRUCTION_SEED + repeat
                )
                _, second_error = _fit_for_reconstruction(
                    raw, second, k, RECONSTRUCTION_SEED + 100 + repeat
                )
                for direction, test, error in (
                    ("AtoB", second, first_error),
                    ("BtoA", first, second_error),
                ):
                    well_error = (
                        pd.DataFrame(
                            {"well": groups[test], "error": error[test]}
                        )
                        .groupby("well")
                        .error.mean()
                    )
                    rows.append(
                        {
                            "k": k,
                            "rep": repeat,
                            "direction": direction,
                            "scheme": "half_wells",
                            "cell_mse": float(error[test].mean()),
                            "well_mse": float(well_error.mean()),
                        }
                    )

            for plate in np.unique(plates):
                test = plates == plate
                _, error = _fit_for_reconstruction(
                    raw, ~test, k, RECONSTRUCTION_SEED + int(plate)
                )
                well_error = (
                    pd.DataFrame({"well": groups[test], "error": error[test]})
                    .groupby("well")
                    .error.mean()
                )
                rows.append(
                    {
                        "k": k,
                        "rep": int(plate),
                        "direction": "held_plate",
                        "scheme": "leave_plate_out",
                        "cell_mse": float(error[test].mean()),
                        "well_mse": float(well_error.mean()),
                    }
                )
    return pd.DataFrame(rows)


def reproduce_route_resolution(
    input_csv: Path, balanced_csv: Path, reconstruction_csv: Path
) -> tuple[Path, Path]:
    """Write the two numerical inputs used by the final support panel."""
    data = pd.read_csv(input_csv)
    missing = sorted(set(FEATURES + ("unique_plate_index", "well_id")) - set(data))
    if missing:
        raise ValueError(f"Class-resolution input is missing columns: {missing}")

    balanced = balanced_silhouette(data)
    reconstruction = heldout_reconstruction(data)
    balanced_csv.parent.mkdir(parents=True, exist_ok=True)
    reconstruction_csv.parent.mkdir(parents=True, exist_ok=True)
    balanced.to_csv(balanced_csv, index=False)
    reconstruction.to_csv(reconstruction_csv, index=False)
    return balanced_csv, reconstruction_csv
