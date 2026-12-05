"""Exploratory perturbation test using the calibrated random-well mixture null.

For every eligible perturbation, eligible cells are pooled for the observed
Manhattan energy distance to the complete pooled corrected NT reference. Null
populations retain each perturbation well's cell count and replicate origin:
one NT well is selected with equal probability for every perturbation-well
slot, then cells are bootstrapped within that NT well. The direct empirical
probability is used without a second p-value remapping step.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


ROOT = Path(r".")
SOURCE = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Kinetic_Inference/kinetic_inference_cell_membership.csv"
)
OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Random_well_mixture_null_perturbations_boot5000"
)
COORDS = ("entry_coordinate", "replication_coordinate", "export_coordinate")
N1_PLATES = {1, 2, 3, 7}
N2_PLATES = {4, 5, 6, 8}
MIN_CELLS = 14
N_DRAWS = 5_000
SEED = 20261130
SKIP_AS_TARGET = {
    "nt", "wt", "3xwt", "bafa", "bafa+nt", "bafa+np",
    "high_moi", "high moi", "3xmoi",
}
EXCLUDED_FROM_GENE_FAMILY = {
    "nt", "np", "wt", "3xwt", "bafa", "bafa+nt", "bafa+np",
    "high_moi", "high moi", "3xmoi",
}


def bh(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate(
        (ranked * len(values) / np.arange(1, len(values) + 1))[::-1]
    )[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.minimum(adjusted, 1.0)
    return output


def load_cohort() -> pd.DataFrame:
    frame = pd.read_csv(SOURCE)
    frame["condition_key"] = frame.condition_key.astype(str).str.lower()
    if len(frame) != 9_950:
        raise RuntimeError(f"Expected frozen 9,950-cell cohort, found {len(frame)}")
    frame["plate"] = frame.plate.astype(int)
    frame["well_id"] = frame.well_id.astype(int)
    frame["well_key"] = [
        f"P{plate}_W{well}" for plate, well in zip(frame.plate, frame.well_id)
    ]
    frame["replicate_origin"] = np.where(frame.plate.isin(N1_PLATES), "n1", "n2")
    return frame.reset_index(drop=True)


def scale_reference(nt: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = nt.loc[:, COORDS].to_numpy(float)
    center = np.median(raw, axis=0)
    spread = np.quantile(raw, 0.75, axis=0) - np.quantile(raw, 0.25, axis=0)
    fallback = np.std(raw, axis=0, ddof=1)
    spread = np.where(np.isfinite(spread) & (spread > 0), spread, fallback)
    spread = np.where(np.isfinite(spread) & (spread > 0), spread, 1.0)
    return (raw - center) / spread, center, spread


def null_distribution(
    target_slots: list[tuple[str, int]],
    well_indices: dict[str, np.ndarray],
    wells_by_origin: dict[str, list[str]],
    pairwise_reference: np.ndarray,
    cross_to_reference: np.ndarray,
    within_reference: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n_total = sum(count for _, count in target_slots)
    # Keep the temporary B x N x N arrays below approximately 8M elements.
    chunk = max(1, min(128, int(8_000_000 / max(n_total * n_total, 1))))
    output = np.empty(N_DRAWS, float)
    for start in range(0, N_DRAWS, chunk):
        stop = min(start + chunk, N_DRAWS)
        size = stop - start
        samples = np.empty((size, n_total), dtype=int)
        for row in range(size):
            position = 0
            slot_origins = [origin for origin, _ in target_slots]
            selected_by_origin: dict[str, list[str]] = {}
            for origin in ("n1", "n2"):
                slots = sum(value == origin for value in slot_origins)
                if slots:
                    candidates = wells_by_origin[origin]
                    selected_by_origin[origin] = list(
                        rng.choice(candidates, size=slots, replace=slots > len(candidates))
                    )
            used = {"n1": 0, "n2": 0}
            for origin, count in target_slots:
                selected_well = selected_by_origin[origin][used[origin]]
                used[origin] += 1
                samples[row, position:position + count] = rng.choice(
                    well_indices[selected_well], size=count, replace=True
                )
                position += count
        cross = cross_to_reference[samples].mean(axis=1)
        within = pairwise_reference[
            samples[:, :, None], samples[:, None, :]
        ].mean(axis=(1, 2))
        output[start:stop] = 2 * cross - within - within_reference
    return output


def test_condition(
    condition: str,
    target: pd.DataFrame,
    reference: np.ndarray,
    center: np.ndarray,
    spread: np.ndarray,
    pairwise_reference: np.ndarray,
    cross_to_reference: np.ndarray,
    within_reference: float,
    well_indices: dict[str, np.ndarray],
    wells_by_origin: dict[str, list[str]],
    seed: int,
) -> dict[str, object]:
    target_values = (target.loc[:, COORDS].to_numpy(float) - center) / spread
    observed = float(
        2 * cdist(target_values, reference, metric="cityblock").mean()
        - cdist(target_values, target_values, metric="cityblock").mean()
        - within_reference
    )
    slot_frame = (
        target.groupby(["replicate_origin", "well_key"], sort=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    target_slots = [
        (str(row.replicate_origin), int(row.n_cells))
        for row in slot_frame.itertuples(index=False)
    ]
    null = null_distribution(
        target_slots,
        well_indices,
        wells_by_origin,
        pairwise_reference,
        cross_to_reference,
        within_reference,
        np.random.default_rng(seed),
    )
    exceedances = int(np.count_nonzero(null >= observed - 1e-15))
    return {
        "condition": condition,
        "n_cells": len(target),
        "n_wells": int(slot_frame.shape[0]),
        "n1_cells": int(slot_frame.loc[slot_frame.replicate_origin.eq("n1"), "n_cells"].sum()),
        "n2_cells": int(slot_frame.loc[slot_frame.replicate_origin.eq("n2"), "n_cells"].sum()),
        "plates": ";".join(map(str, sorted(target.plate.unique()))),
        "observed_manhattan_energy": observed,
        "null_mean": float(null.mean()),
        "null_median": float(np.median(null)),
        "null_q95": float(np.quantile(null, 0.95)),
        "null_q99": float(np.quantile(null, 0.99)),
        "exceedances": exceedances,
        "p_random_well_mixture": (exceedances + 1) / (N_DRAWS + 1),
        "p_at_monte_carlo_floor": exceedances == 0,
    }


def main() -> None:
    started = time.time()
    frame = load_cohort()
    nt = frame.loc[frame.condition_key.eq("nt")].copy().reset_index(drop=True)
    reference, center, spread = scale_reference(nt)
    pairwise_reference = cdist(reference, reference, metric="cityblock")
    cross_to_reference = pairwise_reference.mean(axis=1)
    within_reference = float(pairwise_reference.mean())
    nt["reference_index"] = np.arange(len(nt))
    well_indices = {
        key: block.reference_index.to_numpy(int)
        for key, block in nt.groupby("well_key", sort=True)
    }
    wells_by_origin = {
        origin: sorted(block.well_key.unique())
        for origin, block in nt.groupby("replicate_origin", sort=True)
    }

    counts = frame.groupby("condition_key").size()
    conditions = sorted(
        condition for condition, count in counts.items()
        if count >= MIN_CELLS and condition not in SKIP_AS_TARGET
    )
    rows = []
    for index, condition in enumerate(conditions):
        target = frame.loc[frame.condition_key.eq(condition)].copy()
        print(
            f"[{index + 1:3d}/{len(conditions):3d}] {condition:20s} "
            f"n={len(target):4d}",
            flush=True,
        )
        rows.append(
            test_condition(
                condition,
                target,
                reference,
                center,
                spread,
                pairwise_reference,
                cross_to_reference,
                within_reference,
                well_indices,
                wells_by_origin,
                SEED + index,
            )
        )

    results = pd.DataFrame(rows)
    results["in_gene_bh_family"] = ~results.condition.isin(EXCLUDED_FROM_GENE_FAMILY)
    results["q_bh_random_well_mixture"] = np.nan
    family = results.in_gene_bh_family
    results.loc[family, "q_bh_random_well_mixture"] = bh(
        results.loc[family, "p_random_well_mixture"].to_numpy(float)
    )
    results["rank_by_distance"] = results.observed_manhattan_energy.rank(
        method="min", ascending=False
    ).astype(int)
    results["rank_by_p"] = results.p_random_well_mixture.rank(
        method="min", ascending=True
    ).astype(int)
    results = results.sort_values(
        ["p_random_well_mixture", "observed_manhattan_energy"],
        ascending=[True, False],
    ).reset_index(drop=True)
    # Recreate the mask after sorting; the earlier Series is indexed in the
    # pre-sort row order and must not be reused for summaries or exports.
    family = results.in_gene_bh_family.astype(bool)

    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "random_well_mixture_perturbation_results_boot5000.csv", index=False)
    results.loc[family].head(40).to_csv(
        OUT / "top40_random_well_mixture_results_boot5000.csv", index=False
    )
    summary = {
        "status": "exploratory perturbation run",
        "frozen_cohort_rows": len(frame),
        "nt_cells": len(nt),
        "nt_wells": int(nt.well_key.nunique()),
        "minimum_cells": MIN_CELLS,
        "tested_conditions_including_np": len(results),
        "gene_bh_family_size": int(family.sum()),
        "draws_per_condition": N_DRAWS,
        "monte_carlo_floor": 1 / (N_DRAWS + 1),
        "distance": "Manhattan energy after complete pooled-NT median/IQR scaling",
        "null": (
            "one equally weighted NT well per perturbation-well slot, matched by n1/n2 "
            "replicate origin, followed by within-well bootstrap matching each slot's cell count"
        ),
        "p_value": "direct empirical tail probability; no remapping",
        "multiple_testing": "BH over eligible gene perturbations only",
        "raw_p_lt_0p05": int(results.loc[family, "p_random_well_mixture"].lt(0.05).sum()),
        "bh_q_lt_0p05": int(results.loc[family, "q_bh_random_well_mixture"].lt(0.05).sum()),
        "floor_censored_genes": int(results.loc[family, "p_at_monte_carlo_floor"].sum()),
        "elapsed_seconds": time.time() - started,
    }
    (OUT / "analysis_specification_and_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\nSUMMARY\n" + json.dumps(summary, indent=2), flush=True)
    print(
        "\nTOP 40 GENE PERTURBATIONS\n"
        + results.loc[family].head(40)[[
            "condition", "n_cells", "n_wells", "observed_manhattan_energy",
            "exceedances", "p_random_well_mixture", "q_bh_random_well_mixture",
            "p_at_monte_carlo_floor",
        ]].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
