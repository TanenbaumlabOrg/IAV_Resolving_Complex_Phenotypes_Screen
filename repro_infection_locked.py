"""HDF5-first regeneration of the locked infection-probability correction.

This module is the single numerical source for every infection-dependent panel.
It reconstructs the accepted cell cohort and five measurement realizations from
the screen HDF5, applies the frozen relationship/baseline manifests, fits the
locked L2-logistic model, and returns one well-level effect table.

The frozen CSV/JSON manifests are analysis-design inputs. They contain well
membership and model settings only; measured outcomes, features, predictions,
effects, and p-values are always recalculated from the HDF5.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "nuclear_area", "nuclear_perimeter", "nuclear_solidity", "nuclear_extent",
    "nn_distance", "density_k10", "neighbors50", "neighbors100", "neighbors200",
    "relative_crowding", "gaussian20", "gaussian50", "gaussian100",
    "neighbor_fraction", "well_count", "occupancy",
]
DESCRIPTIVE_FEATURES = [
    "nuclear_area", "nuclear_bbox_area", "nuclear_equiv_diameter",
    "nuclear_perimeter", "nuclear_solidity", "nuclear_extent",
    "nn_distance", "density_k10", "neighbors50", "neighbors100",
    "neighbors200", "relative_crowding", "gaussian20", "gaussian50",
    "gaussian100", "image_edge", "neighbor_fraction", "hoechst_integrated",
]
MORPH_H5 = [
    "area_nucleus", "area_bbox_nucleus", "equivalent_diameter_area_nucleus",
    "perimeter_nucleus", "solidity_nucleus", "extent_nucleus",
]
CONTEXT_H5 = [
    "nn_distance_context", "local_density_k10_context",
    "crowding_count_r50_context", "crowding_count_r100_context",
    "crowding_count_r200_context", "local_cell_crowding_r100_context",
    "gaussian_density_sigma20_context", "gaussian_density_sigma50_context",
    "gaussian_density_sigma100_context", "near_edge_40px_context",
    "local_fraction_r100_context",
]
MODEL_CUBE_COLUMNS = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17]
HOECHST_H5 = "intensity_integrated_2_nucleus"
CONTEXT_GROUP = "derived_feature_versions/population_context_within_well_v2_20261016"
OCCUPANCY_GROUP = "derived_feature_versions/nuclear_occupancy_v1_20261019"
RAN_SOURCE = "targeted_insertions/RAN_20260223_condition10/row_level"
RAN_CONTEXT = "targeted_insertions/RAN_20260223_condition10/population_context_feature_data"
SEED = 20261022
N_DRAWS = 5
EXPECTED_CELLS = 121_749
EXPECTED_WELLS = 273
EPS = 1e-8


def _decode_text(dataset) -> list[str]:
    array = dataset[()]
    return ["".join(chr(int(c)) for c in array[:, i]).rstrip() for i in range(array.shape[1])]


def infection_eligible_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Apply the accepted infection denominator before feature completeness.

    The plate-7 relaxed rule is retained in this broad table. The locked model's
    complete TP1-7 cohort subsequently contains only TP1-start tracks.
    """
    infected = pd.to_numeric(summary["infected_ever"], errors="coerce").fillna(0).astype(int).eq(1)
    onset = pd.to_numeric(summary["infected_onset_time"], errors="coerce")
    first = pd.to_numeric(summary["first_time_index"], errors="coerce")
    last = pd.to_numeric(summary["last_time_index"], errors="coerce")
    plate = pd.to_numeric(summary["unique_plate_index"], errors="coerce")
    well = pd.to_numeric(summary["unique_condition_index"], errors="coerce")
    relaxed = plate.eq(7) & well.between(254, 272, inclusive="both")
    standard_keep = first.le(1) & last.ge(20) & ((~infected) | onset.eq(1) | first.le(onset - 1))
    relaxed_keep = relaxed & first.le(7) & last.ge(20)
    keep = (standard_keep | relaxed_keep) & ~summary["condition_label"].astype(str).str.lower().isin(
        {"bafa", "p1-11b", "p1_11b"}
    )
    out = summary.loc[keep].copy()
    out = pd.DataFrame({
        "cell_id": pd.to_numeric(out["unique_cell_label_all"], errors="raise").astype(np.int64),
        "condition_label": out["condition_label"].astype(str),
        "plate": pd.to_numeric(out["unique_plate_index"], errors="raise").astype(np.int64),
        "well_id": pd.to_numeric(out["unique_condition_index"], errors="raise").astype(np.int64),
        "infected": pd.to_numeric(out["infected_ever"], errors="coerce").fillna(0).astype(int),
        "onset": pd.to_numeric(out["infected_onset_time"], errors="coerce"),
        "first_time": pd.to_numeric(out["first_time_index"], errors="raise").astype(int),
        "last_time": pd.to_numeric(out["last_time_index"], errors="raise").astype(int),
    }).drop_duplicates("cell_id").sort_values("cell_id").reset_index(drop=True)
    out["upper_time"] = np.where(out.infected.eq(1), out.onset, np.minimum(out.last_time, 8))
    return out


def observed_well_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Observed fractions for baseline displays; no fitted values enter."""
    well = cells.groupby(["condition_label", "plate", "well_id"], as_index=False).agg(
        n_cells=("infected", "size"), n_infected=("infected", "sum")
    )
    well["obs_frac"] = well.n_infected / well.n_cells
    well["condition_label_lower"] = well.condition_label.str.lower()
    well["excluded_from_summary"] = False
    return well


def _source_specs(h: h5py.File):
    return [
        (h, h[CONTEXT_GROUP + "/root/population_context_feature_data"]),
        (h[RAN_SOURCE], h[CONTEXT_GROUP + "/" + RAN_CONTEXT]),
    ]


def extract_feature_cube(h5_path: Path, candidates: pd.DataFrame, chunk: int = 250_000):
    """Extract TP1-8 model and descriptive values aligned by unique cell ID."""
    ids = candidates.cell_id.to_numpy(np.int64)
    descriptive_cube = np.full(
        (len(candidates), 8, len(DESCRIPTIVE_FEATURES)), np.nan, dtype=np.float32
    )
    with h5py.File(h5_path, "r") as h:
        if h[CONTEXT_GROUP].attrs.get("status") != "validated_complete":
            raise RuntimeError("Validated within-well population-context group is unavailable")
        if h[OCCUPANCY_GROUP].attrs.get("status") != "validated_complete":
            raise RuntimeError("Validated nuclear-occupancy group is unavailable")
        main_names = _decode_text(h["variable_names"])
        main_rows = [main_names.index(name) for name in MORPH_H5 + [HOECHST_H5]]
        context_names = json.loads(h[CONTEXT_GROUP].attrs["feature_names_json"])
        context_rows = [context_names.index(name) for name in CONTEXT_H5]
        for source, context in _source_specs(h):
            n_obs = source["unique_cell_label_all"].shape[1]
            for start in range(0, n_obs, chunk):
                stop = min(start + chunk, n_obs)
                cell_id = np.asarray(source["unique_cell_label_all"][0, start:stop], dtype=np.int64)
                time = np.asarray(source["time_index"][0, start:stop], dtype=int)
                pos = np.searchsorted(ids, cell_id)
                matched = pos < len(ids)
                matched[matched] &= ids[pos[matched]] == cell_id[matched]
                matched &= (time >= 1) & (time <= 8)
                if not matched.any():
                    continue
                columns = np.flatnonzero(matched)
                main = np.column_stack([
                    np.asarray(source["feature_data"][row, start:stop])[columns]
                    for row in main_rows
                ])
                ctx = np.column_stack([
                    np.asarray(context[row, start:stop])[columns]
                    for row in context_rows
                ])
                values = np.column_stack([main[:, :6], ctx, main[:, 6]])
                descriptive_cube[pos[matched], time[matched] - 1, :] = values.astype(
                    np.float32
                )
        occupancy = pd.DataFrame({
            key: np.asarray(value)
            for key, value in h[OCCUPANCY_GROUP + "/well_early_features"].items()
        })
    return descriptive_cube[:, :, MODEL_CUBE_COLUMNS], occupancy, descriptive_cube


def build_locked_cohort(h5_path: Path, summary: pd.DataFrame):
    candidates = infection_eligible_summary(summary)
    cube, occupancy, descriptive_cube = extract_feature_cube(h5_path, candidates)
    good = np.isfinite(cube).all(axis=2) & (cube >= 0).all(axis=2)
    keep = candidates.first_time.eq(1).to_numpy() & good[:, :7].all(axis=1)
    data = candidates.loc[keep].reset_index(drop=True)
    cube = cube[keep]
    descriptive_cube = descriptive_cube[keep]
    occupancy = occupancy.rename(columns={
        "n_observed_tp1_8_median": "well_count",
        "occupancy_fraction_tp1_8_median": "occupancy",
    })
    data = data.merge(
        occupancy[["plate", "well_id", "well_count", "occupancy", "n_observed_frames_tp1_8"]],
        on=["plate", "well_id"], how="left", validate="many_to_one", sort=False,
    )
    if data[["well_count", "occupancy"]].isna().any().any():
        raise RuntimeError("Structural density features are missing for retained cells")
    if len(data) != EXPECTED_CELLS or data[["plate", "well_id"]].drop_duplicates().shape[0] != EXPECTED_WELLS:
        raise RuntimeError(
            f"Locked cohort fingerprint changed: {len(data)} cells and "
            f"{data[['plate','well_id']].drop_duplicates().shape[0]} wells; "
            f"expected {EXPECTED_CELLS} and {EXPECTED_WELLS}"
        )
    return data, cube, candidates, descriptive_cube


def build_descriptive_state_features(
    data: pd.DataFrame,
    cube: np.ndarray,
    draws: int = 20,
    seed: int = 20261017,
) -> pd.DataFrame:
    """Recreate the cell-state summaries used by Figure 2 displays.

    These values are not inputs to the locked correction fit. They reproduce the
    original descriptive panel rule: positive windows end at detected entry or
    TP8, negative endpoints are sampled from same-well positives, and strata
    without stable donor support use TP8 for both groups. Raw feature means are
    averaged over 20 fixed-seed draws; draw standard deviations are retained.
    """
    valid = np.isfinite(cube).all(axis=2)
    sums = np.cumsum(np.where(valid[:, :, None], cube, 0), axis=1, dtype=np.float64)
    counts = np.cumsum(valid, axis=1)
    infected = data.infected.to_numpy(bool)
    endpoints = np.maximum(
        data.first_time.to_numpy(int),
        np.minimum(data.upper_time.to_numpy(int), 8),
    )
    groups = []
    for (plate, well_id, first_time), index in data.groupby(
        ["plate", "well_id", "first_time"], sort=True
    ).indices.items():
        diagnostic, probability = endpoint_stability(
            endpoints[index[infected[index]]],
            seed + int(plate) * 10_000 + int(well_id) * 10 + int(first_time),
        )
        groups.append((index, diagnostic["stable"], probability))

    feature_sum = np.zeros((len(data), cube.shape[2]), dtype=np.float64)
    feature_sum_sq = np.zeros_like(feature_sum)
    for draw in range(draws):
        rng = np.random.default_rng(seed + draw)
        assigned = endpoints.copy()
        for index, stable, probability in groups:
            if stable:
                negative = index[~infected[index]]
                assigned[negative] = rng.choice(
                    np.arange(1, 9), size=len(negative), p=probability
                )
            else:
                assigned[index] = 8
        n = counts[np.arange(len(data)), assigned - 1]
        if (n < 1).any():
            raise RuntimeError("A descriptive state window has no valid observation")
        values = sums[np.arange(len(data)), assigned - 1] / n[:, None]
        feature_sum += values
        feature_sum_sq += values**2

    means = feature_sum / draws
    standard_deviation = np.sqrt(
        np.maximum(feature_sum_sq / draws - means**2, 0)
    )
    result = pd.DataFrame({"cell_id": data.cell_id.to_numpy(np.int64)})
    for column, name in enumerate(DESCRIPTIVE_FEATURES):
        result[name] = means[:, column]
        result[f"{name}_draw_sd"] = standard_deviation[:, column]
    return result


def endpoint_stability(endpoints: np.ndarray, seed: int):
    n = len(endpoints)
    if not n:
        return {"n": 0, "stable": False, "mean": np.nan, "mean_ci_width": np.nan, "cdf_error95": np.nan}, None
    histogram = np.bincount(endpoints, minlength=9)[1:9]
    probability = histogram / n
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(n, probability, size=500) / n
    means = samples @ np.arange(1, 9)
    width = np.quantile(means, .975) - np.quantile(means, .025)
    error = np.quantile(np.max(np.abs(np.cumsum(samples, axis=1) - np.cumsum(probability)), axis=1), .95)
    return {
        "n": int(n), "stable": bool(n >= 30 and width <= 1 and error <= .20),
        "mean": float(probability @ np.arange(1, 9)), "mean_ci_width": float(width),
        "cdf_error95": float(error),
    }, probability


def build_feature_draws(data: pd.DataFrame, cube: np.ndarray):
    """Build the five accepted one-window feature realizations.

    Positive endpoints are capped at TP8 and include the detected event frame.
    Event-negative endpoints are sampled from the corresponding same-well
    positive endpoint distribution. If that distribution fails the prespecified
    support/stability rules, TP1 is used for every cell in that well.
    """
    valid = np.isfinite(cube).all(axis=2) & (cube >= 0).all(axis=2)
    sums = np.cumsum(np.where(valid[:, :, None], cube, 0), axis=1, dtype=np.float64)
    counts = np.cumsum(valid, axis=1)
    y = data.infected.to_numpy(bool)
    endpoints = np.where(y, np.minimum(data.onset.fillna(8), 8), 8).astype(int)
    if not ((endpoints >= 1) & (endpoints <= 8)).all():
        raise RuntimeError("Invalid infection measurement endpoint")
    groups, audit = [], []
    for (plate, well_id), index in data.groupby(["plate", "well_id"], sort=True).indices.items():
        diagnostic, probability = endpoint_stability(
            endpoints[index[y[index]]], SEED + int(plate) * 10_000 + int(well_id)
        )
        groups.append((int(plate), int(well_id), index, diagnostic["stable"], probability))
        audit.append({
            "plate": int(plate), "well_id": int(well_id),
            "condition_label": str(data.condition_label.iloc[index[0]]),
            "n_cells": int(len(index)), "source": "same_well" if diagnostic["stable"] else "TP1_both_groups",
            **diagnostic,
        })
    bank, endpoint_bank = [], []
    structural = data[["well_count", "occupancy"]].to_numpy(float)
    for draw in range(N_DRAWS):
        rng = np.random.default_rng(SEED + draw)
        assigned = endpoints.copy()
        for _, _, index, stable, probability in groups:
            if stable:
                negative = index[~y[index]]
                assigned[negative] = rng.choice(np.arange(1, 9), size=len(negative), p=probability)
            else:
                assigned[index] = 1
        n = counts[np.arange(len(data)), assigned - 1]
        if (n < 1).any():
            raise RuntimeError("A selected feature window has no jointly valid observation")
        means = sums[np.arange(len(data)), assigned - 1] / n[:, None]
        x = np.log1p(np.column_stack([means[:, :14], structural]))
        if x.shape != (len(data), len(FEATURES)) or not np.isfinite(x).all():
            raise RuntimeError("Invalid locked feature realization")
        bank.append(x)
        endpoint_bank.append(assigned)
    return bank, pd.DataFrame(audit), endpoint_bank


def equal_well_weights(wells: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(wells, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return weights / weights.mean()


def _fit_model(x, y, wells, c_value):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, penalty="l2", max_iter=4000, random_state=20261023),
    )
    model.fit(x, y, logisticregression__sample_weight=equal_well_weights(wells))
    return model


def _scores(model, x):
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=float)
    return logit(np.clip(model.predict_proba(x)[:, 1], EPS, 1 - EPS))


def _plate_offsets(scores, y, wells, plates, baseline):
    offsets = {}
    for plate in sorted(np.unique(plates[baseline])):
        selected = baseline & (plates == plate)
        weights = equal_well_weights(wells[selected])
        target = float(np.average(y[selected], weights=weights))
        offsets[int(plate)] = float(brentq(
            lambda shift: np.average(expit(scores[selected] + shift), weights=weights) - target,
            -60, 60, xtol=1e-10,
        ))
    return offsets


def fit_locked_predictions(data, feature_bank, membership, config):
    frame = data.merge(
        membership, on=["plate", "well_id", "condition_label"],
        how="left", validate="many_to_one",
    )
    for column in ["baseline_allowed", "relationship_allowed"]:
        frame[column] = frame[column].fillna(False).astype(bool)
    if frame.baseline_allowed.groupby(frame.well_id).first().sum() != 91:
        raise RuntimeError("Frozen baseline manifest no longer identifies 91 wells")
    if frame.relationship_allowed.groupby(frame.well_id).first().sum() != 107:
        raise RuntimeError("Frozen relationship manifest no longer identifies 107 wells")
    y = frame.infected.to_numpy(int)
    wells = frame.well_id.to_numpy(int)
    plates = frame.plate.to_numpy(int)
    relationship = frame.relationship_allowed.to_numpy(bool)
    baseline = frame.baseline_allowed.to_numpy(bool)
    predictions = []
    for x in feature_bank:
        model = _fit_model(x[relationship], y[relationship], wells[relationship], float(config["C"]))
        scores = _scores(model, x)
        offsets = _plate_offsets(scores, y, wells, plates, baseline)
        predictions.append(expit(scores + np.array([offsets[int(p)] for p in plates])))
    return frame, np.mean(predictions, axis=0)


def summarize_wells(data: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    frame = data.assign(expected_cell=prediction)
    baseline = []
    for (plate, well_id), well in frame.loc[frame.baseline_allowed].groupby(["plate", "well_id"]):
        baseline.append({"plate": int(plate), "well_id": int(well_id), "fraction": float(well.infected.mean())})
    baseline_by_plate = pd.DataFrame(baseline).groupby("plate").fraction.mean().to_dict()
    rows = []
    for (plate, well_id), well in frame.groupby(["plate", "well_id"], sort=False):
        n_cells = len(well)
        n_infected = int(well.infected.sum())
        observed = (n_infected + .5) / (n_cells + 1)
        corrected_expected = float(well.expected_cell.mean())
        raw_expected = float(baseline_by_plate[int(plate)])
        raw_effect = float(np.log2(observed / raw_expected))
        corrected_effect = float(np.log2(observed / corrected_expected))
        rows.append({
            "plate": int(plate), "well_id": int(well_id),
            "condition_label": str(well.condition_label.iloc[0]),
            "n_cells": int(n_cells), "n_infected": n_infected, "observed": observed,
            "raw_expected_plate_baseline": raw_expected, "corrected_expected": corrected_expected,
            "raw_log2_effect": raw_effect, "corrected_log2_effect": corrected_effect,
            "shift_toward_zero": abs(raw_effect) - abs(corrected_effect),
            "signed_correction": corrected_effect - raw_effect,
            "baseline_allowed": bool(well.baseline_allowed.iloc[0]),
            "relationship_allowed": bool(well.relationship_allowed.iloc[0]),
        })
    out = pd.DataFrame(rows)
    out["log2_actual_over_expected"] = out.corrected_log2_effect
    out["condition_label_lower"] = out.condition_label.str.lower()
    out["excluded_from_summary"] = False
    return out


def regenerate(h5_path: Path, summary: pd.DataFrame, membership_path: Path, config_path: Path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_family") != "logistic_regression" or float(config.get("C")) != .01:
        raise RuntimeError("Unexpected locked infection model specification")
    if config.get("features") != FEATURES or int(config.get("measurement_draws")) != N_DRAWS:
        raise RuntimeError("Locked model feature/draw specification differs from implementation")
    membership = pd.read_csv(membership_path)
    cohort, cube, broad, descriptive_cube = build_locked_cohort(h5_path, summary)
    feature_bank, assignments, endpoint_bank = build_feature_draws(cohort, cube)
    descriptive = build_descriptive_state_features(cohort, descriptive_cube)
    fitted, prediction = fit_locked_predictions(cohort, feature_bank, membership, config)
    wells = summarize_wells(fitted, prediction)
    return {
        "broad_cells": broad, "cells": fitted, "feature_bank": feature_bank,
        "descriptive_features": descriptive,
        "assignments": assignments, "endpoint_bank": endpoint_bank,
        "prediction": prediction, "wells": wells,
    }
