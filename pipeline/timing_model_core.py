"""Exploratory timing-hit analysis matched to the probability-hit framework.

No effect-size threshold is applied. Each stage receives a continuous log timing
model using the covariates and frozen references of its probability model. Cell
residuals are evaluated by a Gaussian random-well model, the continuous analogue
of the logistic-normal probability test.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, kstest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(r".")
CODE = ROOT / "intermediate/probability_models" / "pipeline"
REPRO = ROOT / "artifacts" / "Reproducibility"
OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "timing_model"
)
SCREEN_H5 = ROOT / "data/screen_analysis_export_final.h5"
SUMMARY_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi"
ENTRY_CACHE = ROOT / "intermediate/probability_models/entry_model/cache"
REPLICATION_CELLS = ROOT / (
    "artifacts/figure_3/tables/"
    "Figure3_replication_model_ntwt_vs_ntwt3xwt_cell_predictions.csv"
)
EXPORT_CELLS = ROOT / "data/export_probability_core_covariates_all_genes_selected_cells_updated.csv"

MIN_WELL = 10
MIN_TOTAL = 31
TAU_BOOTSTRAPS = 500
TAU_QUANTILE = 0.80
NULL_SIMULATIONS = 100_000
RNG_SEED = 20261127
EPS = 1e-300
PLATE_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8))
EXCLUDED_TESTS = {"nt", "wt", "3xwt", "bafa", "p1-11b", "p1_11b"}

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPRO))
sys.path.insert(0, str(CODE))
import repro_infection_locked as locked  # noqa: E402
import screen_analysis_summary_loader as summary_loader  # noqa: E402


@dataclass
class TimingWell:
    condition_key: str
    well_id: int
    plate: int
    residuals: np.ndarray

    @property
    def n(self) -> int:
        return int(self.residuals.size)

    @property
    def mean(self) -> float:
        return float(np.mean(self.residuals))

    @property
    def sampling_variance(self) -> float:
        if self.n <= 1:
            return math.inf
        return float(np.var(self.residuals, ddof=1) / self.n)


def bh_adjust(values: pd.Series) -> pd.Series:
    p = pd.to_numeric(values, errors="coerce").to_numpy(float)
    result = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    if pv.size:
        order = np.argsort(pv)
        ranked = pv[order]
        adjusted = np.minimum.accumulate((ranked * pv.size / np.arange(1, pv.size + 1))[::-1])[::-1]
        restored = np.empty_like(adjusted)
        restored[order] = np.minimum(adjusted, 1.0)
        result[valid] = restored
    return pd.Series(result, index=values.index)


def equal_well_weights(wells: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(wells, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return weights / weights.mean()


def log_timing(interval_tp: pd.Series | np.ndarray, subtract_first: bool = False) -> np.ndarray:
    interval = np.asarray(interval_tp, dtype=float)
    interval = np.maximum(interval - 1.0, 0.0) if subtract_first else np.maximum(interval, 0.0)
    return np.log2(1.0 + 15.0 * interval)


def load_summary() -> pd.DataFrame:
    with h5py.File(SCREEN_H5, "r") as h5:
        return summary_loader.load_summary_df(h5, SUMMARY_GROUP, include_ran=True)


def fit_tau(replicates: list[TimingWell]) -> tuple[float, float]:
    means = np.asarray([x.mean for x in replicates], dtype=float)
    variances = np.asarray([x.sampling_variance for x in replicates], dtype=float)
    valid = np.isfinite(means) & np.isfinite(variances) & (variances > 0)
    means, variances = means[valid], variances[valid]
    if means.size < 3:
        raise RuntimeError("At least three held-out control wells are required")

    def objective(log_tau: float) -> float:
        tau2 = math.exp(2.0 * log_tau)
        weights = 1.0 / (variances + tau2)
        mu = float(np.sum(weights * means) / np.sum(weights))
        return float(0.5 * np.sum(np.log(variances + tau2) + (means - mu) ** 2 * weights))

    optimum = minimize_scalar(objective, bounds=(-12.0, 3.0), method="bounded")
    tau = float(math.exp(optimum.x))
    weights = 1.0 / (variances + tau**2)
    mu = float(np.sum(weights * means) / np.sum(weights))
    return tau, mu


def bootstrap_tau(replicates: list[TimingWell], rng: np.random.Generator) -> np.ndarray:
    draws = []
    for _ in range(TAU_BOOTSTRAPS):
        sampled = [replicates[i] for i in rng.integers(0, len(replicates), len(replicates))]
        try:
            draws.append(fit_tau(sampled)[0])
        except RuntimeError:
            continue
    if len(draws) < TAU_BOOTSTRAPS * 0.9:
        raise RuntimeError("Too many failed heterogeneity bootstrap fits")
    return np.asarray(draws, dtype=float)


def test_replicates(
    replicates: list[TimingWell], tau: float, rng: np.random.Generator
) -> dict[str, float | int | str]:
    means = np.asarray([x.mean for x in replicates], dtype=float)
    within = np.asarray([x.sampling_variance for x in replicates], dtype=float)
    valid = np.isfinite(means) & np.isfinite(within) & (within > 0)
    means, within = means[valid], within[valid]
    used = [x for x, keep in zip(replicates, valid) if keep]
    if means.size < 2:
        raise RuntimeError("A timing test requires two informative replicate wells")
    total_variance = within + tau**2
    weights = 1.0 / total_variance
    beta = float(np.sum(weights * means) / np.sum(weights))
    statistic = float(beta**2 * np.sum(weights))
    p_analytical = float(chi2.sf(statistic, 1))
    simulated = rng.normal(0.0, np.sqrt(total_variance), size=(NULL_SIMULATIONS, means.size))
    sim_beta = np.sum(simulated * weights, axis=1) / np.sum(weights)
    sim_stat = sim_beta**2 * np.sum(weights)
    exceedances = int(np.sum(sim_stat >= statistic))
    p_empirical = float((exceedances + 1) / (NULL_SIMULATIONS + 1))
    cell_weighted = float(np.average([x.mean for x in used], weights=[x.n for x in used]))
    return {
        "hierarchical_effect_log2_timing": beta,
        "cell_weighted_effect_log2_timing": cell_weighted,
        "lrt_statistic": statistic,
        "p_analytical": p_analytical,
        "p_parametric_plus_one": p_empirical,
        "null_exceedances": exceedances,
        "n_wells": int(len(used)),
        "total_cells": int(sum(x.n for x in used)),
        "min_well_cells": int(min(x.n for x in used)),
        "well_effects": ";".join(f"{x.mean:.8g}" for x in used),
        "well_ids": ";".join(str(x.well_id) for x in used),
        "plate_pair": "+".join(str(x.plate) for x in used),
    }


def build_wells(frame: pd.DataFrame) -> list[TimingWell]:
    rows = []
    for (condition, plate, well), block in frame.groupby(
        ["condition_key", "plate", "well_id"], sort=True
    ):
        residuals = block["timing_residual"].dropna().to_numpy(float)
        if residuals.size >= MIN_WELL:
            rows.append(TimingWell(str(condition), int(well), int(plate), residuals))
    return rows


def eligible_conditions(wells: list[TimingWell]) -> list[str]:
    table = pd.DataFrame(
        [{"condition_key": x.condition_key, "n": x.n, "well_id": x.well_id} for x in wells]
    )
    summary = table.groupby("condition_key").agg(n_wells=("well_id", "nunique"), total=("n", "sum"))
    return sorted(
        key for key, row in summary.iterrows()
        if row.n_wells == 2 and row.total >= MIN_TOTAL and key not in EXCLUDED_TESTS and key != "np"
    )


def test_np_fair_pairs(
    wells: list[TimingWell], tau: float, rng: np.random.Generator
) -> dict[str, float | int | str] | None:
    np_wells = [x for x in wells if x.condition_key == "np"]
    by_plate: dict[int, list[TimingWell]] = {}
    for well in np_wells:
        by_plate.setdefault(well.plate, []).append(well)
    rows = []
    for first, second in PLATE_PAIRS:
        for a in by_plate.get(first, []):
            for b in by_plate.get(second, []):
                rows.append(test_replicates([a, b], tau, rng))
    if not rows:
        return None
    table = pd.DataFrame(rows)
    return {
        "hierarchical_effect_log2_timing": float(table.hierarchical_effect_log2_timing.mean()),
        "cell_weighted_effect_log2_timing": float(table.cell_weighted_effect_log2_timing.mean()),
        "lrt_statistic": float(table.lrt_statistic.mean()),
        "p_analytical": float(np.exp(np.log(table.p_analytical.clip(lower=EPS)).mean())),
        "p_parametric_plus_one": float(np.exp(np.log(table.p_parametric_plus_one.clip(lower=EPS)).mean())),
        "null_exceedances": int(table.null_exceedances.sum()),
        "n_wells": 2,
        "total_cells": int(sum(x.n for x in np_wells)),
        "min_well_cells": int(min(x.n for x in np_wells)),
        "well_effects": "fair-pair average",
        "well_ids": ";".join(str(x.well_id) for x in np_wells),
        "plate_pair": "fair pairs 1+4;2+5;3+6;7+8",
    }


def tune_entry_alpha(cells: pd.DataFrame, features: np.ndarray, response: np.ndarray) -> tuple[float, pd.DataFrame]:
    mask = cells.relationship_allowed.to_numpy(bool) & np.isfinite(response)
    x, y = features[mask], response[mask]
    wells = cells.loc[mask, "well_id"].to_numpy(int)
    candidates = (0.1, 1.0, 10.0, 100.0, 1000.0)
    rows = []
    for alpha in candidates:
        losses = []
        for train, test in GroupKFold(n_splits=5).split(x, y, groups=wells):
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(x[train], y[train], ridge__sample_weight=equal_well_weights(wells[train]))
            prediction = model.predict(x[test])
            losses.append(float(np.average((y[test] - prediction) ** 2, weights=equal_well_weights(wells[test]))))
        rows.append({"alpha": alpha, "grouped_cv_equal_well_mse": float(np.mean(losses))})
    table = pd.DataFrame(rows).sort_values("alpha")
    best = float(table.loc[table.grouped_cv_equal_well_mse.idxmin(), "alpha"])
    return best, table


def entry_predictions(
    cells: pd.DataFrame, bank: list[np.ndarray], response: np.ndarray,
    alpha: float, excluded_wells: set[int],
) -> np.ndarray:
    timing = np.isfinite(response)
    excluded = cells.well_id.isin(excluded_wells).to_numpy()
    relationship = cells.relationship_allowed.to_numpy(bool) & timing & ~excluded
    baseline = cells.baseline_allowed.to_numpy(bool) & timing & ~excluded
    plates = cells.plate.to_numpy(int)
    wells = cells.well_id.to_numpy(int)
    predictions = []
    for x in bank:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(
            x[relationship], response[relationship],
            ridge__sample_weight=equal_well_weights(wells[relationship]),
        )
        predicted = model.predict(x)
        for plate in np.unique(plates[timing]):
            source = baseline & (plates == plate)
            if not source.any():
                raise RuntimeError(f"Entry timing baseline unavailable on plate {plate}")
            offset = float(np.average(
                response[source] - predicted[source],
                weights=equal_well_weights(wells[source]),
            ))
            predicted[plates == plate] += offset
        predictions.append(predicted)
    return np.mean(predictions, axis=0)


def prepare_entry() -> tuple[pd.DataFrame, list[TimingWell], list[TimingWell], dict]:
    cells = pd.read_csv(ENTRY_CACHE / "locked_cells.csv.gz")
    archive = np.load(ENTRY_CACHE / "locked_features_and_prediction.npz")
    bank = [np.asarray(archive[f"draw_{i}"], dtype=float) for i in range(locked.N_DRAWS)]
    cells["condition_key"] = cells.condition_label.astype(str).str.lower()
    response = np.full(len(cells), np.nan)
    positive = cells.infected.eq(1) & cells.onset.notna()
    response[positive] = log_timing(cells.loc[positive, "onset"], subtract_first=True)
    alpha, alpha_table = tune_entry_alpha(cells, np.mean(bank, axis=0), response)
    alpha_table.to_csv(OUT / "entry_ridge_alpha_grouped_cv.csv", index=False)
    base = entry_predictions(cells, bank, response, alpha, set())
    timed = cells.loc[positive].copy()
    timed["timing_response"] = response[positive]
    timed["timing_expected"] = base[positive]
    timed["timing_residual"] = timed.timing_response - timed.timing_expected
    controls = []
    for well_id in sorted(timed.loc[timed.condition_key.isin({"nt", "np"}), "well_id"].unique()):
        prediction = entry_predictions(cells, bank, response, alpha, {int(well_id)})
        block_mask = positive & cells.well_id.eq(well_id).to_numpy()
        block = cells.loc[block_mask, ["condition_key", "plate", "well_id"]].copy()
        block["timing_residual"] = response[block_mask] - prediction[block_mask]
        controls.extend(build_wells(block))
    wells = []
    for condition, block in timed.groupby("condition_key", sort=True):
        target_wells = set(block.well_id.astype(int))
        participates = bool(
            cells.loc[cells.condition_key.eq(condition), ["baseline_allowed", "relationship_allowed"]]
            .to_numpy(bool).any()
        )
        if participates:
            prediction = entry_predictions(cells, bank, response, alpha, target_wells)
            target = positive & cells.condition_key.eq(condition).to_numpy()
            block = cells.loc[target, ["condition_key", "plate", "well_id"]].copy()
            block["timing_residual"] = response[target] - prediction[target]
        wells.extend(build_wells(block))
    return timed, wells, controls, {"model": "global standardized ridge", "alpha": alpha}


REPLICATION_FEATURES = [
    "feature43_max_pre9", "phase_g1", "phase_mid", "phase_g2", "well_infected_fraction"
]


def fit_replication_plate(train: pd.DataFrame) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=20,
        random_state=0, n_jobs=-1,
    )
    model.fit(train[REPLICATION_FEATURES].to_numpy(float), train.timing_response.to_numpy(float))
    return model


def replication_expected(cells: pd.DataFrame, excluded_wells: set[int]) -> np.ndarray:
    result = np.full(len(cells), np.nan)
    for plate, block in cells.groupby("plate", sort=True):
        train = block.loc[
            block.condition_key.isin({"nt", "wt"}) & ~block.well_id.isin(excluded_wells)
        ].dropna(subset=REPLICATION_FEATURES + ["timing_response"])
        if len(train) < 80:
            continue
        model = fit_replication_plate(train)
        predicted = model.predict(block[REPLICATION_FEATURES].to_numpy(float))
        baseline = block.loc[
            block.condition_key.isin({"nt", "wt"})
            & ~block.well_id.isin(excluded_wells)
            & block.timing_response.notna()
        ]
        baseline_pos = block.index.get_indexer(baseline.index)
        offset = float(np.average(
            baseline.timing_response.to_numpy(float) - predicted[baseline_pos],
            weights=equal_well_weights(baseline.well_id.to_numpy(int)),
        ))
        result[block.index] = predicted + offset
    return result


def prepare_replication() -> tuple[pd.DataFrame, list[TimingWell], list[TimingWell], dict]:
    cells = pd.read_csv(REPLICATION_CELLS)
    cells = cells.loc[cells.model_name.eq("nt_wt_only")].copy().reset_index(drop=True)
    cells["condition_key"] = cells.condition_label.astype(str).str.lower()
    cells["timing_response"] = np.where(
        cells.replicating_ever.eq(1) & cells.time_rep_minus_inf.notna(),
        log_timing(cells.time_rep_minus_inf), np.nan,
    )
    cells = cells.dropna(subset=REPLICATION_FEATURES).copy().reset_index(drop=True)
    cells["timing_expected"] = replication_expected(cells, set())
    cells["timing_residual"] = cells.timing_response - cells.timing_expected
    timed = cells.loc[cells.timing_response.notna()].copy()
    controls = []
    for well_id in sorted(timed.loc[timed.condition_key.isin({"nt", "wt"}), "well_id"].unique()):
        prediction = replication_expected(cells, {int(well_id)})
        mask = cells.well_id.eq(well_id) & cells.timing_response.notna()
        block = cells.loc[mask, ["condition_key", "plate", "well_id", "timing_response"]].copy()
        block["timing_residual"] = block.timing_response - prediction[block.index]
        controls.extend(build_wells(block))
    return timed, build_wells(timed), controls, {
        "model": "per-plate random-forest regressor",
        "features": ";".join(REPLICATION_FEATURES),
    }


EXPORT_FEATURES = [
    "phase_g1", "phase_mid", "phase_g2", "well_infected_fraction", "well_replication_fraction"
]


def fit_export_plate(train: pd.DataFrame) -> object:
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(train[EXPORT_FEATURES].to_numpy(float), train.timing_response.to_numpy(float))
    return model


def export_expected(cells: pd.DataFrame, excluded_wells: set[int]) -> np.ndarray:
    result = np.full(len(cells), np.nan)
    for plate, block in cells.groupby("plate", sort=True):
        train = block.loc[
            block.condition_key.isin({"nt", "wt"}) & ~block.well_id.isin(excluded_wells)
        ].dropna(subset=EXPORT_FEATURES + ["timing_response"])
        if len(train) < 40:
            continue
        model = fit_export_plate(train)
        prediction_frame = block.copy()
        for feature in ["well_infected_fraction", "well_replication_fraction"]:
            prediction_frame[feature] = prediction_frame[feature].clip(train[feature].min(), train[feature].max())
        predicted = model.predict(prediction_frame[EXPORT_FEATURES].to_numpy(float))
        baseline = block.loc[
            block.condition_key.isin({"nt", "wt"})
            & ~block.well_id.isin(excluded_wells)
            & block.timing_response.notna()
        ]
        baseline_pos = block.index.get_indexer(baseline.index)
        offset = float(np.average(
            baseline.timing_response.to_numpy(float) - predicted[baseline_pos],
            weights=equal_well_weights(baseline.well_id.to_numpy(int)),
        ))
        result[block.index] = predicted + offset
    return result


def prepare_export(summary: pd.DataFrame) -> tuple[pd.DataFrame, list[TimingWell], list[TimingWell], dict]:
    cells = pd.read_csv(EXPORT_CELLS)
    timing = summary[["unique_cell_label_all", "time_exp_minus_rep"]].copy()
    timing = timing.rename(columns={"unique_cell_label_all": "cell_id"}).drop_duplicates("cell_id")
    cells = cells.merge(timing, on="cell_id", how="left", validate="one_to_one")
    cells["condition_key"] = cells.condition_label.astype(str).str.lower()
    valid = cells.exporting_ever.eq(1) & cells.time_exp_minus_rep.ge(3)
    cells["timing_response"] = np.where(valid, log_timing(cells.time_exp_minus_rep), np.nan)
    cells = cells.dropna(subset=EXPORT_FEATURES).copy().reset_index(drop=True)
    cells["timing_expected"] = export_expected(cells, set())
    cells["timing_residual"] = cells.timing_response - cells.timing_expected
    timed = cells.loc[cells.timing_response.notna()].copy()
    controls = []
    for well_id in sorted(timed.loc[timed.condition_key.isin({"nt", "wt"}), "well_id"].unique()):
        prediction = export_expected(cells, {int(well_id)})
        mask = cells.well_id.eq(well_id) & cells.timing_response.notna()
        block = cells.loc[mask, ["condition_key", "plate", "well_id", "timing_response"]].copy()
        block["timing_residual"] = block.timing_response - prediction[block.index]
        controls.extend(build_wells(block))
    return timed, build_wells(timed), controls, {
        "model": "per-plate standardized ridge", "alpha": 1.0,
        "features": ";".join(EXPORT_FEATURES), "minimum_export_delay_tp": 3,
    }


def control_pair_calibration(
    controls: list[TimingWell], tau: float, rng: np.random.Generator
) -> pd.DataFrame:
    by_plate: dict[int, list[TimingWell]] = {}
    for rep in controls:
        by_plate.setdefault(rep.plate, []).append(rep)
    rows = []
    for first, second in PLATE_PAIRS:
        for a in by_plate.get(first, []):
            for b in by_plate.get(second, []):
                rows.append({"well_a": a.well_id, "well_b": b.well_id, **test_replicates([a, b], tau, rng)})
    return pd.DataFrame(rows)


def analyze_phenotype(
    phenotype: str, timed: pd.DataFrame, wells: list[TimingWell],
    controls: list[TimingWell], model_info: dict, rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    tau_point, control_mean = fit_tau(controls)
    tau_draws = bootstrap_tau(controls, rng)
    tau = float(np.quantile(tau_draws, TAU_QUANTILE))
    rows = []
    for condition in eligible_conditions(wells):
        reps = [x for x in wells if x.condition_key == condition]
        rows.append({"phenotype": phenotype, "condition_key": condition, **test_replicates(reps, tau, rng)})
    if phenotype in {"replication", "export"}:
        np_result = test_np_fair_pairs(wells, tau, rng)
        if np_result is not None:
            rows.append({"phenotype": phenotype, "condition_key": "np", **np_result})
    result = pd.DataFrame(rows)
    result["q_bh_analytical"] = bh_adjust(result.p_analytical)
    result["q_bh_parametric_plus_one"] = bh_adjust(result.p_parametric_plus_one)
    result["bh_hit_no_effect_threshold"] = result.q_bh_analytical.lt(0.05)
    calibration = control_pair_calibration(controls, tau, rng)
    ks = kstest(calibration.p_analytical, "uniform") if len(calibration) else None
    summary = {
        "phenotype": phenotype,
        "n_timed_cells": int(len(timed)),
        "n_timed_wells": int(timed.well_id.nunique()),
        "n_crossfit_control_wells": int(len(controls)),
        "n_tested_conditions": int(len(result)),
        "n_bh_hits_no_effect_threshold": int(result.bh_hit_no_effect_threshold.sum()),
        "tau_point": tau_point,
        "tau_bootstrap_median": float(np.median(tau_draws)),
        "tau_bootstrap_q80": tau,
        "tau_bootstrap_p025": float(np.quantile(tau_draws, 0.025)),
        "tau_bootstrap_p975": float(np.quantile(tau_draws, 0.975)),
        "crossfit_control_mean": control_mean,
        "control_pair_fraction_p_lt_0_05": float((calibration.p_analytical < 0.05).mean()) if len(calibration) else np.nan,
        "control_pair_ks_uniform_p": float(ks.pvalue) if ks is not None else np.nan,
        "model_info": json.dumps(model_info, sort_keys=True),
    }
    return result, summary, calibration


def plot_results(frame: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=220)
    colors = {False: "#c8cdd3", True: "#d73027"}
    for ax, phenotype in zip(axes, ["entry", "replication", "export"]):
        block = frame.loc[frame.phenotype.eq(phenotype)].copy()
        for hit, group in block.groupby("bh_hit_no_effect_threshold"):
            ax.scatter(
                group.hierarchical_effect_log2_timing,
                -np.log10(group.q_bh_analytical.clip(lower=EPS)),
                s=32 if hit else 20, color=colors[bool(hit)], edgecolor="#263238",
                linewidth=0.5 if hit else 0.2, alpha=0.95 if hit else 0.7,
            )
        for row in block.loc[block.bh_hit_no_effect_threshold].itertuples(index=False):
            ax.annotate(
                row.condition_key.upper(),
                (row.hierarchical_effect_log2_timing, -math.log10(max(row.q_bh_analytical, EPS))),
                xytext=(3, 3), textcoords="offset points", fontsize=7,
            )
        ax.axhline(-math.log10(0.05), color="#56616f", linestyle="--", linewidth=1)
        ax.axvline(0, color="#8a939d", linewidth=0.8)
        ax.set_title(phenotype.capitalize())
        ax.set_xlabel("Hierarchical timing effect (log2)")
        ax.set_ylabel("-log10(BH-adjusted p)")
    fig.suptitle("Exploratory probability-matched timing tests; no effect-size threshold", y=1.02)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"probability_matched_timing_bh.{suffix}", bbox_inches="tight")
    plt.close(fig)


def write_readme(summary: pd.DataFrame, results: pd.DataFrame) -> None:
    lines = [
        "# Probability-matched exploratory timing analysis", "",
        "This analysis is exploratory and does not replace manuscript hit calls.",
        "It applies no timing effect-size threshold; `BH-adjusted p < 0.05` is the only analysis rule.", "",
        "## Shared inferential design", "",
        "- outcome: `log2(1 + timing in minutes)`;",
        "- cell-specific expected timing from the probability model's frozen references and covariates;",
        "- one common perturbation effect plus control-derived random-well heterogeneity;",
        "- heterogeneity fixed to the q80 of 500 control-well bootstrap estimates;",
        "- 100,000-draw parametric-null calibration retained beside the analytical p-value;",
        "- BH correction separately within each phenotype;",
        "- two wells with >=10 timed cells each and >30 timed cells in total;",
        "- no effect-size threshold.", "",
        "## Calibration summary", "", "```text", summary.to_string(index=False), "```", "",
        "## BH discoveries", "",
    ]
    for phenotype in ["entry", "replication", "export"]:
        hits = results.loc[
            results.phenotype.eq(phenotype) & results.bh_hit_no_effect_threshold
        ].sort_values("q_bh_analytical")
        lines.extend([f"### {phenotype.capitalize()} ({len(hits)})", ""])
        if hits.empty:
            lines.append("None.")
        else:
            lines.extend([
                "```text",
                hits[[
                    "condition_key", "hierarchical_effect_log2_timing", "p_analytical",
                    "q_bh_analytical", "p_parametric_plus_one", "n_wells", "total_cells",
                ]].to_string(index=False),
                "```",
            ])
        lines.append("")
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    summary_h5 = load_summary()
    prepared = {
        "entry": prepare_entry(),
        "replication": prepare_replication(),
        "export": prepare_export(summary_h5),
    }
    result_frames, summaries, calibration_frames = [], [], []
    for phenotype, (timed, wells, controls, model_info) in prepared.items():
        timed.to_csv(OUT / f"{phenotype}_timed_cells_with_expected.csv.gz", index=False, compression="gzip")
        pd.DataFrame([
            {
                "condition_key": x.condition_key, "plate": x.plate, "well_id": x.well_id,
                "n_cells": x.n, "mean_residual": x.mean, "sampling_variance": x.sampling_variance,
                "is_crossfit_control": False,
            }
            for x in wells
        ] + [
            {
                "condition_key": x.condition_key, "plate": x.plate, "well_id": x.well_id,
                "n_cells": x.n, "mean_residual": x.mean, "sampling_variance": x.sampling_variance,
                "is_crossfit_control": True,
            }
            for x in controls
        ]).to_csv(OUT / f"{phenotype}_well_residuals.csv", index=False)
        result, stage_summary, calibration = analyze_phenotype(
            phenotype, timed, wells, controls, model_info, rng
        )
        result_frames.append(result)
        summaries.append(stage_summary)
        calibration.insert(0, "phenotype", phenotype)
        calibration_frames.append(calibration)
        print(f"{phenotype}: tested {len(result)}, BH hits {int(result.bh_hit_no_effect_threshold.sum())}", flush=True)
    results = pd.concat(result_frames, ignore_index=True)
    summary = pd.DataFrame(summaries)
    calibration = pd.concat(calibration_frames, ignore_index=True)
    results.to_csv(OUT / "probability_matched_timing_tests.csv", index=False)
    summary.to_csv(OUT / "probability_matched_timing_summary.csv", index=False)
    calibration.to_csv(OUT / "heldout_control_pair_calibration.csv", index=False)
    plot_results(results)
    write_readme(summary, results)


if __name__ == "__main__":
    main()
