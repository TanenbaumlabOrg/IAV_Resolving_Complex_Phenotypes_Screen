"""Analysis analysis: hierarchical cell-level inference for vRNP entry.

This script does not replace manuscript hit calls. It evaluates whether binary
cell outcomes can improve precision while preserving unexplained variation at
the experimental-replicate level.

Design:
* one binary outcome per eligible cell track;
* locked correction probability used as a cell-specific offset;
* both replicates of a tested perturbation removed from relationship fitting
  and plate-offset estimation before prediction;
* common perturbation effect plus a random intercept for each replicate;
* replicate heterogeneity estimated from individually held-out NT/NP wells;
* two-sided likelihood-ratio support calibrated by parametric bootstrap;
* no multiple-testing adjustment and no strong/weak classification.

The declared HDF5 does not store cell coordinates. The planned spatial-block
sensitivity is therefore reported as unavailable rather than approximated with
a density feature.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, logsumexp
from scipy.stats import chi2, genpareto, kstest, mannwhitneyu, ttest_ind


ROOT = Path(r".")
REPRO = ROOT / "artifacts" / "Reproducibility"
SCREEN_H5 = ROOT / "data" / "screen_analysis_export_final.h5"
MEMBERSHIP = ROOT / (
    "artifacts/figure_2/tables/"
    "Locked_Infection_Relationship_Pool/all_well_membership_flags.csv"
)
MODEL_CONFIG = ROOT / (
    "artifacts/figure_2/tables/"
    "Locked_Infection_Correction_Model/locked_infection_correction_model.json"
)
CURRENT_RESULTS = ROOT / (
    "artifacts/figure_2/tables/"
    "Figure2_infection_probability_ebayes_volcano_table.csv"
)
OUT = ROOT / "intermediate/probability_models" / "entry_model"
CACHE = OUT / "cache"
PREDICTION_CACHE = CACHE / "leave_target_out_predictions"
SUMMARY_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi"
CONTROL_NAMES = {"nt", "np"}
EXCLUDED_DISPLAY = {"bafa", "wt", "3xwt"}
RNG_SEED = 20261112
EPS = 1e-8

warnings.filterwarnings(
    "ignore",
    message="'penalty' was deprecated",
    category=FutureWarning,
)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPRO))
import repro_infection_locked as locked  # noqa: E402
import screen_analysis_summary_loader as summary_loader  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=50_000)
    parser.add_argument("--quadrature", type=int, default=11)
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    return parser.parse_args()


def load_summary() -> pd.DataFrame:
    with h5py.File(SCREEN_H5, "r") as h5:
        return summary_loader.load_summary_df(h5, SUMMARY_GROUP, include_ran=True)


def prepare() -> None:
    """Reconstruct and cache only HDF5-derived locked inputs."""
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    print("Reconstructing locked cohort/features from HDF5...", flush=True)
    result = locked.regenerate(SCREEN_H5, load_summary(), MEMBERSHIP, MODEL_CONFIG)
    result["cells"].to_csv(CACHE / "locked_cells.csv.gz", index=False, compression="gzip")
    arrays = {
        f"draw_{i}": np.asarray(x, dtype=np.float32)
        for i, x in enumerate(result["feature_bank"])
    }
    arrays["base_prediction"] = np.asarray(result["prediction"], dtype=np.float32)
    np.savez_compressed(CACHE / "locked_features_and_prediction.npz", **arrays)
    result["wells"].to_csv(CACHE / "locked_well_effects.csv", index=False)
    result["assignments"].to_csv(CACHE / "measurement_endpoint_audit.csv", index=False)
    print(
        f"Prepared {len(result['cells']):,} cells in "
        f"{result['cells'].well_id.nunique()} replicates.",
        flush=True,
    )


def load_prepared() -> tuple[pd.DataFrame, list[np.ndarray], np.ndarray, dict]:
    cells = pd.read_csv(CACHE / "locked_cells.csv.gz")
    archive = np.load(CACHE / "locked_features_and_prediction.npz")
    bank = [
        np.asarray(archive[f"draw_{i}"], dtype=float)
        for i in range(locked.N_DRAWS)
    ]
    base = np.asarray(archive["base_prediction"], dtype=float)
    config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    return cells, bank, base, config


def prediction_excluding(
    cells: pd.DataFrame,
    bank: list[np.ndarray],
    config: dict,
    excluded_wells: set[int],
) -> np.ndarray:
    """Refit all five draws after removing target wells from all model parts."""
    wells = cells.well_id.to_numpy(int)
    plates = cells.plate.to_numpy(int)
    y = cells.infected.to_numpy(int)
    excluded = np.isin(wells, list(excluded_wells))
    relationship = cells.relationship_allowed.to_numpy(bool) & ~excluded
    baseline = cells.baseline_allowed.to_numpy(bool) & ~excluded
    predictions = []
    for x in bank:
        model = locked._fit_model(
            x[relationship], y[relationship], wells[relationship], float(config["C"])
        )
        scores = locked._scores(model, x)
        offsets = locked._plate_offsets(scores, y, wells, plates, baseline)
        predictions.append(
            expit(scores + np.array([offsets[int(p)] for p in plates]))
        )
    return np.mean(predictions, axis=0)


def build_crossfit_offsets(
    cells: pd.DataFrame,
    bank: list[np.ndarray],
    base: np.ndarray,
    config: dict,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Create leave-target-out offsets for controls and eligible perturbations."""
    cells = cells.copy()
    PREDICTION_CACHE.mkdir(parents=True, exist_ok=True)
    cells["condition_key"] = cells.condition_label.astype(str).str.lower()
    predictions: dict[str, np.ndarray] = {}
    audit = []

    control_wells = (
        cells.loc[
            cells.condition_key.isin(CONTROL_NAMES),
            ["plate", "well_id", "condition_label"],
        ]
        .drop_duplicates()
        .sort_values(["plate", "well_id"])
    )
    for row in control_wells.itertuples(index=False):
        key = f"control_well_{int(row.well_id)}"
        cache_path = PREDICTION_CACHE / f"{key}.npy"
        if cache_path.exists():
            prediction = np.load(cache_path)
        else:
            prediction = prediction_excluding(cells, bank, config, {int(row.well_id)})
            np.save(cache_path, prediction.astype(np.float32))
        predictions[key] = prediction
        audit.append(
            {
                "target": key,
                "condition_label": row.condition_label,
                "excluded_wells": str(int(row.well_id)),
                "refit": True,
            }
        )
        print(f"Cross-fitted control well {row.well_id}", flush=True)

    per_well = (
        cells.groupby(["condition_key", "well_id"])
        .size()
        .rename("n")
        .reset_index()
    )
    retained = per_well.loc[per_well.n.ge(10)]
    eligibility = retained.groupby("condition_key").agg(
        n_wells=("well_id", "nunique"), total_cells=("n", "sum")
    )
    eligible = eligibility.query("n_wells >= 2 and total_cells > 30").index
    for condition_key in eligible:
        if condition_key in CONTROL_NAMES or condition_key in EXCLUDED_DISPLAY:
            continue
        target = cells.condition_key.eq(condition_key)
        target_wells = set(cells.loc[target, "well_id"].astype(int).unique())
        participates = bool(
            cells.loc[target, ["baseline_allowed", "relationship_allowed"]]
            .to_numpy(bool)
            .any()
        )
        cache_path = PREDICTION_CACHE / f"condition_{condition_key}.npy"
        if cache_path.exists():
            prediction = np.load(cache_path)
        elif participates:
            prediction = prediction_excluding(cells, bank, config, target_wells)
            np.save(cache_path, prediction.astype(np.float32))
        else:
            prediction = base
        predictions[str(condition_key)] = prediction
        audit.append(
            {
                "target": str(condition_key),
                "condition_label": str(cells.loc[target, "condition_label"].iloc[0]),
                "excluded_wells": ";".join(map(str, sorted(target_wells))),
                "refit": participates,
            }
        )
        status = "refit" if participates else "unchanged locked model"
        print(f"Prepared {condition_key}: {status}", flush=True)
    return pd.DataFrame(audit), predictions


@dataclass
class Replicate:
    well_id: int
    plate: int
    y: np.ndarray
    p0: np.ndarray

    @property
    def offsets(self) -> np.ndarray:
        p = np.clip(self.p0, EPS, 1 - EPS)
        return np.log(p / (1 - p))

    @property
    def successes(self) -> int:
        return int(self.y.sum())


class LogisticNormal:
    """Logistic-normal likelihood with adaptive integration.

    Observed likelihoods use adaptive Gaussian-Hermite quadrature. Bootstrap
    likelihood tables retain a dense, high-order fixed rule because they must
    evaluate every possible success count on a beta grid.
    """

    def __init__(self, quadrature: int = 11, table_quadrature: int = 201):
        self.nodes, weights = hermgauss(quadrature)
        self.log_weights = np.log(weights)
        self.table_nodes, table_weights = hermgauss(table_quadrature)
        self.table_log_weights = np.log(table_weights) - 0.5 * np.log(np.pi)

    @staticmethod
    def _kernel(
        u: float | np.ndarray,
        beta: float,
        rep: Replicate,
        tau: float,
        successes: int,
    ) -> float | np.ndarray:
        values = np.asarray(u)
        shift = beta + values
        if values.ndim:
            cumulant = np.logaddexp(
                0.0, rep.offsets[:, None] + shift.reshape(1, -1)
            ).sum(axis=0)
        else:
            cumulant = np.logaddexp(0.0, rep.offsets + shift).sum()
        return successes * shift - cumulant - 0.5 * (values / tau) ** 2

    def replicate_loglik(
        self,
        beta: float,
        rep: Replicate,
        tau: float,
        successes: int | None = None,
    ) -> float:
        s = rep.successes if successes is None else int(successes)
        mode = float(
            minimize_scalar(
                lambda value: -float(
                    self._kernel(float(value), beta, rep, tau, s)
                ),
                bounds=(-8.0, 8.0),
                method="bounded",
            ).x
        )
        probability = expit(rep.offsets + beta + mode)
        curvature = float(
            np.sum(probability * (1.0 - probability)) + 1.0 / tau**2
        )
        scale = 1.0 / math.sqrt(curvature)
        u = mode + math.sqrt(2.0) * scale * self.nodes
        kernel = self._kernel(u, beta, rep, tau, s)
        return float(
            math.log(scale / (tau * math.sqrt(math.pi)))
            + logsumexp(self.log_weights + kernel + self.nodes**2)
        )

    def loglik(self, beta: float, reps: list[Replicate], tau: float) -> float:
        return sum(self.replicate_loglik(beta, rep, tau) for rep in reps)

    def fit_beta(
        self, reps: list[Replicate], tau: float
    ) -> tuple[float, float, float]:
        fit = minimize_scalar(
            lambda b: -self.loglik(float(b), reps, tau),
            bounds=(-8.0, 8.0),
            method="bounded",
            options={"xatol": 1e-7},
        )
        beta = float(fit.x)
        ll_alt = -float(fit.fun)
        ll_null = self.loglik(0.0, reps, tau)
        statistic = max(0.0, 2.0 * (ll_alt - ll_null))
        return beta, statistic, ll_alt

    def fit_tau(
        self, reps: list[Replicate]
    ) -> tuple[float, pd.DataFrame]:
        def objective(log_tau: float) -> float:
            tau = math.exp(float(log_tau))
            return -sum(self.replicate_loglik(0.0, rep, tau) for rep in reps)

        fit = minimize_scalar(
            objective,
            bounds=(math.log(1e-4), math.log(3.0)),
            method="bounded",
        )
        tau = math.exp(float(fit.x))
        residuals = []
        for rep in reps:
            def penalized(u: float) -> float:
                return -(
                    rep.successes * u
                    - np.logaddexp(0.0, rep.offsets + u).sum()
                    - 0.5 * (u / tau) ** 2
                )

            mode = minimize_scalar(
                penalized, bounds=(-6, 6), method="bounded"
            ).x
            residuals.append(
                {
                    "well_id": rep.well_id,
                    "plate": rep.plate,
                    "residual_logit_mode": float(mode),
                    "n_cells": len(rep.y),
                    "observed": float(rep.y.mean()),
                    "expected": float(rep.p0.mean()),
                }
            )
        return tau, pd.DataFrame(residuals)

    def profile_interval(
        self,
        reps: list[Replicate],
        tau: float,
        beta_hat: float,
        ll_alt: float,
    ) -> tuple[float, float]:
        cutoff = ll_alt - 0.5 * chi2.ppf(0.95, 1)
        f = lambda b: self.loglik(float(b), reps, tau) - cutoff
        try:
            lower = brentq(f, -10.0, beta_hat)
        except ValueError:
            lower = -10.0
        try:
            upper = brentq(f, beta_hat, 10.0)
        except ValueError:
            upper = 10.0
        return float(lower), float(upper)

    def likelihood_table(
        self, rep: Replicate, tau: float, beta_grid: np.ndarray
    ) -> np.ndarray:
        """Marginal log likelihood for all success counts and beta values."""
        success = np.arange(len(rep.y) + 1, dtype=float)[:, None]
        table = np.empty((len(success), len(beta_grid)), dtype=np.float32)
        u = np.sqrt(2.0) * tau * self.table_nodes
        for column, beta in enumerate(beta_grid):
            t = beta + u
            cumulant = np.logaddexp(
                0.0, rep.offsets[:, None] + t[None, :]
            ).sum(axis=0)
            table[:, column] = logsumexp(
                self.table_log_weights[None, :]
                + success * t[None, :]
                - cumulant[None, :],
                axis=1,
            )
        return table


def exact_null_counts(
    rep: Replicate,
    random_effect: np.ndarray,
    rng: np.random.Generator,
    cell_chunk: int = 64,
) -> np.ndarray:
    """Simulate every Bernoulli outcome without a grouped-binomial shortcut."""
    total = np.zeros(len(random_effect), dtype=int)
    for start in range(0, len(rep.offsets), cell_chunk):
        offsets = rep.offsets[start : start + cell_chunk]
        probability = expit(random_effect[:, None] + offsets[None, :])
        total += np.count_nonzero(
            rng.random(probability.shape) < probability,
            axis=1,
        )
    return total


def _null_statistics_batch(
    reps: list[Replicate],
    tau: float,
    beta_grid: np.ndarray,
    tables: list[np.ndarray],
    simulations: int,
    rng: np.random.Generator,
    empirical_residuals: np.ndarray | None,
) -> np.ndarray:
    zero = int(np.argmin(np.abs(beta_grid)))
    counts = []
    for rep in reps:
        random_effect = (
            rng.normal(0.0, tau, simulations)
            if empirical_residuals is None
            else rng.choice(empirical_residuals, simulations, replace=True)
        )
        counts.append(exact_null_counts(rep, random_effect, rng))
    ll_grid = np.zeros((simulations, len(beta_grid)), dtype=np.float32)
    for table, count in zip(tables, counts):
        ll_grid += table[count]
    return np.maximum(0.0, 2.0 * (ll_grid.max(axis=1) - ll_grid[:, zero]))


def _gpd_tail_estimate(
    statistics: np.ndarray,
    observed_stat: float,
) -> dict[str, float | str]:
    """Estimate an unresolved null tail without a finite-simulation floor.

    Multiple thresholds expose tail-fit instability. A fitted finite endpoint
    below the observed statistic falls back to an exponential tail rather than
    returning a false zero p-value.
    """
    estimates = []
    shapes = []
    scales = []
    thresholds = []
    for quantile in (0.85, 0.90, 0.95):
        threshold = float(np.quantile(statistics, quantile))
        excess = statistics[statistics > threshold] - threshold
        if len(excess) < 100 or observed_stat <= threshold:
            continue
        try:
            shape, _, scale = genpareto.fit(excess, floc=0.0)
            survival = float(
                genpareto.sf(observed_stat - threshold, shape, loc=0.0, scale=scale)
            )
            if not np.isfinite(survival) or survival <= 0.0:
                shape = 0.0
                scale = float(np.mean(excess))
                survival = float(
                    genpareto.sf(
                        observed_stat - threshold,
                        shape,
                        loc=0.0,
                        scale=scale,
                    )
                )
            estimate = float((len(excess) / len(statistics)) * survival)
            if np.isfinite(estimate) and estimate > 0.0:
                estimates.append(estimate)
                shapes.append(float(shape))
                scales.append(float(scale))
                thresholds.append(threshold)
        except (FloatingPointError, RuntimeError, ValueError):
            continue
    if not estimates:
        return {
            "pvalue": float("nan"),
            "tail_method": "failed",
            "tail_threshold": float("nan"),
            "tail_shape": float("nan"),
            "tail_scale": float("nan"),
            "tail_log10_spread": float("nan"),
        }
    log_estimates = np.log10(np.asarray(estimates))
    spread = float(log_estimates.max() - log_estimates.min())
    if spread <= 1.0:
        selected = int(np.argsort(log_estimates)[len(log_estimates) // 2])
        method = "generalized_pareto"
    else:
        # Threshold disagreement greater than one order of magnitude is not
        # precise enough to justify the median extrapolation. Keep the largest
        # (most conservative) fitted tail probability and flag the instability.
        selected = int(np.argmax(estimates))
        method = "generalized_pareto_conservative_unstable"
    return {
        "pvalue": float(estimates[selected]),
        "tail_method": method,
        "tail_threshold": float(thresholds[selected]),
        "tail_shape": float(shapes[selected]),
        "tail_scale": float(scales[selected]),
        "tail_log10_spread": spread,
    }


def bootstrap_pvalue(
    engine: LogisticNormal,
    reps: list[Replicate],
    tau: float,
    observed_stat: float,
    simulations: int,
    rng: np.random.Generator,
    empirical_residuals: np.ndarray | None = None,
    return_diagnostics: bool = False,
    minimum_simulations: int = 5_000,
    target_exceedances: int = 100,
    batch_size: int = 5_000,
) -> float | dict[str, float | int | str]:
    """Sequential parametric-null p-value with an uncapped tail estimate.

    Direct Monte Carlo sampling stops once the observed tail has adequate
    support. If fewer than 20 exceedances are obtained at the requested maximum,
    a generalized-Pareto tail is fitted at three thresholds. Both the empirical
    plus-one p-value and the extrapolation diagnostics are retained.
    """
    beta_grid = np.linspace(-8.0, 8.0, 321)
    tables = [engine.likelihood_table(rep, tau, beta_grid) for rep in reps]
    statistics = []
    exceedances = 0
    completed = 0
    maximum = max(int(simulations), int(minimum_simulations))
    while completed < maximum:
        current = min(batch_size, maximum - completed)
        batch = _null_statistics_batch(
            reps,
            tau,
            beta_grid,
            tables,
            current,
            rng,
            empirical_residuals,
        )
        statistics.append(batch)
        exceedances += int(np.count_nonzero(batch >= observed_stat - 1e-10))
        completed += current
        if completed >= minimum_simulations and exceedances >= target_exceedances:
            break
    statistics_array = np.concatenate(statistics)
    empirical_p = float((exceedances + 1) / (completed + 1))
    pvalue = empirical_p
    method = "empirical_plus_one"
    tail = {
        "tail_method": "not_needed",
        "tail_threshold": float("nan"),
        "tail_shape": float("nan"),
        "tail_scale": float("nan"),
        "tail_log10_spread": float("nan"),
    }
    if exceedances < 20:
        tail = _gpd_tail_estimate(statistics_array, observed_stat)
        if np.isfinite(float(tail["pvalue"])):
            pvalue = float(tail["pvalue"])
            method = str(tail["tail_method"])
        else:
            # Preserve a valid, explicitly resolution-limited result rather than
            # returning zero or silently substituting an asymptotic p-value.
            method = "empirical_plus_one_tail_fit_failed"
    diagnostics: dict[str, float | int | str] = {
        "pvalue": pvalue,
        "p_empirical_plus_one": empirical_p,
        "p_method": method,
        "simulations_used": completed,
        "null_exceedances": exceedances,
        "monte_carlo_se_empirical": float(
            math.sqrt(empirical_p * (1.0 - empirical_p) / (completed + 1))
        ),
        "tail_method": str(tail["tail_method"]),
        "tail_threshold": float(tail["tail_threshold"]),
        "tail_shape": float(tail["tail_shape"]),
        "tail_scale": float(tail["tail_scale"]),
        "tail_log10_spread": float(tail["tail_log10_spread"]),
    }
    return diagnostics if return_diagnostics else float(pvalue)


def make_replicates(
    cells: pd.DataFrame, prediction: np.ndarray, condition_key: str
) -> list[Replicate]:
    selected = cells.loc[cells.condition_key.eq(condition_key)]
    y = cells.infected.to_numpy(int)
    reps = []
    for (plate, well_id), block in selected.groupby(["plate", "well_id"]):
        index = block.index.to_numpy(int)
        reps.append(
            Replicate(
                int(well_id), int(plate), y[index], prediction[index]
            )
        )
    return sorted(reps, key=lambda rep: (rep.plate, rep.well_id))


def infer_plate_pairs(cells: pd.DataFrame) -> list[tuple[int, int]]:
    pairs = (
        cells.loc[
            ~cells.condition_key.isin(CONTROL_NAMES | EXCLUDED_DISPLAY)
        ]
        .groupby("condition_key")
        .plate.apply(lambda x: tuple(sorted(set(map(int, x)))))
    )
    counts = pairs.loc[pairs.map(len).eq(2)].value_counts()
    selected: list[tuple[int, int]] = []
    used: set[int] = set()
    for pair in counts.index:
        if not any(plate in used for plate in pair):
            selected.append(tuple(pair))
            used.update(pair)
    return sorted(selected)


def control_replicates(
    cells: pd.DataFrame, predictions: dict[str, np.ndarray]
) -> tuple[list[Replicate], pd.DataFrame]:
    reps = []
    rows = []
    y = cells.infected.to_numpy(int)
    # The frozen baseline manifest carries the prespecified plate-7 control
    # exclusion. It must not re-enter the variance or calibration reference.
    controls = cells.loc[
        cells.condition_key.isin(CONTROL_NAMES) & cells.baseline_allowed
    ]
    for (plate, well_id), block in controls.groupby(["plate", "well_id"]):
        index = block.index.to_numpy(int)
        key = f"control_well_{int(well_id)}"
        reps.append(
            Replicate(
                int(well_id), int(plate), y[index], predictions[key][index]
            )
        )
        rows.append(
            {
                "plate": int(plate),
                "well_id": int(well_id),
                "condition_key": str(block.condition_key.iloc[0]),
                "n_cells": len(index),
            }
        )
    return reps, pd.DataFrame(rows)


def pseudo_control_tests(
    cells: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    engine: LogisticNormal,
    tau: float,
    simulations: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    controls, meta = control_replicates(cells, predictions)
    by_plate: dict[int, list[Replicate]] = {}
    for rep in controls:
        by_plate.setdefault(rep.plate, []).append(rep)
    rows = []
    for plate_a, plate_b in infer_plate_pairs(cells):
        for rep_a in by_plate.get(plate_a, []):
            for rep_b in by_plate.get(plate_b, []):
                reps = [rep_a, rep_b]
                beta, statistic, _ = engine.fit_beta(reps, tau)
                rows.append(
                    {
                        "plate_pair": f"{plate_a}+{plate_b}",
                        "well_a": rep_a.well_id,
                        "well_b": rep_b.well_id,
                        "beta": beta,
                        "odds_ratio": math.exp(beta),
                        "lrt": statistic,
                        "p_asymptotic": float(chi2.sf(statistic, 1)),
                        "p_bootstrap": bootstrap_pvalue(
                            engine, reps, tau, statistic, simulations, rng
                        ),
                        "n_cells": len(rep_a.y) + len(rep_b.y),
                    }
                )
    left = meta.rename(
        columns={"well_id": "well_a", "condition_key": "type_a"}
    )[["well_a", "type_a"]]
    right = meta.rename(
        columns={"well_id": "well_b", "condition_key": "type_b"}
    )[["well_b", "type_b"]]
    return pd.DataFrame(rows).merge(left, on="well_a").merge(right, on="well_b")


def gene_tests(
    cells: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    engine: LogisticNormal,
    tau: float,
    control_residuals: np.ndarray,
    simulations: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows = []
    for condition_key, prediction in predictions.items():
        if condition_key.startswith("control_well_"):
            continue
        reps = [
            rep
            for rep in make_replicates(cells, prediction, condition_key)
            if len(rep.y) >= 10
        ]
        if len(reps) != 2 or sum(len(rep.y) for rep in reps) <= 30:
            continue
        beta, statistic, ll_alt = engine.fit_beta(reps, tau)
        lower, upper = engine.profile_interval(
            reps, tau, beta, ll_alt
        )
        p_boot = bootstrap_pvalue(
            engine,
            reps,
            tau,
            statistic,
            simulations,
            rng,
            return_diagnostics=True,
        )
        p_empirical = bootstrap_pvalue(
            engine,
            reps,
            tau,
            statistic,
            simulations,
            rng,
            control_residuals,
            return_diagnostics=True,
        )
        y = np.concatenate([rep.y for rep in reps])
        p0 = np.concatenate([rep.p0 for rep in reps])
        observed = (y.sum() + 0.5) / (len(y) + 1)
        expected = float(p0.mean())
        rows.append(
            {
                "condition_label": str(
                    cells.loc[
                        cells.condition_key.eq(condition_key), "condition_label"
                    ].iloc[0]
                ),
                "condition_key": condition_key,
                "n_replicates": 2,
                "n_cells": int(len(y)),
                "n_entry": int(y.sum()),
                "observed_fraction": float(observed),
                "expected_fraction": expected,
                "display_log2_observed_expected": float(
                    np.log2(observed / expected)
                ),
                "standardized_probability_difference": float(
                    np.mean(y - p0)
                ),
                "beta_log_odds": beta,
                "odds_ratio": math.exp(beta),
                "beta_ci95_lower": lower,
                "beta_ci95_upper": upper,
                "lrt": statistic,
                "p_asymptotic": float(chi2.sf(statistic, 1)),
                "p_parametric_bootstrap": float(p_boot["pvalue"]),
                "p_parametric_bootstrap_empirical": float(
                    p_boot["p_empirical_plus_one"]
                ),
                "p_parametric_bootstrap_method": str(p_boot["p_method"]),
                "p_parametric_bootstrap_simulations": int(
                    p_boot["simulations_used"]
                ),
                "p_parametric_bootstrap_exceedances": int(
                    p_boot["null_exceedances"]
                ),
                "p_parametric_bootstrap_tail_log10_spread": float(
                    p_boot["tail_log10_spread"]
                ),
                "p_empirical_control_residual_bootstrap": float(
                    p_empirical["pvalue"]
                ),
                "p_empirical_control_residual_bootstrap_method": str(
                    p_empirical["p_method"]
                ),
                "plate_pair": "+".join(
                    map(str, sorted(rep.plate for rep in reps))
                ),
                "well_ids": ";".join(
                    map(str, sorted(rep.well_id for rep in reps))
                ),
            }
        )
        print(
            f"Tested {condition_key}: beta={beta:.3f}, "
            f"p={float(p_boot['pvalue']):.4g} ({p_boot['p_method']})",
            flush=True,
        )
    return pd.DataFrame(rows)


def plot_diagnostics(
    genes: pd.DataFrame,
    pseudo: pd.DataFrame,
    residuals: pd.DataFrame,
    tau: float,
) -> pd.DataFrame:
    sns.set_theme(style="whitegrid", context="talk")
    current = pd.read_csv(CURRENT_RESULTS)
    merged = genes.merge(
        current[
            [
                "condition_label_lower",
                "moderated_p",
                "moderated_log2_effect",
                "ebayes_category",
            ]
        ],
        left_on="condition_key",
        right_on="condition_label_lower",
        how="left",
    )
    merged.to_csv(OUT / "cell_level_vs_current_entry_results.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    ax = axes[0, 0]
    ax.hist(
        pseudo.p_bootstrap,
        bins=np.linspace(0, 1, 11),
        color="#4C78A8",
        edgecolor="white",
    )
    ax.axhline(len(pseudo) / 10, color="black", ls="--", lw=1)
    ax.set(
        xlabel="Bootstrap p-value",
        ylabel="Control pseudo-tests",
        title="Held-out NT/NP calibration",
    )

    ax = axes[0, 1]
    sns.scatterplot(
        data=pseudo,
        x="n_cells",
        y="p_bootstrap",
        hue="plate_pair",
        ax=ax,
        s=55,
        legend=False,
    )
    ax.axhline(0.05, color="#C44E52", ls="--", lw=1)
    ax.set(
        title="Calibration versus support",
        xlabel="Cells in pseudo-gene",
        ylabel="Bootstrap p-value",
    )

    ax = axes[1, 0]
    sns.scatterplot(
        data=merged,
        x="moderated_log2_effect",
        y="display_log2_observed_expected",
        ax=ax,
        color="#4C78A8",
        s=55,
    )
    lo = np.nanmin(
        [
            merged.moderated_log2_effect.min(),
            merged.display_log2_observed_expected.min(),
        ]
    )
    hi = np.nanmax(
        [
            merged.moderated_log2_effect.max(),
            merged.display_log2_observed_expected.max(),
        ]
    )
    ax.plot([lo, hi], [lo, hi], color="black", lw=1)
    ax.set(
        title="Effect estimates",
        xlabel="Current well-level log2 effect",
        ylabel="Cell-level display log2 effect",
    )

    ax = axes[1, 1]
    x = -np.log10(np.clip(merged.moderated_p, 1e-12, 1))
    y = -np.log10(
        np.clip(merged.p_parametric_bootstrap, 1e-12, 1)
    )
    ax.scatter(x, y, color="#F58518", s=45, alpha=0.8)
    ax.set(
        title="Support comparison",
        xlabel="Current -log10(moderated p)",
        ylabel="Cell-level -log10(bootstrap p)",
    )
    fig.suptitle(
        f"Cell-level vRNP-entry analysis; replicate SD = {tau:.3f}",
        y=0.995,
    )
    fig.tight_layout()
    for suffix in ["png", "svg"]:
        fig.savefig(
            OUT / f"cell_level_entry_calibration_and_comparison.{suffix}",
            dpi=220 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=residuals,
        x="expected",
        y="observed",
        hue="condition_key",
        style="plate",
        s=80,
        ax=ax,
    )
    lo = min(residuals.expected.min(), residuals.observed.min())
    hi = max(residuals.expected.max(), residuals.observed.max())
    ax.plot([lo, hi], [lo, hi], color="black", lw=1)
    ax.set(
        title="Held-out control replicates",
        xlabel="Mean expected entry probability",
        ylabel="Observed entry fraction",
    )
    fig.tight_layout()
    for suffix in ["png", "svg"]:
        fig.savefig(
            OUT / f"held_out_control_replicates.{suffix}",
            dpi=220 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)
    return merged


def summarize_calibration(
    pseudo: pd.DataFrame,
    residuals: pd.DataFrame,
    tau: float,
    genes: pd.DataFrame,
) -> dict:
    nt = residuals.loc[
        residuals.condition_key.eq("nt"), "residual_logit_mode"
    ]
    np_values = residuals.loc[
        residuals.condition_key.eq("np"), "residual_logit_mode"
    ]
    ks = kstest(pseudo.p_bootstrap, "uniform")
    return {
        "tau_logit_sd_nt_np": tau,
        "control_residual_nt_mean": float(nt.mean()),
        "control_residual_np_mean": float(np_values.mean()),
        "control_residual_welch_p": float(
            ttest_ind(nt, np_values, equal_var=False).pvalue
        ),
        "control_residual_mannwhitney_p": float(
            mannwhitneyu(nt, np_values, alternative="two-sided").pvalue
        ),
        "n_control_wells": int(len(residuals)),
        "n_control_pseudotests": int(len(pseudo)),
        "pseudo_type1_at_0_05": float((pseudo.p_bootstrap < 0.05).mean()),
        "pseudo_type1_at_0_01": float((pseudo.p_bootstrap < 0.01).mean()),
        "pseudo_p_ks_uniform_statistic": float(ks.statistic),
        "pseudo_p_ks_uniform_p": float(ks.pvalue),
        "n_tested_perturbations": int(len(genes)),
        "spatial_block_sensitivity": (
            "unavailable: cell coordinates are not stored in the declared "
            "screen HDF5"
        ),
        "multiple_testing": "deliberately deferred",
        "classification": "deliberately deferred",
    }


def analyze(args: argparse.Namespace) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cells, bank, base, config = load_prepared()
    cells["condition_key"] = cells.condition_label.astype(str).str.lower()
    audit, predictions = build_crossfit_offsets(cells, bank, base, config)
    audit.to_csv(OUT / "leave_target_out_prediction_audit.csv", index=False)

    engine = LogisticNormal(args.quadrature)
    controls, control_meta = control_replicates(cells, predictions)
    tau, residuals = engine.fit_tau(controls)
    residuals = residuals.merge(
        control_meta[["well_id", "condition_key"]], on="well_id", how="left"
    )
    residuals.to_csv(OUT / "held_out_control_residuals.csv", index=False)

    tau_rows = [
        {"control_set": "NT+NP", "tau_logit_sd": tau, "n_wells": len(controls)}
    ]
    for name in ["nt", "np"]:
        ids = set(
            control_meta.loc[control_meta.condition_key.eq(name), "well_id"]
        )
        subset = [rep for rep in controls if rep.well_id in ids]
        subset_tau, _ = engine.fit_tau(subset)
        tau_rows.append(
            {
                "control_set": name.upper(),
                "tau_logit_sd": subset_tau,
                "n_wells": len(subset),
            }
        )
    pd.DataFrame(tau_rows).to_csv(
        OUT / "control_tau_sensitivity.csv", index=False
    )

    rng = np.random.default_rng(args.seed)
    pseudo_simulations = max(2_000, min(args.bootstrap, 5_000))
    pseudo = pseudo_control_tests(
        cells,
        predictions,
        engine,
        tau,
        pseudo_simulations,
        rng,
    )
    pseudo.to_csv(OUT / "held_out_control_pseudotests.csv", index=False)

    empirical = residuals.residual_logit_mode.to_numpy(float).copy()
    empirical -= empirical.mean()
    genes = gene_tests(
        cells,
        predictions,
        engine,
        tau,
        empirical,
        args.bootstrap,
        rng,
    )
    genes.to_csv(OUT / "cell_level_entry_gene_tests_unadjusted.csv", index=False)
    merged = plot_diagnostics(genes, pseudo, residuals, tau)

    summary = summarize_calibration(pseudo, residuals, tau, genes)
    summary.update(
        {
            "bootstrap_simulations_per_gene": int(args.bootstrap),
            "control_pseudotest_simulations": int(pseudo_simulations),
            "quadrature_nodes": int(args.quadrature),
            "plate_pairs": [
                "+".join(map(str, pair))
                for pair in infer_plate_pairs(cells)
            ],
            "effect_correlation_with_current": float(
                merged[
                    [
                        "moderated_log2_effect",
                        "display_log2_observed_expected",
                    ]
                ]
                .corr()
                .iloc[0, 1]
            ),
        }
    )
    (OUT / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {
            "dependency": [
                "screen HDF5",
                "locked membership manifest",
                "locked model manifest",
                "current comparison table",
            ],
            "path": [
                str(SCREEN_H5),
                str(MEMBERSHIP),
                str(MODEL_CONFIG),
                str(CURRENT_RESULTS),
            ],
        }
    ).to_csv(OUT / "input_manifest.csv", index=False)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    if not args.analysis_only:
        prepare()
    if not args.prepare_only:
        analyze(args)


if __name__ == "__main__":
    main()
