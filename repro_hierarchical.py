"""Final hierarchical inference and manuscript probability panels.

This module deliberately rebuilds its inputs from the declared screen HDF5.
Cached analysis ledgers are validation references only; they never supply a
plotted effect, p-value, or hit call.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EFFECT_CUTOFF = 0.5
Q_CUTOFF = 0.05
TAU_BOOTSTRAPS = 500
TAU_QUANTILE = 0.80
NULL_MIN_SIMULATIONS = 5_000
NULL_MAX_SIMULATIONS = 50_000
NULL_TARGET_EXCEEDANCES = 100
NULL_BATCH_SIZE = 5_000
SEED = 20261114
PLATE_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8))
CONTROL_KEYS = {"nt", "np", "wt", "3xwt"}


def bh_adjust(values: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=values.index, dtype=float)
    valid = values.notna()
    p = values.loc[valid].to_numpy(float)
    if not len(p):
        return result
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    result.loc[valid] = restored
    return result


def _normalize_phenotypes(phenotypes) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(phenotypes))
    allowed = {"entry", "replication", "export"}
    unknown = set(requested) - allowed
    if unknown:
        raise ValueError(f"Unknown phenotype(s): {sorted(unknown)}")
    if not requested:
        raise ValueError("At least one phenotype is required")
    return requested


def _modules(run, phenotypes=("entry", "replication", "export")):
    requested = set(_normalize_phenotypes(phenotypes))
    code = run.work / "pipeline"
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    entry = run.load("pipeline/hierarchical_entry_model.py", "final_hier_entry")
    replication = (
        run.load("pipeline/hierarchical_replication_model.py", "final_hier_replication")
        if "replication" in requested else None
    )
    export = (
        run.load("pipeline/hierarchical_export_model.py", "final_hier_export")
        if "export" in requested else None
    )
    raw = run.load("pipeline/hierarchical_raw_model.py", "final_hier_raw")
    return entry, replication, export, raw


def _effect(replicates) -> tuple[float, float, float, int, int]:
    successes = sum(rep.successes for rep in replicates)
    total = sum(len(rep.y) for rep in replicates)
    expected_count = sum(float(rep.p0.sum()) for rep in replicates)
    observed = (successes + 0.5) / (total + 1.0)
    expected = (expected_count + 0.5) / (total + 1.0)
    return float(np.log2(observed / expected)), observed, expected, successes, total


def _well_effect(rep) -> float:
    observed = (rep.successes + 0.5) / (len(rep.y) + 1.0)
    expected = (float(rep.p0.sum()) + 0.5) / (len(rep.y) + 1.0)
    return float(np.log2(observed / expected))


def _bootstrap_tau(engine, controls, rng) -> tuple[float, pd.DataFrame]:
    rows = []
    for iteration in range(TAU_BOOTSTRAPS):
        selected = [controls[i] for i in rng.integers(0, len(controls), len(controls))]
        tau, _ = engine.fit_tau(selected)
        rows.append({"iteration": iteration, "tau_logit_sd": tau})
    frame = pd.DataFrame(rows)
    return float(frame.tau_logit_sd.quantile(TAU_QUANTILE)), frame


def _matched_control_pairs(replicates):
    """Return every two-well comparison in the predeclared plate matches."""
    by_plate = {}
    for rep in replicates:
        by_plate.setdefault(rep.plate, []).append(rep)
    return [
        (rep_a, rep_b)
        for plate_a, plate_b in PLATE_PAIRS
        for rep_a in by_plate.get(plate_a, [])
        for rep_b in by_plate.get(plate_b, [])
    ]


def _stable_control_seed(phenotype: str, control_key: str) -> int:
    text = f"{phenotype}:{control_key}"
    return SEED + 100_000 + sum(
        (index + 1) * ord(value) for index, value in enumerate(text)
    )


def _stable_exception_seed(condition_key: str) -> int:
    """Return a scope-independent seed for an entry technical exception."""
    payload = f"{SEED}:corrected:entry:technical_exception:{condition_key}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _calibrate_control_aggregate(null_module, engine, replicates, tau, rng):
    """Calibrate the mean matched-pair LRT while preserving shared wells.

    A well is simulated once in each null dataset and then reused in every
    matched pair in which it occurs. The resulting aggregate therefore retains
    the dependence that made an arithmetic mean of pairwise p-values invalid.
    """
    pairs = _matched_control_pairs(replicates)
    if not pairs:
        return {
            "p_empirical_plus_one": 1.0,
            "aggregate_lrt": 0.0,
            "n_pairs": 0,
            "simulations_used": 0,
            "null_exceedances": 0,
            "monte_carlo_se": 0.0,
        }

    observed_statistics = [engine.fit_beta([rep_a, rep_b], tau)[1] for rep_a, rep_b in pairs]
    observed = float(np.mean(observed_statistics))
    beta_grid = np.linspace(-8.0, 8.0, 321)
    zero = int(np.argmin(np.abs(beta_grid)))
    tables = {id(rep): engine.likelihood_table(rep, tau, beta_grid) for rep in replicates}

    completed = 0
    exceedances = 0
    maximum = max(NULL_MAX_SIMULATIONS, NULL_MIN_SIMULATIONS)
    while completed < maximum:
        current = min(NULL_BATCH_SIZE, maximum - completed)
        counts = {}
        for rep in replicates:
            random_effect = rng.normal(0.0, tau, current)
            counts[id(rep)] = null_module.exact_null_counts(rep, random_effect, rng)

        aggregate = np.zeros(current, dtype=float)
        for rep_a, rep_b in pairs:
            likelihood = (
                tables[id(rep_a)][counts[id(rep_a)]]
                + tables[id(rep_b)][counts[id(rep_b)]]
            )
            aggregate += np.maximum(
                0.0,
                2.0 * (likelihood.max(axis=1) - likelihood[:, zero]),
            )
        aggregate /= len(pairs)
        exceedances += int(np.count_nonzero(aggregate >= observed - 1e-10))
        completed += current
        if completed >= NULL_MIN_SIMULATIONS and exceedances >= NULL_TARGET_EXCEEDANCES:
            break

    probability = float((exceedances + 1) / (completed + 1))
    return {
        "p_empirical_plus_one": probability,
        "aggregate_lrt": observed,
        "n_pairs": len(pairs),
        "simulations_used": completed,
        "null_exceedances": exceedances,
        "monte_carlo_se": float(
            math.sqrt(probability * (1.0 - probability) / (completed + 1))
        ),
    }


def _summarize(
    condition_key, label, replicates, engine, tau, phenotype,
    bootstrap_pvalue, rng,
):
    from scipy.stats import chi2
    beta, statistic, _ = engine.fit_beta(replicates, tau)
    calibration = bootstrap_pvalue(
        engine,
        replicates,
        tau,
        statistic,
        simulations=NULL_MAX_SIMULATIONS,
        rng=rng,
        return_diagnostics=True,
        minimum_simulations=NULL_MIN_SIMULATIONS,
        target_exceedances=NULL_TARGET_EXCEEDANCES,
        batch_size=NULL_BATCH_SIZE,
    )
    effect, observed, expected, successes, total = _effect(replicates)
    effects = [_well_effect(rep) for rep in replicates]
    p_analytical = float(chi2.sf(statistic, 1))
    p_empirical = float(calibration["p_empirical_plus_one"])
    return {
        "phenotype": phenotype,
        "condition_key": str(condition_key).lower(),
        "condition_label": str(label),
        "n_replicates": len(replicates),
        "n_cells": total,
        "n_success": successes,
        "observed_fraction": observed,
        "expected_fraction": expected,
        "effect": effect,
        "beta_log_odds": beta,
        "lrt": statistic,
        # The empirical plus-one value is the formal p-value used for BH and
        # hit calling. The analytical value is retained separately to provide
        # uncapped vertical resolution in volcano plots.
        "p": p_empirical,
        "p_empirical": p_empirical,
        "p_analytical": p_analytical,
        "p_tail_diagnostic": float(calibration["pvalue"]),
        "p_tail_method": str(calibration["p_method"]),
        "null_simulations": int(calibration["simulations_used"]),
        "null_exceedances": int(calibration["null_exceedances"]),
        "p_empirical_mc_se": float(calibration["monte_carlo_se_empirical"]),
        "tail_threshold": float(calibration["tail_threshold"]),
        "tail_shape": float(calibration["tail_shape"]),
        "tail_scale": float(calibration["tail_scale"]),
        "tail_log10_spread": float(calibration["tail_log10_spread"]),
        "well_effect_1": effects[0] if effects else np.nan,
        "well_effect_2": effects[1] if len(effects) > 1 else np.nan,
        "plate_pair": "+".join(str(rep.plate) for rep in replicates),
        "well_ids": ";".join(str(rep.well_id) for rep in replicates),
        "single_well_technical_exception": len(replicates) == 1,
    }


def _prepare_corrected(run, phenotypes):
    requested = _normalize_phenotypes(phenotypes)
    entry, replication, export, raw = _modules(run, requested)
    if "entry" in requested:
        cache = entry.CACHE / "locked_cells.csv.gz"
        if not cache.exists():
            entry.prepare()

    def entry_loader():
        cells, bank, base, config = entry.load_prepared()
        cells["condition_key"] = cells.condition_label.astype(str).str.lower()
        _, predictions = entry.build_crossfit_offsets(cells, bank, base, config)
        engine = entry.LogisticNormal(11)
        controls, _ = entry.control_replicates(cells, predictions)
        keys = [key for key in predictions if not key.startswith("control_well_") and key not in entry.CONTROL_NAMES and key not in entry.EXCLUDED_DISPLAY]
        make = lambda key: [rep for rep in entry.make_replicates(cells, predictions[key], key) if len(rep.y) >= 10]
        def control_reps(key):
            wells = sorted(cells.loc[cells.condition_key.eq(key), "well_id"].astype(int).unique())
            if key in entry.CONTROL_NAMES:
                reps = []
                for well in wells:
                    local = entry.make_replicates(cells, predictions[f"control_well_{well}"], key)
                    reps.extend(rep for rep in local if rep.well_id == well and len(rep.y) >= 10)
                return reps
            return [rep for rep in entry.make_replicates(cells, base, key) if len(rep.y) >= 10]
        return cells, engine, controls, keys, make, control_reps, (bank, base, config, predictions)

    def rep_loader():
        cells = replication.load_cells()
        engine = entry.LogisticNormal(11)
        controls, _ = replication.crossfit_control_replicates(cells)
        make = lambda key: replication.make_gene_replicates(cells, key)
        return cells, engine, controls, replication.eligible_conditions(cells), make, make, None

    def export_loader():
        export.OUT.mkdir(parents=True, exist_ok=True)
        cells = export.load_cells()
        cells, _ = export.final_predictions(cells)
        engine = entry.LogisticNormal(11)
        controls, _ = export.crossfit_control_replicates(cells)
        make = lambda key: export.make_gene_replicates(cells, key)
        return cells, engine, controls, export.eligible_conditions(cells), make, make, None

    available = {"entry": entry_loader, "replication": rep_loader, "export": export_loader}
    return entry, raw, {phenotype: available[phenotype] for phenotype in requested}


def prepare_corrected_cell_inputs(run, phenotypes=("entry", "replication", "export")):
    """Materialize the HDF5-derived cell inputs used by downstream analyses.

    This public wrapper exposes preparation without running a probability test.
    Figure 5 uses it to rebuild the pre-phenotype entry measurement bank before
    fitting its separate continuous timing models.
    """
    return _prepare_corrected(run, phenotypes)


def corrected_ledger(
    run, phenotypes=("entry", "replication", "export")
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from scipy.stats import chi2

    requested = _normalize_phenotypes(phenotypes)
    entry, _, loaders = _prepare_corrected(run, requested)
    # The accepted manuscript analysis used one seeded stream in fixed
    # entry-replication-export order. ``combined_ledger`` requests the prefix
    # ending at the latest displayed phenotype, so a subset receives exactly
    # the same stream state as the corresponding combined analysis.
    rng = np.random.default_rng(SEED)
    frames, tau_frames, control_pair_frames = [], [], []
    entry_context = None
    entry_tau = None
    for phenotype, loader in loaders.items():
        cells, engine, controls, keys, make_reps, make_control_reps, context = loader()
        tau, draws = _bootstrap_tau(engine, controls, rng)
        draws.insert(0, "phenotype", phenotype)
        tau_frames.append(draws)
        rows = []
        for key in keys:
            reps = make_reps(key)
            if not reps:
                continue
            label = str(cells.loc[cells.condition_key.eq(str(key).lower()), "condition_label"].iloc[0])
            rows.append(_summarize(
                key, label, reps, engine, tau, phenotype,
                entry.bootstrap_pvalue, rng,
            ))
        frame = pd.DataFrame(rows)
        frame["tau_q80"] = tau
        frame["display_control"] = False
        pair_rows = []
        available_keys = set(cells.condition_key)
        for control_key in sorted(CONTROL_KEYS & available_keys):
            control_reps = make_control_reps(control_key)
            if not control_reps:
                continue
            control_label = str(
                cells.loc[cells.condition_key.eq(control_key), "condition_label"].iloc[0]
            )
            for rep_a, rep_b in _matched_control_pairs(control_reps):
                beta, statistic, _ = engine.fit_beta([rep_a, rep_b], tau)
                pair_rows.append({
                    "phenotype": phenotype,
                    "control_key": control_key,
                    "control_label": control_label,
                    "plate_pair": f"{rep_a.plate}+{rep_b.plate}",
                    "well_a": rep_a.well_id,
                    "well_b": rep_b.well_id,
                    "n_cells": len(rep_a.y) + len(rep_b.y),
                    "effect_a": _well_effect(rep_a),
                    "effect_b": _well_effect(rep_b),
                    "beta_log_odds": beta,
                    "lrt": statistic,
                    "p": float(chi2.sf(statistic, 1)),
                })
        control_pair_frames.append(pd.DataFrame(pair_rows))
        tested_keys = set(frame.condition_key)
        control_rows = []
        for key in sorted(CONTROL_KEYS - tested_keys):
            if key not in set(cells.condition_key):
                continue
            reps = make_control_reps(key)
            if not reps:
                continue
            effect, observed, expected, successes, total = _effect(reps)
            calibration = _calibrate_control_aggregate(
                entry,
                engine,
                reps,
                tau,
                np.random.default_rng(_stable_control_seed(phenotype, key)),
            )
            # The displayed control support is a calibrated joint-null
            # probability for the mean matched-pair LRT. Controls remain outside
            # the perturbation family and cannot alter perturbation hit calls.
            support = float(calibration["p_empirical_plus_one"])
            label = str(cells.loc[cells.condition_key.eq(key), "condition_label"].iloc[0])
            control_rows.append({
                "phenotype": phenotype, "condition_key": key, "condition_label": label,
                "n_replicates": len(reps), "n_cells": total, "n_success": successes,
                "observed_fraction": observed, "expected_fraction": expected,
                "effect": effect, "beta_log_odds": np.nan, "lrt": np.nan,
                "p": np.nan, "control_support_p": support,
                "control_support_method": "joint_null_mean_pair_lrt_empirical_plus_one",
                "control_aggregate_lrt": calibration["aggregate_lrt"],
                "control_aggregate_n_pairs": calibration["n_pairs"],
                "control_null_simulations": calibration["simulations_used"],
                "control_null_exceedances": calibration["null_exceedances"],
                "control_p_mc_se": calibration["monte_carlo_se"],
                "control_p_resolution_limited": calibration["null_exceedances"] < 20,
                "control_p_minimum_resolvable": (
                    1.0 / (calibration["simulations_used"] + 1)
                    if calibration["simulations_used"] else 1.0
                ),
                "well_effect_1": np.nan, "well_effect_2": np.nan,
                "plate_pair": "display fair pairs", "well_ids": ";".join(str(rep.well_id) for rep in reps),
                "single_well_technical_exception": False, "tau_q80": tau,
                "display_control": True,
            })
        frame = pd.concat([frame, pd.DataFrame(control_rows)], ignore_index=True, sort=False)
        frames.append(frame)
        if phenotype == "entry":
            entry_context = (cells, engine, context)
            entry_tau = tau

    if "entry" in requested:
        # Add the documented entry-only technical exceptions with the same locked
        # model and control-derived heterogeneity as the standard two-well family.
        # Each exception has its own deterministic stream because this block runs
        # after the requested phenotype prefix. Its empirical p-value must not
        # depend on whether replication or export was requested in the same run.
        cells, engine, context = entry_context
        bank, base, config, _ = context
        candidates = pd.read_csv(run.work / "design/entry_single_well_technical_exception_candidates.csv")
        extra = []
        for item in candidates.itertuples(index=False):
            key = str(item.condition_key).lower()
            target = cells.condition_key.eq(key)
            target_wells = set(cells.loc[target, "well_id"].astype(int))
            if len(target_wells) != 1:
                raise RuntimeError(f"{key}: technical exception no longer resolves to one retained replicate")
            participates = bool(cells.loc[target, ["baseline_allowed", "relationship_allowed"]].to_numpy(bool).any())
            prediction = entry.prediction_excluding(cells, bank, config, target_wells) if participates else base
            reps = [rep for rep in entry.make_replicates(cells, prediction, key) if len(rep.y) >= 10]
            if len(reps) != 1:
                raise RuntimeError(f"{key}: expected one eligible replicate, found {len(reps)}")
            row = _summarize(
                key, item.condition_label, reps, engine, entry_tau, "entry",
                entry.bootstrap_pvalue,
                np.random.default_rng(_stable_exception_seed(key)),
            )
            row.update(
                missing_partner_plate=int(item.partner_plate),
                missing_partner_well=int(item.partner_well),
                technical_failure_reason=str(item.partner_failure_reason),
                tau_q80=entry_tau,
            )
            extra.append(row)
        entry_index = next(
            index for index, frame in enumerate(frames)
            if frame.phenotype.eq("entry").any()
        )
        frames[entry_index] = pd.concat(
            [frames[entry_index], pd.DataFrame(extra)], ignore_index=True, sort=False
        )

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["q"] = np.nan
    combined["q_empirical"] = np.nan
    combined["q_analytical"] = np.nan
    # Concatenating control and perturbation rows can leave this column as
    # object dtype. Cast explicitly so inversion remains a Boolean mask under
    # pandas 3 rather than producing integer values such as -1 and -2.
    display_control = combined.display_control.fillna(False).astype(bool)
    tested = ~display_control
    for _, indices in combined.loc[tested].groupby("phenotype").groups.items():
        combined.loc[indices, "q"] = bh_adjust(combined.loc[indices, "p"])
        combined.loc[indices, "q_empirical"] = combined.loc[indices, "q"]
        combined.loc[indices, "q_analytical"] = bh_adjust(
            combined.loc[indices, "p_analytical"]
        )
    combined["control_display_q_if_added"] = np.nan
    for phenotype, indices in combined.loc[display_control].groupby("phenotype").groups.items():
        family = combined.loc[
            combined.phenotype.eq(phenotype) & ~display_control,
            "p_analytical",
        ].dropna().reset_index(drop=True)
        for index in indices:
            augmented = pd.concat(
                [family, pd.Series([combined.at[index, "control_support_p"]])],
                ignore_index=True,
            )
            combined.at[index, "control_display_q_if_added"] = bh_adjust(augmented).iloc[-1]
    combined["hit"] = combined.effect.abs().ge(EFFECT_CUTOFF) & combined.q.lt(Q_CUTOFF)
    combined = combined.sort_values(["phenotype", "condition_label"]).reset_index(drop=True)
    tau_table = pd.concat(tau_frames, ignore_index=True)
    control_pairs = pd.concat(control_pair_frames, ignore_index=True)
    control_pairs["q_if_added_to_family"] = np.nan
    control_pairs["bh_family_size"] = np.nan
    for phenotype, indices in control_pairs.groupby("phenotype").groups.items():
        family = combined.loc[
            combined.phenotype.eq(phenotype) & ~combined.display_control.fillna(False),
            "p_analytical",
        ].dropna()
        for index in indices:
            augmented = pd.concat([family.reset_index(drop=True), pd.Series([control_pairs.at[index, "p"]])], ignore_index=True)
            control_pairs.at[index, "q_if_added_to_family"] = bh_adjust(augmented).iloc[-1]
            control_pairs.at[index, "bh_family_size"] = len(augmented)
    run.save_table(combined, "analysis/hierarchical_corrected_ledger.csv")
    run.save_table(tau_table, "analysis/hierarchical_tau_bootstrap.csv")
    run.save_table(control_pairs, "analysis/hierarchical_control_pair_tests.csv")
    if "entry" in requested:
        _plot_control_calibration(run, control_pairs)
    return combined, tau_table


def _raw_inputs(phenotype, corrected, entry, replication, export, raw):
    if phenotype == "entry":
        cells, _, _, _ = entry.load_prepared()
        cells["condition_key"] = cells.condition_label.astype(str).str.lower()
        reference = raw.boolean_series(cells.baseline_allowed)
        controls = cells.condition_key.isin(entry.CONTROL_NAMES) & reference
        outcome = "infected"
    elif phenotype == "replication":
        cells = replication.load_cells()
        reference = cells.condition_key.isin(replication.CONTROL_NAMES)
        controls, outcome = reference, "replicating_ever"
    else:
        cells = export.load_cells()
        cells = cells.loc[~export.summary_excluded(cells)].reset_index(drop=True)
        reference = cells.condition_key.isin(export.CONTROL_NAMES)
        controls, outcome = reference, "exporting_ever"
    return cells, outcome, controls, reference


def raw_ledger(
    run, corrected: pd.DataFrame, phenotypes=("entry", "replication", "export")
) -> tuple[pd.DataFrame, pd.DataFrame]:
    requested = _normalize_phenotypes(phenotypes)
    entry, replication, export, raw = _modules(run, requested)
    # Raw and corrected analyses each had their own seeded stream in the
    # accepted calculation. They therefore start from the same declared seed
    # but advance independently through the same fixed phenotype order.
    rng = np.random.default_rng(SEED)
    rows, tau_frames = [], []
    for phenotype in requested:
        # Controls belong to the same phenotype-wide BH family and therefore
        # advance the accepted sequential null stream before perturbations.
        # They are styled separately in the figures and excluded from the
        # perturbation hit matrix, but they must remain in this ledger.
        target = corrected.loc[corrected.phenotype.eq(phenotype)].copy()
        cells, outcome, control_mask, reference_mask = _raw_inputs(phenotype, target, entry, replication, export, raw)
        controls, _ = raw.crossfit_controls(cells, outcome, control_mask, reference_mask)
        engine = entry.LogisticNormal(11)
        tau, draws = _bootstrap_tau(engine, controls, rng)
        draws.insert(0, "phenotype", phenotype)
        tau_frames.append(draws)
        for item in target.itertuples(index=False):
            wells = {int(value) for value in str(item.well_ids).split(";") if value}
            selected = cells.loc[cells.condition_key.eq(item.condition_key) & cells.well_id.isin(wells)]
            reps = []
            for (plate, well_id), block in selected.groupby(["plate", "well_id"], sort=True):
                baseline = raw.plate_probability(cells, outcome, reference_mask, int(plate), wells)
                reps.append(entry.Replicate(int(well_id), int(plate), block[outcome].to_numpy(int), np.full(len(block), baseline)))
            if not reps:
                continue
            row = _summarize(
                item.condition_key, item.condition_label, reps, engine, tau,
                phenotype, entry.bootstrap_pvalue, rng,
            )
            row["tau_q80"] = tau
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["q"] = np.nan
    frame["q_empirical"] = np.nan
    frame["q_analytical"] = np.nan
    for _, indices in frame.groupby("phenotype").groups.items():
        frame.loc[indices, "q"] = bh_adjust(frame.loc[indices, "p"])
        frame.loc[indices, "q_empirical"] = frame.loc[indices, "q"]
        frame.loc[indices, "q_analytical"] = bh_adjust(
            frame.loc[indices, "p_analytical"]
        )
    frame["hit"] = frame.effect.abs().ge(EFFECT_CUTOFF) & frame.q.lt(Q_CUTOFF)
    run.save_table(frame, "analysis/hierarchical_raw_ledger.csv")
    raw_tau = pd.concat(tau_frames, ignore_index=True)
    run.save_table(raw_tau, "analysis/hierarchical_raw_tau_bootstrap.csv")
    return frame, raw_tau


def combined_ledger(run, phenotypes=("entry", "replication", "export")):
    requested = _normalize_phenotypes(phenotypes)
    # Evaluate the fixed-order prefix ending at the latest requested phenotype.
    # Earlier phenotypes advance the accepted sequential Monte Carlo stream;
    # later phenotypes cannot affect the requested result and need not be run.
    fixed_order = ("entry", "replication", "export")
    stop = max(fixed_order.index(phenotype) for phenotype in requested) + 1
    inferential_prefix = fixed_order[:stop]
    corrected, corrected_tau = corrected_ledger(run, inferential_prefix)
    raw, raw_tau = raw_ledger(run, corrected, inferential_prefix)
    merged = raw.merge(
        corrected,
        on=["phenotype", "condition_key"],
        suffixes=("_raw", "_corrected"),
        validate="one_to_one",
    )
    merged["transition"] = np.select(
        [
            merged.hit_raw & merged.hit_corrected,
            merged.hit_raw & ~merged.hit_corrected,
            ~merged.hit_raw & merged.hit_corrected,
        ],
        ["hit to hit", "hit to no hit", "no hit to hit"],
        default="no hit to no hit",
    )
    run.save_table(merged, "analysis/hierarchical_raw_corrected_ledger.csv")
    selected = lambda frame: frame.loc[frame.phenotype.isin(requested)].copy()
    return {"corrected": selected(corrected), "raw": selected(raw),
            "combined": selected(merged),
            "corrected_tau": selected(corrected_tau),
            "raw_tau": selected(raw_tau)}


def _save_figure(fig, directory: Path, stem: str):
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=400, bbox_inches="tight", facecolor="white")


def _plot_control_calibration(run, pairs: pd.DataFrame):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    frame = pairs.loc[pairs.phenotype.eq("entry")].copy()
    frame["minus_log10_q"] = -np.log10(frame.q_if_added_to_family.clip(lower=1e-300))
    order = ["nt", "np", "wt", "3xwt"]
    labels = {
        "nt": "siControl",
        "np": "siNP",
        "wt": "untreated",
        "3xwt": "untreated, high MOI",
    }
    colors = {
        "nt": "#2aa198",
        "np": "#7b61a8",
        "wt": "#89aac2",
        "3xwt": "#355878",
    }
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=220)
    rng = np.random.default_rng(SEED)
    summary_rows = []
    for position, key in zip(range(len(order) - 1, -1, -1), order):
        values = frame.loc[frame.control_key.eq(key), "minus_log10_q"].to_numpy(float)
        if not len(values):
            continue
        jitter = rng.uniform(-.08, .08, len(values))
        ax.scatter(
            values, position + jitter, s=38, facecolor=colors[key], edgecolor="white",
            lw=.45, alpha=.75, zorder=2,
        )
        q25, median, q75 = np.quantile(values, [.25, .50, .75])
        mean = float(np.mean(values))
        ax.hlines(position, q25, q75, color="#172033", lw=4.0, zorder=3)
        ax.vlines(median, position - .13, position + .13, color="#172033", lw=2.0, zorder=4)
        ax.scatter(
            mean, position, marker="D", s=115, facecolor=colors[key],
            edgecolor="#172033", lw=1.2, zorder=5,
        )
        summary_rows.append({
            "control_key": key,
            "display_label": labels[key],
            "n_fair_comparisons": len(values),
            "q25_minus_log10_q": q25,
            "median_minus_log10_q": median,
            "q75_minus_log10_q": q75,
            "mean_minus_log10_q": mean,
            "bh_family_size": int(frame.loc[frame.control_key.eq(key), "bh_family_size"].iloc[0]),
        })
    threshold = -math.log10(Q_CUTOFF)
    ax.axvline(threshold, color="#6d7785", ls=(0, (4, 3)), lw=1.3)
    ax.text(threshold + .04, -.34, "q = 0.05", color="#5b6574", fontsize=9)
    ax.set_yticks(range(len(order) - 1, -1, -1), [labels[key] for key in order])
    ax.set(
        xlabel=r"$-\log_{10}$(BH-adjusted hierarchical p value)",
        title="Fair control comparisons under the hierarchical entry model",
    )
    ax.grid(axis="x", color="#e5e8ec", lw=.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=7, markerfacecolor="#9aafc2",
               markeredgecolor="white", label="fair two-replicate comparison"),
        Line2D([], [], color="#172033", lw=4, label="interquartile range"),
        Line2D([], [], marker="D", linestyle="none", markersize=8, markerfacecolor="#9aafc2",
               markeredgecolor="#172033", label="mean across fair comparisons"),
    ]
    ax.legend(handles=handles, frameon=False, loc="center left", bbox_to_anchor=(1.01, .5))
    xmax = max(2.1, float(frame.minus_log10_q.max()) * 1.06)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-.5, 3.5)
    fig.tight_layout()
    out = run.work / "artifacts/figure_2/figures/supplementary"
    stem = "FigureS3J_control_hierarchical_BH_fair_comparisons"
    _save_figure(fig, out, stem)
    plt.close(fig)
    method = "artifacts/figure_2/tables/supplementary"
    run.save_table(
        frame.rename(columns={
            "p": "hierarchical_p_analytical",
            "q_if_added_to_family": "hierarchical_q_bh_full_family",
        }),
        method + f"/{stem}_pairwise_values.csv",
    )
    run.save_table(pd.DataFrame(summary_rows), method + f"/{stem}_summary.csv")


def plot_volcano(run, ledger: pd.DataFrame, phenotype: str):
    import matplotlib.pyplot as plt

    config = {
        "entry": ("vRNP entry probability", "artifacts/figure_2/figures", "artifacts/figure_2/tables", "Figure2F_vRNP_entry_hierarchical_BH_volcano"),
        "replication": ("vRNP replication probability", "artifacts/figure_4/figures", "artifacts/figure_4/tables", "Figure4A_vRNP_replication_hierarchical_BH_volcano"),
        "export": ("vRNP export probability", "artifacts/figure_4/figures", "artifacts/figure_4/tables", "Figure4B_vRNP_export_hierarchical_BH_volcano"),
    }
    title, figure_relative, method_relative, stem = config[phenotype]
    frame = ledger.loc[ledger.phenotype.eq(phenotype)].copy()
    # Formal hit calls use empirical plus-one bootstrap p-values after
    # Benjamini-Hochberg correction. Finite simulation imposes a minimum
    # empirical p-value of 1 / (B + 1), which creates an artificial ceiling
    # and ties on a -log10 scale. Analytical values are therefore used only to
    # position points on the volcano y-axis and improve visual separation.
    # They do not affect classification: colors and labels come exclusively
    # from the empirical BH decision stored in ``hit``. Analytical and
    # empirical classifications are identical in the current dataset.
    frame["y"] = -np.log10(frame.q_analytical.clip(lower=1e-300))
    controls = frame.display_control.fillna(False)
    frame.loc[controls, "y"] = -np.log10(frame.loc[controls, "control_display_q_if_added"].clip(lower=1e-300))
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=220)
    for hit, color, size in ((False, "#cbd0d6", 28), (True, "#d7191c", 48)):
        block = frame.loc[frame.hit.eq(hit) & ~controls]
        ax.scatter(block.effect, block.y, s=size, c=color, edgecolor="#172033" if hit else "none", lw=.65, alpha=.9, zorder=3 if hit else 2)
    control_colors = {"nt": "#2aa198", "np": "#7b61a8", "wt": "#89aac2", "3xwt": "#355878"}
    for row in frame.loc[controls].itertuples(index=False):
        ax.scatter(row.effect, row.y, s=48, c=control_colors.get(row.condition_key, "#6d7785"), edgecolor="#172033", lw=.7, zorder=4)
        ax.annotate(row.condition_label, (row.effect, row.y), xytext=(4, 3), textcoords="offset points", fontsize=8, color="#303740")
    ax.axhline(-math.log10(Q_CUTOFF), color="#5b6574", ls=(0, (4, 3)), lw=1)
    ax.axvline(-EFFECT_CUTOFF, color="#5b6574", ls=(0, (4, 3)), lw=1)
    ax.axvline(EFFECT_CUTOFF, color="#5b6574", ls=(0, (4, 3)), lw=1)
    ax.axvline(0, color="#aeb5bf", lw=.8)
    for row in frame.loc[frame.hit].itertuples(index=False):
        ax.annotate(row.condition_label, (row.effect, row.y), xytext=(4, 3), textcoords="offset points", fontsize=8, color="#a50f1d")
    ax.set(title=title, xlabel="Effect, log2(observed / expected)", ylabel="-log10(analytical BH-adjusted p-value)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e9ed", lw=.55, zorder=0)
    _save_figure(fig, run.work / figure_relative, stem)
    plt.close(fig)
    run.save_table(frame, method_relative + f"/{stem}_coordinates.csv")


def plot_hit_matrix(run, ledger: pd.DataFrame):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ledger = ledger.loc[~ledger.condition_key.isin(CONTROL_KEYS)].copy()
    # The matrix displays the same formal hit decision used by the phenotype
    # volcanoes. Replicate count remains available in the exported ledger, but
    # it does not impose a second, figure-specific decision rule.
    ledger["matrix_hit"] = ledger.hit
    calls = ledger.pivot(index="condition_label", columns="phenotype", values="matrix_hit").fillna(False)
    effects = ledger.pivot(index="condition_label", columns="phenotype", values="effect")
    selected = calls.any(axis=1)
    calls, effects = calls.loc[selected], effects.loc[selected]
    order = calls.astype(int).dot(pd.Series({"entry": 4, "replication": 2, "export": 1})).sort_values(ascending=False).index
    calls, effects = calls.loc[order], effects.loc[order]
    data = effects.reindex(columns=["entry", "replication", "export"]).to_numpy(float)
    limit = max(1.0, float(np.nanmax(np.abs(data))))
    fig, ax = plt.subplots(figsize=(5.4, max(3.0, .27 * len(calls))), dpi=220)
    image = ax.imshow(data, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for i in range(len(calls)):
        for j, phenotype in enumerate(["entry", "replication", "export"]):
            if bool(calls.iloc[i].get(phenotype, False)):
                ax.add_patch(Rectangle((j-.48, i-.48), .96, .96, fill=False, ec="black", lw=1.35))
    ax.set_xticks(range(3), ["vRNP entry", "vRNP replication", "vRNP export"], rotation=30, ha="right")
    ax.set_yticks(range(len(calls)), calls.index)
    ax.tick_params(labelsize=8)
    fig.colorbar(image, ax=ax, label="Effect, log2(observed / expected)", shrink=.55)
    fig.tight_layout()
    out = run.work / "artifacts/figure_4/figures"
    _save_figure(fig, out, "Figure4C_hierarchical_BH_hit_matrix")
    plt.close(fig)
    long = ledger.loc[ledger.matrix_hit].copy()
    run.save_table(long, "artifacts/figure_4/tables/Figure4C_hierarchical_BH_hit_matrix_gene_states.csv")


def plot_status_shifts(run, combined: pd.DataFrame, phenotype: str):
    import matplotlib.pyplot as plt
    frame = combined.loc[combined.phenotype.eq(phenotype) & combined.transition.isin(["hit to no hit", "no hit to hit"])].copy()
    frame = frame.loc[~frame.condition_key.isin(CONTROL_KEYS)]
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=220)
    colors = {"hit to no hit": "#e49a55", "no hit to hit": "#2a9d8f"}
    for row in frame.itertuples(index=False):
        x0 = row.effect_raw
        y0 = -math.log10(max(row.q_analytical_raw, 1e-300))
        x1 = row.effect_corrected
        y1 = -math.log10(max(row.q_analytical_corrected, 1e-300))
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=colors[row.transition], lw=1.2))
        ax.scatter([x0], [y0], s=26, facecolor="white", edgecolor=colors[row.transition], lw=1)
        ax.scatter([x1], [y1], s=42, facecolor=colors[row.transition], edgecolor="#172033", lw=.55)
        ax.annotate(row.condition_label_corrected, (x1, y1), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.axhline(-math.log10(Q_CUTOFF), color="#5b6574", ls=(0, (4, 3)), lw=1)
    for value in (-EFFECT_CUTOFF, EFFECT_CUTOFF):
        ax.axvline(value, color="#5b6574", ls=(0, (4, 3)), lw=1)
    ax.set(xlabel="Effect, log2(observed / expected)", ylabel="-log10(analytical BH-adjusted p-value)", title=f"{phenotype.capitalize()}: hit-status changes after correction")
    ax.spines[["top", "right"]].set_visible(False)
    relative = {"entry": "figure_2", "replication": "figure_3", "export": "figure_4"}[phenotype]
    out = run.work / f"artifacts/{relative}/figures/supplementary"
    stem = f"vRNP_{phenotype}_raw_corrected_status_shift_volcano"
    _save_figure(fig, out, stem)
    plt.close(fig)
    run.save_table(frame, f"artifacts/{relative}/tables/supplementary/{stem}_coordinates.csv")


def plot_replicate_agreement(run, combined: pd.DataFrame, phenotype: str):
    """Compare the same eligible replicate pairs before and after correction."""
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr

    frame = combined.loc[
        combined.phenotype.eq(phenotype)
        & ~combined.condition_key.isin(CONTROL_KEYS)
        & combined.well_effect_2_raw.notna()
        & combined.well_effect_2_corrected.notna()
    ].copy()
    columns = ["well_effect_1_raw", "well_effect_2_raw", "well_effect_1_corrected", "well_effect_2_corrected"]
    values = frame[columns].to_numpy(float)
    low = math.floor((np.nanmin(values) - .15) * 2) / 2
    high = math.ceil((np.nanmax(values) + .15) * 2) / 2
    limits = (low, high)
    color = {"entry": "#4b67ad", "replication": "#d39a2c", "export": "#5aa469"}[phenotype]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.25), constrained_layout=True)
    summaries = []
    for ax, prefix, title, denominator in (
        (axes[0], "raw", "Baseline-only", "plate reference"),
        (axes[1], "corrected", "Covariate-corrected", "expected"),
    ):
        x = frame[f"well_effect_1_{prefix}"]
        y = frame[f"well_effect_2_{prefix}"]
        delta = np.mean(np.abs(x-y))
        correlation = pearsonr(x, y).statistic
        ax.plot(limits, limits, color="#5b6574", lw=1, ls=(0, (4, 3)))
        ax.axhline(0, color="#d9dee7", lw=.8); ax.axvline(0, color="#d9dee7", lw=.8)
        ax.scatter(x, y, s=34, facecolor=color, edgecolor="#172033", lw=.55, alpha=.82)
        ax.text(.045, .955, f"mean |Δ replicate effect| = {delta:.2f}", transform=ax.transAxes, va="top", fontsize=8.5, fontweight="bold")
        ax.text(.045, .895, f"Pearson r = {correlation:.2f}", transform=ax.transAxes, va="top", fontsize=8.5)
        ax.set(title=title, xlim=limits, ylim=limits, xlabel=f"Replicate 1 effect\nlog2(observed / {denominator})", ylabel=f"Replicate 2 effect\nlog2(observed / {denominator})")
        ax.set_aspect("equal")
        summaries.append({"phenotype": phenotype, "state": prefix, "n": len(frame), "mean_absolute_replicate_difference": delta, "pearson_r": correlation})
    raw_delta = (frame.well_effect_1_raw-frame.well_effect_2_raw).abs()
    corrected_delta = (frame.well_effect_1_corrected-frame.well_effect_2_corrected).abs()
    percent = 100 * (corrected_delta < raw_delta).mean()
    axes[1].text(.045, .835, f"smaller replicate difference = {percent:.0f}%", transform=axes[1].transAxes, va="top", fontsize=8.5)
    fig.suptitle(f"vRNP {phenotype}: replicate agreement", fontsize=12.3, fontweight="bold")
    figure = {"entry": "figure_2", "replication": "figure_3", "export": "figure_4"}[phenotype]
    out = run.work / f"artifacts/{figure}/figures/supplementary"
    stem = f"Figure{figure[-1]}S_vRNP_{phenotype}_raw_corrected_replicate_agreement_hierarchical"
    _save_figure(fig, out, stem)
    plt.close(fig)
    run.save_table(frame, f"artifacts/{figure}/tables/supplementary/{stem}_coordinates.csv")
    run.save_table(pd.DataFrame(summaries).assign(percent_smaller_delta=percent), f"artifacts/{figure}/tables/supplementary/{stem}_summary.csv")
