"""Control-only covariate resweep for exploratory infection-timing hits.

Entry timing uses siControl (``nt``) and siNP (``np``) as references;
replication and export timing use siControl only. Tested perturbations never
influence model selection, fitting, plate offsets, or well calibration.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(r".")
SUPPLEMENTARY_CODE = ROOT / "pipeline"
sys.path.insert(0, str(SUPPLEMENTARY_CODE))
import timing_model_core as base  # noqa: E402

OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Timing_control_only_covariate_resweep_buffered_load"
)
RNG_SEED = 20261127
N_FOLDS = 5


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    features: tuple[str, ...]
    parameter: float | int

    @property
    def complexity(self) -> tuple[int, int, float]:
        rank = {"ridge": 0, "hist_gradient_boosting": 1, "random_forest": 2}
        regularization = -float(self.parameter) if self.family == "ridge" else 0.0
        return rank[self.family], len(self.features), regularization


def add_log1p_columns(frame: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    out = frame.copy()
    transformed = []
    for column in columns:
        name = f"log1p__{column}"
        out[name] = np.log1p(pd.to_numeric(out[column], errors="coerce").clip(lower=0))
        transformed.append(name)
    return out, transformed


def balanced_fold_map(frame: pd.DataFrame, reference: np.ndarray) -> dict[int, int]:
    wells = frame.loc[reference, ["plate", "well_id"]].drop_duplicates().sort_values(["plate", "well_id"])
    mapping: dict[int, int] = {}
    for plate, block in wells.groupby("plate", sort=True):
        offset = (int(plate) * 2 + 1) % N_FOLDS
        for position, well_id in enumerate(block.well_id.astype(int)):
            mapping[well_id] = int((offset + position) % N_FOLDS)
    return mapping


def equal_well_loss(y: np.ndarray, predicted: np.ndarray, wells: np.ndarray) -> tuple[float, float, int]:
    values = np.asarray([
        np.mean((y[wells == well] - predicted[wells == well]) ** 2)
        for well in np.unique(wells)
    ], dtype=float)
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values))), int(len(values))


def make_estimator(candidate: Candidate):
    if candidate.family == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=float(candidate.parameter)))
    if candidate.family == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.06, max_leaf_nodes=15,
            min_samples_leaf=int(candidate.parameter), l2_regularization=1.0,
            random_state=RNG_SEED,
        )
    if candidate.family == "random_forest":
        return RandomForestRegressor(
            n_estimators=300, max_depth=7, min_samples_leaf=int(candidate.parameter),
            max_features=0.75, random_state=RNG_SEED, n_jobs=-1,
        )
    raise ValueError(candidate.family)


def fit_estimator(candidate: Candidate, x: np.ndarray, y: np.ndarray, wells: np.ndarray):
    model = make_estimator(candidate)
    weights = base.equal_well_weights(wells)
    if candidate.family == "ridge":
        model.fit(x, y, ridge__sample_weight=weights)
    else:
        model.fit(x, y, sample_weight=weights)
    return model


def estimate_offsets(
    y: np.ndarray, predicted: np.ndarray, plates: np.ndarray, wells: np.ndarray
) -> tuple[dict[int, float], float]:
    residual = y - predicted
    offsets = {}
    for plate in np.unique(plates):
        mask = plates == plate
        offsets[int(plate)] = float(np.average(residual[mask], weights=base.equal_well_weights(wells[mask])))
    fallback = float(np.average(residual, weights=base.equal_well_weights(wells)))
    return offsets, fallback


def apply_offsets(predicted: np.ndarray, plates: np.ndarray, offsets: dict[int, float], fallback: float) -> np.ndarray:
    return predicted + np.asarray([offsets.get(int(plate), fallback) for plate in plates], dtype=float)


def candidate_grid(feature_sets: dict[str, list[str]]) -> list[Candidate]:
    candidates = []
    for set_name, features in feature_sets.items():
        feature_tuple = tuple(features)
        for alpha in (1.0, 30.0, 300.0):
            candidates.append(Candidate(f"{set_name}__ridge_a{alpha:g}", "ridge", feature_tuple, alpha))
        candidates.append(Candidate(f"{set_name}__hgb_leaf25", "hist_gradient_boosting", feature_tuple, 25))
        candidates.append(Candidate(f"{set_name}__rf_leaf25", "random_forest", feature_tuple, 25))
    return candidates


def crossvalidated_predictions(
    frame: pd.DataFrame, candidate: Candidate, reference: np.ndarray,
    response_column: str, fold_map: dict[int, int],
) -> np.ndarray:
    predicted = np.full(len(frame), np.nan)
    features = list(candidate.features)
    complete = frame[features + [response_column]].notna().all(axis=1).to_numpy()
    reference = reference & complete
    wells = frame.well_id.to_numpy(int)
    plates = frame.plate.to_numpy(int)
    y = frame[response_column].to_numpy(float)
    folds = np.asarray([fold_map.get(int(well), -1) for well in wells], dtype=int)
    for heldout in sorted(set(folds[reference])):
        train = reference & (folds != heldout)
        test = reference & (folds == heldout)
        if not train.any() or not test.any():
            continue
        model = fit_estimator(candidate, frame.loc[train, features].to_numpy(float), y[train], wells[train])
        train_prediction = model.predict(frame.loc[train, features].to_numpy(float))
        offsets, fallback = estimate_offsets(y[train], train_prediction, plates[train], wells[train])
        fold_prediction = model.predict(frame.loc[test, features].to_numpy(float))
        predicted[test] = apply_offsets(fold_prediction, plates[test], offsets, fallback)
    return predicted


def run_sweep(
    frame: pd.DataFrame, candidates: list[Candidate], reference: np.ndarray,
    response_column: str, label: str,
) -> tuple[Candidate, pd.DataFrame, dict[int, int]]:
    fold_map = balanced_fold_map(frame, reference)
    y = frame[response_column].to_numpy(float)
    wells = frame.well_id.to_numpy(int)
    rows = []
    for index, candidate in enumerate(candidates, start=1):
        prediction = crossvalidated_predictions(frame, candidate, reference, response_column, fold_map)
        valid = reference & np.isfinite(prediction) & np.isfinite(y)
        mean_loss, sem_loss, n_wells = equal_well_loss(y[valid], prediction[valid], wells[valid])
        rows.append({
            "candidate": candidate.name, "family": candidate.family,
            "feature_set": candidate.name.split("__", 1)[0],
            "features": ";".join(candidate.features), "n_features": len(candidate.features),
            "parameter": candidate.parameter, "equal_well_cv_mse": mean_loss,
            "well_level_sem": sem_loss, "n_scored_wells": n_wells,
        })
        if index % 10 == 0:
            print(f"{label}: scored {index}/{len(candidates)} candidates", flush=True)
    table = pd.DataFrame(rows).sort_values("equal_well_cv_mse").reset_index(drop=True)
    minimum = table.iloc[0]
    threshold = float(minimum.equal_well_cv_mse + minimum.well_level_sem)
    by_name = {candidate.name: candidate for candidate in candidates}
    acceptable = table.loc[table.equal_well_cv_mse <= threshold].copy()
    acceptable["complexity"] = acceptable.candidate.map(lambda name: by_name[name].complexity)
    selected_name = acceptable.sort_values(["complexity", "equal_well_cv_mse"]).iloc[0].candidate
    table["within_one_se"] = table.equal_well_cv_mse <= threshold
    table["selected_one_se"] = table.candidate.eq(selected_name)
    table["minimum_cv_error"] = table.candidate.eq(minimum.candidate)
    return by_name[selected_name], table, fold_map


def fit_full_predictions(
    frame: pd.DataFrame, candidate: Candidate, reference: np.ndarray, response_column: str,
) -> np.ndarray:
    features = list(candidate.features)
    complete = frame[features + [response_column]].notna().all(axis=1).to_numpy()
    reference = reference & complete
    predicable = frame[features].notna().all(axis=1).to_numpy()
    wells = frame.well_id.to_numpy(int)
    plates = frame.plate.to_numpy(int)
    y = frame[response_column].to_numpy(float)
    model = fit_estimator(candidate, frame.loc[reference, features].to_numpy(float), y[reference], wells[reference])
    train_prediction = model.predict(frame.loc[reference, features].to_numpy(float))
    offsets, fallback = estimate_offsets(y[reference], train_prediction, plates[reference], wells[reference])
    predicted = np.full(len(frame), np.nan)
    raw = model.predict(frame.loc[predicable, features].to_numpy(float))
    predicted[predicable] = apply_offsets(raw, plates[predicable], offsets, fallback)
    return predicted


def entry_feature_sets() -> dict[str, list[str]]:
    features = list(base.locked.FEATURES)
    morphology, context, structural = features[:4], features[4:14], features[14:]
    return {
        "nuclear_area": ["nuclear_area"], "neighbors100": ["neighbors100"],
        "well_count": ["well_count"], "occupancy": ["occupancy"],
        "morphology": morphology, "local_context": context,
        "structural_density": structural, "morphology_local": morphology + context,
        "local_structural": context + structural,
        "morphology_structural": morphology + structural,
        "all_covariates": features,
    }


def prepare_entry():
    cells = pd.read_csv(base.ENTRY_CACHE / "locked_cells.csv.gz")
    archive = np.load(base.ENTRY_CACHE / "locked_features_and_prediction.npz")
    bank = [np.asarray(archive[f"draw_{i}"], dtype=float) for i in range(base.locked.N_DRAWS)]
    cells["condition_key"] = cells.condition_label.astype(str).str.lower()
    timed_mask = cells.infected.eq(1).to_numpy() & cells.onset.notna().to_numpy()
    cells["timing_response"] = np.nan
    cells.loc[timed_mask, "timing_response"] = base.log_timing(cells.loc[timed_mask, "onset"], subtract_first=True)
    for column, values in zip(base.locked.FEATURES, np.mean(bank, axis=0).T):
        cells[column] = values
    reference = timed_mask & cells.condition_key.isin({"nt", "np"}).to_numpy()
    selected, sweep, fold_map = run_sweep(
        cells, candidate_grid(entry_feature_sets()), reference, "timing_response", "entry"
    )
    indices = [base.locked.FEATURES.index(name) for name in selected.features]
    full, crossfit = [], []
    for draw in bank:
        draw_frame = cells.copy()
        for name, index in zip(selected.features, indices):
            draw_frame[name] = draw[:, index]
        full.append(fit_full_predictions(draw_frame, selected, reference, "timing_response"))
        crossfit.append(crossvalidated_predictions(draw_frame, selected, reference, "timing_response", fold_map))
    cells["timing_expected"] = np.nanmean(np.vstack(full), axis=0)
    cells["timing_residual"] = cells.timing_response - cells.timing_expected
    control_prediction = np.nanmean(np.vstack(crossfit), axis=0)
    control = cells.loc[reference, ["condition_key", "plate", "well_id", "timing_response"]].copy()
    control["timing_residual"] = control.timing_response - control_prediction[reference]
    timed = cells.loc[timed_mask].copy()
    info = {
        "reference_conditions": "siControl+siNP", "candidate": selected.name,
        "family": selected.family, "features": ";".join(selected.features),
        "selection": "plate-balanced grouped CV; one-standard-error rule",
        "measurement_draws": len(bank),
    }
    return timed, base.build_wells(timed), base.build_wells(control), info, sweep


def replication_feature_sets() -> dict[str, list[str]]:
    return {
        "load": ["log2_load"], "cell_cycle": ["phase_g1", "phase_mid", "phase_g2"],
        "well_infected_fraction": ["well_infected_fraction"],
        "load_cycle": ["log2_load", "phase_g1", "phase_mid", "phase_g2"],
        "load_well": ["log2_load", "well_infected_fraction"],
        "cycle_well": ["phase_g1", "phase_mid", "phase_g2", "well_infected_fraction"],
        "all_covariates": ["log2_load", "phase_g1", "phase_mid", "phase_g2", "well_infected_fraction"],
    }


def prepare_replication():
    cells = pd.read_csv(base.REPLICATION_CELLS)
    cells = cells.loc[cells.model_name.eq("nt_wt_only")].copy().reset_index(drop=True)
    cells["condition_key"] = cells.condition_label.astype(str).str.lower()
    cells["timing_response"] = np.where(
        cells.replicating_ever.eq(1) & cells.time_rep_minus_inf.notna(),
        base.log_timing(cells.time_rep_minus_inf), np.nan,
    )
    # A buffered pre-replication maximum, rather than an event-window average.
    cells["log2_load"] = np.log2(
        pd.to_numeric(cells.feature43_max_pre9_repminus2, errors="coerce").clip(lower=1)
    )
    timed_mask = cells.timing_response.notna().to_numpy()
    reference = timed_mask & cells.condition_key.eq("nt").to_numpy()
    selected, sweep, fold_map = run_sweep(
        cells, candidate_grid(replication_feature_sets()), reference, "timing_response", "replication"
    )
    cells["timing_expected"] = fit_full_predictions(cells, selected, reference, "timing_response")
    cells["timing_residual"] = cells.timing_response - cells.timing_expected
    crossfit = crossvalidated_predictions(cells, selected, reference, "timing_response", fold_map)
    control = cells.loc[reference, ["condition_key", "plate", "well_id", "timing_response"]].copy()
    control["timing_residual"] = control.timing_response - crossfit[reference]
    timed = cells.loc[timed_mask].copy()
    info = {
        "reference_conditions": "siControl", "candidate": selected.name,
        "family": selected.family, "features": ";".join(selected.features),
        "selection": "plate-balanced grouped CV; one-standard-error rule",
    }
    return timed, base.build_wells(timed), base.build_wells(control), info, sweep


EXPORT_MORPH = [
    "area_nucleus", "area_bbox_nucleus", "equivalent_diameter_area_nucleus",
    "perimeter_nucleus", "solidity_nucleus", "extent_nucleus",
]
EXPORT_CONTEXT = [
    "nn_distance_context", "local_density_k10_context", "crowding_count_r50_context",
    "crowding_count_r100_context", "crowding_count_r200_context",
    "local_cell_crowding_r100_context", "gaussian_density_sigma20_context",
    "gaussian_density_sigma50_context", "gaussian_density_sigma100_context",
    "near_edge_40px_context", "frame_cell_count_context", "local_fraction_r100_context",
]


def export_feature_sets(morph: list[str], context: list[str]) -> dict[str, list[str]]:
    phase = ["phase_g1", "phase_mid", "phase_g2"]
    well = ["well_infected_fraction", "well_replication_fraction"]
    return {
        "load": ["log2_load"], "cell_cycle": phase, "upstream_well": well,
        "morphology": morph, "local_context": context, "probability_core": phase + well,
        "state_core": ["log2_load"] + phase + well,
        "all_covariates": ["log2_load"] + phase + well + morph + context,
    }


def prepare_export(summary: pd.DataFrame):
    cells = pd.read_csv(
        ROOT / "data/export_probability_core_covariates_all_genes_selected_cells_buffered_load.csv"
    )
    timing = summary[["unique_cell_label_all", "time_exp_minus_rep"]].copy()
    timing = timing.rename(columns={"unique_cell_label_all": "cell_id"}).drop_duplicates("cell_id")
    cells = cells.merge(timing, on="cell_id", how="left", validate="one_to_one")
    cells["condition_key"] = cells.condition_label.astype(str).str.lower()
    valid = cells.exporting_ever.eq(1) & cells.time_exp_minus_rep.ge(3)
    cells["timing_response"] = np.where(valid, base.log_timing(cells.time_exp_minus_rep), np.nan)
    cells, morph = add_log1p_columns(cells, EXPORT_MORPH)
    cells, context = add_log1p_columns(cells, EXPORT_CONTEXT)
    timed_mask = cells.timing_response.notna().to_numpy()
    reference = timed_mask & cells.condition_key.eq("nt").to_numpy()
    selected, sweep, fold_map = run_sweep(
        cells, candidate_grid(export_feature_sets(morph, context)), reference, "timing_response", "export"
    )
    cells["timing_expected"] = fit_full_predictions(cells, selected, reference, "timing_response")
    cells["timing_residual"] = cells.timing_response - cells.timing_expected
    crossfit = crossvalidated_predictions(cells, selected, reference, "timing_response", fold_map)
    control = cells.loc[reference, ["condition_key", "plate", "well_id", "timing_response"]].copy()
    control["timing_residual"] = control.timing_response - crossfit[reference]
    timed = cells.loc[timed_mask].copy()
    info = {
        "reference_conditions": "siControl", "candidate": selected.name,
        "family": selected.family, "features": ";".join(selected.features),
        "selection": "plate-balanced grouped CV; one-standard-error rule",
    }
    return timed, base.build_wells(timed), base.build_wells(control), info, sweep


def plot_results(results: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=220)
    for ax, phenotype in zip(axes, ["entry", "replication", "export"]):
        block = results.loc[results.phenotype.eq(phenotype)].copy()
        hit = block.bh_hit_no_effect_threshold
        ax.scatter(
            block.loc[~hit, "hierarchical_effect_log2_timing"],
            -np.log10(block.loc[~hit, "q_bh_analytical"].clip(lower=base.EPS)),
            s=20, color="#c8cdd3", edgecolor="#263238", linewidth=0.2, alpha=0.7,
        )
        ax.scatter(
            block.loc[hit, "hierarchical_effect_log2_timing"],
            -np.log10(block.loc[hit, "q_bh_analytical"].clip(lower=base.EPS)),
            s=32, color="#d73027", edgecolor="#263238", linewidth=0.5,
        )
        for row in block.loc[hit].itertuples(index=False):
            ax.annotate(
                row.condition_key.upper(),
                (row.hierarchical_effect_log2_timing, -math.log10(max(row.q_bh_analytical, base.EPS))),
                xytext=(3, 3), textcoords="offset points", fontsize=7,
            )
        ax.axhline(-math.log10(0.05), color="#56616f", linestyle="--", linewidth=1)
        ax.axvline(0, color="#8a939d", linewidth=0.8)
        ax.set_title(phenotype.capitalize())
        ax.set_xlabel("Hierarchical timing effect (log2)")
        ax.set_ylabel("-log10(BH-adjusted p)")
    fig.suptitle("Control-only timing covariate resweep; no effect-size threshold", y=1.02)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"control_only_timing_resweep_bh.{suffix}", bbox_inches="tight")
    plt.close(fig)


def write_readme(summary: pd.DataFrame, results: pd.DataFrame, sweeps: dict[str, pd.DataFrame]) -> None:
    lines = [
        "# Control-only timing covariate resweep", "",
        "This exploratory analysis does not use the frozen probability reference pool.",
        "Entry uses siControl and siNP; replication and export use siControl only.",
        "No tested perturbation contributes to selection, fitting, plate offsets, or calibration.", "",
        "Covariate sets and model families were compared by plate-balanced grouped cross-validation.",
        "Each well contributed equal total weight. The simplest model within one standard error of",
        "the minimum error was selected. Relationships were shared across plates; plate offsets",
        "were estimated from reference wells.", "",
        "No timing effect-size threshold was used. The exploratory analysis rule was BH-adjusted",
        "analytical p < 0.05 within each phenotype. Parametric-null values are calibration only.", "",
        "## Selected models", "",
    ]
    for phenotype in ["entry", "replication", "export"]:
        row = summary.loc[summary.phenotype.eq(phenotype)].iloc[0]
        info = json.loads(row.model_info)
        lines.extend([
            f"### {phenotype.capitalize()}", "", f"- references: {info['reference_conditions']}",
            f"- selected candidate: `{info['candidate']}`", f"- family: `{info['family']}`",
            f"- features: `{info['features']}`", "", "Top candidates:", "", "```text",
            sweeps[phenotype].head(10)[[
                "candidate", "equal_well_cv_mse", "well_level_sem", "within_one_se",
                "selected_one_se", "minimum_cv_error",
            ]].to_string(index=False), "```", "",
        ])
    lines.extend(["## Calibration", "", "```text", summary.to_string(index=False), "```", ""])
    lines.extend(["## BH discoveries", ""])
    for phenotype in ["entry", "replication", "export"]:
        hits = results.loc[
            results.phenotype.eq(phenotype) & results.bh_hit_no_effect_threshold
        ].sort_values("q_bh_analytical")
        lines.extend([f"### {phenotype.capitalize()} ({len(hits)})", ""])
        lines.extend(["None." if hits.empty else "```text"])
        if not hits.empty:
            lines.extend([
                hits[[
                    "condition_key", "hierarchical_effect_log2_timing", "p_analytical",
                    "q_bh_analytical", "p_parametric_plus_one", "total_cells", "well_effects",
                ]].to_string(index=False), "```",
            ])
        lines.append("")
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    requested = set(sys.argv[1:]) or {"entry", "replication", "export"}
    invalid = requested.difference({"entry", "replication", "export"})
    if invalid:
        raise ValueError(f"Unknown phenotype(s): {sorted(invalid)}")
    prepared = {}
    if "entry" in requested:
        prepared["entry"] = prepare_entry()
    if "replication" in requested:
        prepared["replication"] = prepare_replication()
    if "export" in requested:
        prepared["export"] = prepare_export(base.load_summary())
    result_frames, summaries, calibrations = [], [], []
    sweeps: dict[str, pd.DataFrame] = {}
    for phenotype, (timed, wells, controls, info, sweep) in prepared.items():
        sweeps[phenotype] = sweep
        sweep.to_csv(OUT / f"{phenotype}_covariate_model_sweep.csv", index=False)
        timed.to_csv(OUT / f"{phenotype}_timed_cells_with_expected.csv.gz", index=False, compression="gzip")
        result, stage_summary, calibration = base.analyze_phenotype(
            phenotype, timed, wells, controls, info, rng
        )
        result["replicate_direction_agreement"] = result.well_effects.map(
            lambda value: np.nan if value == "fair-pair average" else (
                len({np.sign(float(item)) for item in str(value).split(";") if float(item) != 0}) <= 1
            )
        )
        result_frames.append(result)
        summaries.append(stage_summary)
        calibration.insert(0, "phenotype", phenotype)
        calibrations.append(calibration)
        print(
            f"{phenotype}: selected {info['candidate']}; tested {len(result)}; "
            f"BH hits {int(result.bh_hit_no_effect_threshold.sum())}", flush=True,
        )
    results = pd.concat(result_frames, ignore_index=True)
    summary = pd.DataFrame(summaries)
    calibration = pd.concat(calibrations, ignore_index=True)
    results.to_csv(OUT / "control_only_timing_tests.csv", index=False)
    summary.to_csv(OUT / "control_only_timing_summary.csv", index=False)
    calibration.to_csv(OUT / "heldout_control_pair_calibration.csv", index=False)
    if requested == {"entry", "replication", "export"}:
        plot_results(results)
        write_readme(summary, results, sweeps)
    else:
        (OUT / "README_partial_run.md").write_text(
            "# Buffered-load timing covariate resweep\n\n"
            "This partial run was restricted to: " + ", ".join(sorted(requested)) + ".\n"
            "The CSV files contain the requested model sweeps and timing tests.\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
