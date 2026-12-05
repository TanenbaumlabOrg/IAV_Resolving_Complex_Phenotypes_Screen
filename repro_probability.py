"""Shared probability analysis, with phenotype-specific denominators kept explicit.

vRNP entry asks whether a tracked cell develops a detected entry phenotype.
Replication conditions on vRNP entry. Export conditions on replication. A small denominator downstream is not
a measured negative phenotype. We retain those distinctions before hit testing.

All current vRNP-entry-dependent panels consume the same locked L2-logistic
correction. Historical RF/logistic alternatives remain archived but are not
inputs to the current validation chain.
"""
import numpy as np
import pandas as pd
import h5py
from repro_common import SUMMARY
import repro_infection_locked as locked_infection
from repro_hierarchical import (
    combined_ledger,
    plot_hit_matrix,
    plot_replicate_agreement,
    plot_status_shifts,
    plot_volcano,
)

F2 = "artifacts/figure_2"
F3D = "artifacts/figure_3"
F4 = "artifacts/figure_4"
LOCKED_MODEL_DIR = f"{F2}/tables/Locked_Infection_Correction_Model"
LOCKED_POOL_DIR = f"{F2}/tables/Locked_Infection_Relationship_Pool"
LOCKED_CACHE_DIR = f"{LOCKED_MODEL_DIR}/Reproduction"
LOCKED_WELL = f"{F2}/tables/Fair_Control_Volcanoes/locked_model_infection_well_effects.csv"


RELATIONSHIP_EXTENSION_GENES = {
    "PABPC4", "ANGPTL4", "CANX", "MCM3AP",
    "SLFN11", "MDM2", "ABCC1", "SERBP1",
}


def build_reference_pool(run, raw):
    """Construct the final 91-well reference pool and its 16-well extension.

    The seed list is the final selected set described in the Methods. Retained
    siControl and siNP wells set plate baselines. The eight extension genes add
    feature-space coverage for fitting the covariate relationship but do not
    contribute to plate baselines. Well 245 is the prespecified control outlier.
    """
    seed_path = (
        run.work
        / F2
        / "tables/Initial_Reference_Seed_Pool/selected_auxiliary_wells_hybrid_preferred.csv"
    )
    seed = pd.read_csv(seed_path)
    seed_keys = set(zip(seed["plate"].astype(int), seed["well_id"].astype(int)))
    wells = (
        raw[["plate", "well_id", "condition_label"]]
        .drop_duplicates()
        .sort_values(["plate", "well_id"])
        .reset_index(drop=True)
    )
    keys = list(zip(wells["plate"].astype(int), wells["well_id"].astype(int)))
    labels = wells["condition_label"].astype(str)
    # Plate 7 wells 254-272 start after TP1 and therefore cannot contribute to
    # the complete early-measurement cohort used to fit this correction.
    complete_early_cohort = ~(
        wells["plate"].eq(7) & wells["well_id"].between(254, 272)
    )
    controls = (
        labels.str.lower().isin({"nt", "np"})
        & wells["well_id"].ne(245)
        & complete_early_cohort
    )
    wells["baseline_allowed"] = np.asarray(
        [key in seed_keys for key in keys], dtype=bool
    ) | controls.to_numpy()
    wells["relationship_allowed"] = (
        wells["baseline_allowed"] | labels.str.upper().isin(RELATIONSHIP_EXTENSION_GENES)
    )
    if int(wells["baseline_allowed"].sum()) != 91:
        raise ValueError("The final reference pool must contain 91 wells.")
    if int(wells["relationship_allowed"].sum()) != 107:
        raise ValueError("The extended reference pool must contain 107 wells.")
    path = run.save_table(wells, f"{LOCKED_POOL_DIR}/all_well_membership_flags.csv")
    run.save_table(
        wells.loc[wells["relationship_allowed"]].copy(),
        f"{LOCKED_POOL_DIR}/locked_relationship_wells.csv",
    )
    return path


def summary(run, include_ran=True):
    loader = run.load("screen_analysis_summary_loader.py")
    with h5py.File(run.screen, "r") as h:
        return loader.load_summary_df(h, SUMMARY, include_ran=include_ran)


def infection(run):
    """Rebuild and fit the single locked vRNP entry correction from HDF5."""
    cache = run.work / LOCKED_CACHE_DIR / "common_cells.csv.gz"
    completed = run.work / LOCKED_WELL
    feature_path = run.work / LOCKED_CACHE_DIR / "feature_arrays.npz"
    if run.args.resume and cache.exists() and completed.exists() and feature_path.exists():
        run.warn("Resuming infection intermediates generated inside this run. For an independent check, use a new output folder without --resume.")
        return {"cells": pd.read_csv(cache), "wells": pd.read_csv(completed)}
    raw = summary(run)
    membership = build_reference_pool(
        run, locked_infection.infection_eligible_summary(raw)
    )
    config = run.work / LOCKED_MODEL_DIR / "locked_infection_correction_model.json"
    result = locked_infection.regenerate(run.screen, raw, membership, config)
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Legacy renderers attach the frozen membership manifest themselves. Keep
    # this cache measurement-only to avoid duplicate ``*_x``/``*_y`` columns.
    cache_cells = result["cells"].drop(
        columns=["baseline_allowed", "relationship_allowed"], errors="ignore"
    )
    cache_cells = cache_cells.merge(
        result["descriptive_features"],
        on="cell_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if cache_cells[locked_infection.DESCRIPTIVE_FEATURES].isna().any().any():
        raise RuntimeError("Descriptive Figure 2 state features were not rebuilt")
    cache_cells.to_csv(cache, index=False, compression="gzip")
    np.savez_compressed(feature_path, **{f"draw{i}": x for i, x in enumerate(result["feature_bank"])})
    # The accepted volcano-level well table contains only wells that can enter
    # testing. Preserve the complete 273-well diagnostic separately.
    complete_wells = result["wells"].copy()
    eligible_wells = complete_wells.loc[
        complete_wells["n_cells"].ge(10)
        & np.isfinite(complete_wells["log2_actual_over_expected"])
    ].copy()
    eligible_totals = eligible_wells.groupby("condition_label")["n_cells"].sum()
    eligible_wells = eligible_wells.loc[
        eligible_wells["condition_label"].isin(eligible_totals.loc[eligible_totals > 30].index)
    ].sort_values(["condition_label", "plate", "well_id"]).reset_index(drop=True)
    completed.parent.mkdir(parents=True, exist_ok=True)
    eligible_wells.to_csv(completed, index=False)
    run.save_table(eligible_wells, "data/locked_model_infection_well_effects.csv")
    broad_wells = locked_infection.observed_well_table(result["broad_cells"])
    baseline_source = run.save_table(
        broad_wells, "data/locked_model_infection_observed_well_table.csv"
    )
    baseline = run.load(f"{F2}/pipeline/calculate_initial_seed_plate_baselines.py")
    # The historical helper names its input after an obsolete RF analysis.
    # Override that module-level path explicitly so the locked logistic data are
    # never written under a scientifically misleading compatibility filename.
    baseline.WELL_SOURCE = baseline_source
    baseline.main()
    result["eligible_wells"] = eligible_wells
    return result


def replication(run):
    """Learn expected replication from NT/WT only, independently for each plate."""
    m = run.load("pipeline/figure3_compare_replication_model_ntwt_vs_3xwt.py")
    r = m.repmod
    s = r.prepare_summary(summary(run, include_ran=False))
    cells = r.filter_replication_cells(s, r.build_well_infected_fraction(s))
    # Historical replication model loader did not append the targeted RAN group.
    # Preserve that source behavior and quantify any reference mismatch explicitly.
    models = m.fit_models_for_controls(cells, {"nt", "wt"})
    pred = m.predict_with_models(cells, models, "nt_wt_only")
    well = m.build_well_table(pred)
    well = run.load("downstream_exclusions.py").apply_downstream_exclusions(well)
    run.save_table(pred, f"{F3D}/tables/Figure3_replication_model_ntwt_vs_ntwt3xwt_cell_predictions.csv")
    run.save_table(well, f"{F3D}/tables/Figure3_replication_model_ntwt_vs_ntwt3xwt_well_residuals.csv")
    run.save_table(pred, f"{F3D}/tables/Figure3_replication_model_ntwt_vs_ntwt3xwt_cell_predictions.csv")
    run.save_table(well, f"{F3D}/tables/Figure3_replication_model_ntwt_vs_ntwt3xwt_well_residuals.csv")
    out = run.save_table(well, f"{F3D}/tables/Figure3_probability_relationship_replication_ntwt_rf_well_level_unfiltered.csv")
    # The descriptive all-gene load distribution has its own historical cohort.
    # Do not substitute RF-training eligibility or replication-censored load here.
    load_source = run.load("plot_replication_probability_load_curve_detection_corrected.py")
    load_cells = load_source.load_selected_cells()
    load_cells["load_bin"] = load_cells["feature43_max_pre9"].map(load_source.assign_load_bin)
    run.save_table(load_cells, "data/replication_probability_detection_corrected_load_cells.csv")
    return cells, pred, well, models


def export(run):
    """Conditional export model: cell-cycle indicators and upstream well fractions."""
    m = run.load("plot_export_probability_core_covariates_sorted.py")
    src = run.load("analyze_export_probability_covariate_screen_nt_wt.py")
    src.SUMMARY_GROUP = SUMMARY
    s = src.add_well_level_covariates(src.add_basic_columns(src.load_summary_df()))
    selected = m.filter_export_cells(s)
    # The accepted final model uses only three stored cell-cycle indicators and
    # two well-level fractions. Historical code routed these cells through a
    # broad morphology/context extractor solely to discard incomplete rows.
    # The resulting accepted cohort is identical when built directly from the
    # main-HDF summary, avoiding obsolete context sidecars entirely.
    columns = [
        "cell_id", "condition_label", "condition_label_lower", "plate", "well_id",
        "upper_time", "exporting_ever", "log2_load", "infected_onset_time",
        "replicating_onset_time", "time_rep_minus_inf", src.PHASE_FEATURE,
        "well_infected_fraction", "well_replication_fraction",
        "well_lifespan_pool_n", "well_infected_pool_n", "plate_max_time_index",
        "available_tp_after_replication",
    ]
    features = selected[columns].drop_duplicates(subset=["cell_id"]).copy()
    features = features.sort_values("cell_id").reset_index(drop=True)
    features = src.add_phase_dummies(features)
    pred, train = m.fit_predict(features)
    well = m.build_well_table(pred)
    for name in ["export_probability_core_covariates_all_genes_well_level.csv",
                 "export_probability_core_covariates_all_genes_well_level_updated.csv",
                 "export_probability_hit_scoring_well_level_updated.csv",
                 "export_probability_hit_scoring_well_level_updated_minobs6.csv"]:
        run.save_table(well, "data/" + name)
    run.save_table(pred, "data/export_probability_core_covariates_all_genes_selected_cells.csv")
    run.save_table(pred, "data/export_probability_core_covariates_all_genes_selected_cells_updated.csv")
    run.save_table(train, "data/export_probability_core_covariates_training_summary.csv")
    return well


def final_hierarchical_panels(run, phenotypes=("entry", "replication", "export")):
    """Recalculate the final hierarchical/BH manuscript panels.

    The effect is the HDF5-derived cell-level log2(observed/expected). Support
    is calibrated by a parametric null for the two-sided logistic-normal
    likelihood-ratio statistic. Empirical plus-one p-values are adjusted by
    Benjamini-Hochberg within each phenotype and determine hit calls. Analytical
    likelihood-ratio p-values are retained only for uncapped volcano placement.
    Replicate heterogeneity is fixed at the 80th percentile of 500 control
    bootstraps. Phenotypes are evaluated in fixed entry-replication-export
    order through the latest phenotype requested by the current figure.
    """
    phenotypes = tuple(phenotypes)
    result = combined_ledger(run, phenotypes)
    corrected = result["corrected"]
    for phenotype in phenotypes:
        plot_volcano(run, corrected, phenotype)
        plot_status_shifts(run, result["combined"], phenotype)
        plot_replicate_agreement(run, result["combined"], phenotype)
    if set(phenotypes) == {"entry", "replication", "export"}:
        plot_hit_matrix(run, corrected)
    return result


def legacy_panels(run, figure, names, section="Main"):
    for name in names:
        relative = f"artifacts/Figure_{figure}/Code/{section}/{name}.py"
        run.step(
            name,
            "Render the manuscript panel from freshly generated intermediates.",
            lambda path=relative: run.execute(path),
        )
