"""Figure 2: locked vRNP entry correction and hit analysis.

The screen HDF5 is the numerical entry point. Frozen well-membership and model
JSON/CSV files specify the already approved analysis design but contain no
measured outcomes or fitted results. One freshly fitted locked vRNP entry table
is reused by every main, supplementary, and downstream panel.
"""
from repro_common import launch
from repro_probability import (
    F2, LOCKED_CACHE_DIR, LOCKED_MODEL_DIR, LOCKED_POOL_DIR, LOCKED_WELL,
    final_hierarchical_panels, infection, legacy_panels,
)


def render_example_panels(run):
    module = run.load(
        "pipeline/figure2e_locked_model_shift_variants.py",
        "figure2e_locked_reproduction",
    )
    module.SOURCE = run.work / LOCKED_CACHE_DIR
    module.MEMBERSHIP = run.work / LOCKED_POOL_DIR / "all_well_membership_flags.csv"
    module.LOCKED_MODEL = run.work / LOCKED_MODEL_DIR / "locked_infection_correction_model.json"
    module.FIGURE_DIR = run.work / F2 / "figures"
    module.METHOD_DIR = run.work / F2 / "tables/Figure2E_Locked_Model_Shifts"
    module.main()


def render_state_scatter(run):
    import pandas as pd

    # Recreate the benchmark's well-level outcome input from this run's locked
    # HDF5-derived entry table. The historical plotting helper expects the
    # observed fraction under its former ``obs_frac`` column name.
    fresh = pd.read_csv(run.work / LOCKED_WELL)
    fresh["obs_frac"] = fresh["observed"]
    compatible = run.save_table(
        fresh,
        "artifacts/figure_2/tables/"
        "Well_State_Raw_and_Plate_Baseline_Scatters/fresh_locked_well_source.csv",
    )
    state = run.load(
        "pipeline/"
        "figure2_well_state_raw_and_baseline_scatter.py",
        "figure2_well_state_reproduction",
    )
    state.WELL_SOURCE = compatible
    state.FIGURE_DIR = run.work / "artifacts/figure_2/figures"
    state.METHOD_DIR = run.work / (
        "artifacts/figure_2/tables/"
        "Well_State_Raw_and_Plate_Baseline_Scatters"
    )
    state.main()

    benchmark = run.load(
        "pipeline/density_metric_benchmark.py",
        "figure2_density_benchmark_reproduction",
    )
    # The density benchmark historically pointed to a developer-local CSV.
    # Use the cell table rebuilt by ``infection(run)`` from the supplied screen
    # HDF5 so a clean machine has no undeclared read dependency.
    benchmark.COMMON = run.work / LOCKED_CACHE_DIR / "common_cells.csv.gz"
    benchmark.WELLS = state.METHOD_DIR / "well_scatter_coordinates.csv"
    benchmark.OUT_FIG = run.work / F2 / "figures/Density_Metric_Benchmark"
    benchmark.OUT_DATA = run.work / F2 / "tables/Density_Metric_Benchmark"
    benchmark.main()
    module = run.load(
        "pipeline/figure2_global_mean_centered_entry_correlations.py",
        "figure2_state_scatter_reproduction",
    )
    module.SOURCE = benchmark.OUT_DATA / "density_metric_well_coordinates.csv"
    module.OUT_FIG = run.work / F2 / "figures/Global_Mean_Centered_Entry_Correlations"
    module.OUT_DATA = run.work / F2 / "tables/Global_Mean_Centered_Entry_Correlations"
    module.main()

    density = run.load(
        "pipeline/figure2s_density_across_plates_and_wells.py",
        "figure2_density_across_plates_reproduction",
    )
    density.SOURCE = benchmark.OUT_DATA / "density_metric_well_coordinates.csv"
    density.OUT = run.work / F2 / "figures/supplementary/Density_Across_Plates"
    density.main()


def render_control_collapse(run):
    module = run.load(
        "pipeline/"
        "figure2_locked_control_collapse.py",
        "figure2_control_collapse_reproduction",
    )
    module.SOURCE = run.work / F2 / "tables/Fair_Control_Volcanoes/locked_model_infection_well_effects.csv"
    module.OUT = run.work / F2
    module.main()


def render_feature_group_explained_variation(run):
    """Run the accepted held-out control-well feature-group analysis."""
    run.execute(
        "pipeline/"
        "figure2_locked_feature_group_explained_variation.py"
    )


def render_fair_control_audit(run):
    module = run.load(
        "pipeline/"
        "figure2_supp_fair_control_pvalue_audit.py",
        "figure2_fair_control_audit_reproduction",
    )
    fair = run.work / F2 / "tables/Fair_Control_Volcanoes"
    module.FAIR_DIR_CANDIDATES = [fair]
    module.OUT_FIG = run.work / F2 / "figures/supplementary"
    module.OUT_METHOD = run.work / F2 / "tables/supplementary"
    module.OUT_FIG.mkdir(parents=True, exist_ok=True)
    module.OUT_METHOD.mkdir(parents=True, exist_ok=True)
    module.main()


def build_transition_table(run):
    module = run.load(
        "pipeline/figure2_s2b_raw_corrected_hit_transition_audit.py",
        "figure2_s2b_transition_reproduction",
    )
    module.OUT_DIR = run.work / "artifacts/figure_2/tables/supplementary/Locked_Infection_Correction"
    module.main()


def render_s2d(run):
    module = run.load(
        "pipeline/figure2_s2d_selected_well_full_state_profiles.py",
        "figure2_s2d_reproduction",
    )
    module.SOURCE = run.work / LOCKED_CACHE_DIR
    module.MEMBERSHIP = run.work / LOCKED_POOL_DIR / "all_well_membership_flags.csv"
    module.SELECTED_EFFECTS = run.work / F2 / "tables/Figure2E_Locked_Model_Shifts/selected_replacement_wells.csv"
    module.OUT_FIG = run.work / F2 / "figures/supplementary"
    module.OUT_METHOD = run.work / F2 / "tables/supplementary"
    module.main()


def render_pool_validation(run):
    module = run.load(
        "pipeline/figure2s_entry_training_pool_validation.py",
        "figure2_pool_validation_reproduction",
    )
    module.CACHE = run.work / LOCKED_CACHE_DIR
    module.FOLDS = run.work / "intermediate/reproducibility/design/entry_pool_validation"
    module.MEMBERSHIP = run.work / LOCKED_POOL_DIR / "all_well_membership_flags.csv"
    module.CONFIG = run.work / LOCKED_MODEL_DIR / "locked_infection_correction_model.json"
    module.FIGURE_DIR = run.work / F2 / "figures/supplementary"
    module.METHOD_DIR = run.work / F2 / "tables/supplementary/Entry_Training_Pool_Validation"
    module.main()


def render_entry_replicate_agreement(run):
    module = run.load(
        "pipeline/figure2s2_vrnp_entry_replicate_agreement.py",
        "figure2_entry_replicate_agreement_reproduction",
    )
    module.INPUT_CSV = run.work / F2 / "tables/Fair_Control_Volcanoes/locked_model_infection_well_effects.csv"
    module.FIGURE_DIR = run.work / F2 / "figures/supplementary"
    module.TABLE_DIR = run.work / F2 / "tables/supplementary"
    module.main()


def reproduce(run):
    run.step(
        "Locked vRNP entry correction",
        "Reconstruct the accepted cohort/features from HDF5, fit five L2-logistic draws, calibrate frozen plate baselines, and average probabilities.",
        lambda: infection(run),
    )
    run.step(
        "Final hierarchical entry inference",
        "Estimate replicate heterogeneity from held-out controls, calibrate logistic-normal likelihood-ratio statistics by parametric null simulation, adjust empirical plus-one p-values for the eligible entry family by Benjamini-Hochberg, and apply the absolute 0.5 effect cutoff. Analytical p-values affect only volcano placement.",
        lambda: final_hierarchical_panels(run, ["entry"]),
    )
    run.step(
        "Control collapse",
        "Compare NT/NP wells against a common cross-plate raw baseline and the locked plate-plus-covariate correction.",
        lambda: render_control_collapse(run),
    )
    run.step(
        "Feature-group explained variation",
        "Estimate held-out control variation explained beyond plate baselines by four coherent covariate groups.",
        lambda: render_feature_group_explained_variation(run),
    )
    run.step("Figure 2E examples", "Render selected raw-to-corrected well shifts and seed-referenced state maps from the same locked draws.", lambda: render_example_panels(run))
    run.step("Well-state relationships", "Relate outcome-independent TP1 nuclear size/occupancy to observed well infection.", lambda: render_state_scatter(run))
    legacy_panels(run, 2, ["figure2_supp_plate_specific_baseline"], "Supplementary")
    run.step("S2D full state profiles", "Render the full locked-feature profiles for the four selected wells.", lambda: render_s2d(run))
    run.step(
        "Entry training-pool validation",
        "Compare controls-only, seed and extended relationship pools using identical blocked folds.",
        lambda: render_pool_validation(run),
    )
    run.require_outputs(
        f"{F2}/tables/Fair_Control_Volcanoes/locked_model_infection_well_effects.csv",
        f"{F2}/tables/Figure2F_vRNP_entry_hierarchical_BH_volcano_coordinates.csv",
        f"{F2}/tables/Density_Metric_Benchmark/density_metric_well_coordinates.csv",
        f"{F2}/tables/supplementary/Entry_Training_Pool_Validation/Figure2S_entry_training_pool_validation_summary.csv",
        f"{F2}/tables/supplementary/Figure2S_vRNP_entry_raw_corrected_replicate_agreement_hierarchical_coordinates.csv",
    )


if __name__ == "__main__":
    launch(2, reproduce)
