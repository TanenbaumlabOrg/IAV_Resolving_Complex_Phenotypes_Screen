"""Figure 4: conditional replication/export hits and cross-phenotype patterns.

Intent: identify perturbations with effect magnitude and statistical support,
without treating untestable downstream phenotypes as non-hits. Refit all three
probability models because the hit matrix and standardized-success examples need
infection as well as replication/export. All stages originate in declared HDF5s.

Hierarchical tests use binary cell outcomes while retaining the experimental
replicate as a random-effect level. NP is gene-like for replication/export.
Single-replicate technical entry exceptions are explicit, never duplicated.
Reference-standardized success fractions are derived model-adjusted summaries;
they are not observed counts from a single common cohort.
"""
from repro_common import launch
from repro_probability import export, final_hierarchical_panels, infection, replication


def render_replication_replicate_agreement(run):
    import pandas as pd

    keys = ["condition_label", "condition_label_lower", "plate", "well_id"]
    corrected_path = run.work / "artifacts/figure_3/tables/Figure3_probability_relationship_replication_ntwt_rf_well_level_unfiltered.csv"
    raw_path = run.work / "intermediate/figure_3/updated_raw_replication_probability_well_level.csv"
    corrected = pd.read_csv(corrected_path)
    raw = pd.read_csv(raw_path)
    raw = raw.rename(columns={"raw_replication_log2": "raw_replication_log2fc"})
    raw_columns = keys + [
        "baseline_fraction", "observed_smoothed", "baseline_smoothed",
        "raw_replication_log2fc",
    ]
    wells = corrected.merge(raw[raw_columns], on=keys, how="left", validate="one_to_one")
    if wells["raw_replication_log2fc"].isna().any():
        raise ValueError("Fresh raw replication effects did not merge one-to-one with corrected wells")
    input_csv = run.work / "artifacts/figure_3/tables/Figure3_probability_relationship_raw_replication_ntwt_rf_well_level.csv"
    input_csv.parent.mkdir(parents=True, exist_ok=True)
    wells.to_csv(input_csv, index=False)

    module = run.load(
        "pipeline/figure4s_vrnp_replication_replicate_agreement.py",
        "figure4_replication_replicate_agreement_reproduction",
    )
    module.INPUT_CSV = input_csv
    module.FIGURE_DIR = run.work / "artifacts/figure_4/figures/supplementary"
    module.TABLE_DIR = run.work / "artifacts/figure_4/tables/supplementary"
    module.main()


def render_export_replicate_agreement(run):
    module = run.load(
        "pipeline/figure4s_vrnp_export_replicate_agreement.py",
        "figure4_export_replicate_agreement_reproduction",
    )
    module.INPUT_CSV = run.work / "data/export_probability_hit_scoring_well_level_updated.csv"
    module.FIGURE_DIR = run.work / "artifacts/figure_4/figures/supplementary"
    module.TABLE_DIR = run.work / "artifacts/figure_4/tables/supplementary"
    module.main()


def reproduce(run):
    run.step(
        "Entry expectation prerequisite",
        "Rebuild the locked vRNP entry expectations from HDF5 for the cross-phenotype matrix.",
        lambda: infection(run),
    )
    run.step(
        "Replication expectation prerequisite",
        "Refit the accepted plate-specific NT/WT replication models from HDF5.",
        lambda: replication(run),
    )
    run.step(
        "Export expectation prerequisite",
        "Refit the accepted export model from HDF5 and publish its exact downstream input aliases.",
        lambda: export(run),
    )
    run.step(
        "Final cross-phenotype hierarchical inference",
        "Rebuild entry, replication and export expectations from HDF5; estimate control-derived replicate heterogeneity; calibrate likelihood-ratio statistics by parametric null simulation; adjust empirical plus-one p-values within phenotype; and render the two volcanoes, hit matrix, status shifts and agreement panels. Analytical p-values affect only volcano placement.",
        lambda: final_hierarchical_panels(run),
    )
    run.require_outputs(
        "artifacts/figure_4/tables/Figure4A_vRNP_replication_hierarchical_BH_volcano_coordinates.csv",
        "artifacts/figure_4/tables/Figure4B_vRNP_export_hierarchical_BH_volcano_coordinates.csv",
        "artifacts/figure_4/tables/Figure4C_hierarchical_BH_hit_matrix_gene_states.csv",
        "artifacts/figure_4/tables/supplementary/Figure4S_vRNP_export_raw_corrected_replicate_agreement_hierarchical_coordinates.csv",
    )


if __name__ == "__main__":
    launch(4, reproduce)
