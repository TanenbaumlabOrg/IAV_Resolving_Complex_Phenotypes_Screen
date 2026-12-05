"""Figure 3: viral load, replication probability and covariate-adjusted effects.

Intent: separate load-associated replication from perturbation effects beyond the
measured inputs. NT/WT-only per-plate forests use pre-TP9 load, cell cycle and well
infected fraction. Descriptive load curves use the separately replication-censored
load feature; they are not the fitted forest. Wilson intervals concern binary
sampling and do not include fitted-model uncertainty.

Raw/corrected infection-versus-replication scatters use two wells with >30 eligible
infected cells each, which is deliberately stricter than pooled volcano eligibility.
"""
from repro_common import launch
from repro_probability import final_hierarchical_panels, infection, replication, legacy_panels


def publish_load_curve_tables(run):
    """Publish the fresh analysis calculation under the accepted table paths."""
    import pandas as pd

    source = run.work / "artifacts/figure_3/tables"
    target = "artifacts/figure_3/tables"
    for name in (
        "Figure3_replication_probability_load_curve_bins_updated.csv",
        "Figure3_replication_probability_load_curve_smoothed_updated.csv",
        "Figure3F_replication_probability_load_curve_nt_wt_bins.csv",
        "Figure3F_replication_probability_load_curve_nt_wt_smoothed.csv",
    ):
        run.save_table(pd.read_csv(source / name), f"{target}/{name}")


def relationships(run):
    """Render the current relationship panels and publish their locked alias."""
    import pandas as pd
    run.execute(
        "pipeline/"
        "figure3_probability_effect_relationship_scatters_locked_infection.py"
    )
    source = (
        run.work / "artifacts/figure_3/tables/"
        "Figure3_probability_effect_relationships_updated_current.csv"
    )
    run.save_table(
        pd.read_csv(source),
        "artifacts/figure_3/tables/"
        "Figure3_probability_effect_relationships_locked_infection.csv",
    )


def histograms(run):
    """Render accepted within-group fraction histograms with explicit n."""
    module = run.load(
        "pipeline/"
        "figure3_supp_load_histogram_controls_and_gene_examples.py",
        "figure3_load_histograms_reproduction",
    )
    base = run.work / "artifacts/figure_3"
    module.BUNDLE = base
    module.OUT_FIG = base / "figures/supplementary"
    module.OUT_METHOD = base / "tables/supplementary"
    module.CONTROL_CELL_TABLE = base / "tables/Figure3_replication_probability_load_curve_selected_control_cells_updated.csv"
    module.ALL_GENE_CELL_TABLE = run.work / "data/replication_probability_detection_corrected_load_cells.csv"
    module.OUT_FIG.mkdir(parents=True, exist_ok=True)
    module.OUT_METHOD.mkdir(parents=True, exist_ok=True)
    module.main()


def replication_control_collapse(run):
    module = run.load(
        "pipeline/"
        "figure3_supp_replication_control_collapse_boxplot.py",
        "figure3_replication_control_collapse_reproduction",
    )
    module.SOURCE = (
        run.work / "artifacts/figure_3/tables/"
        "Figure3_replication_model_ntwt_vs_ntwt3xwt_well_residuals.csv"
    )
    base = run.work / "artifacts/figure_3"
    module.OUT_FIG = base / "figures/supplementary"
    module.OUT_METHOD = base / "tables/supplementary"
    module.main()


def replication_covariate_importance(run, result):
    """Jointly permute coherent feature groups within each plate's NT/WT cells."""
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.metrics import brier_score_loss, log_loss

    cells, _, _, models = result
    groups = {
        "load": ["feature43_max_pre9"],
        "infected_fraction": ["well_infected_fraction"],
        "cell_cycle": ["phase_g1", "phase_mid", "phase_g2"],
    }
    features = ["feature43_max_pre9", "phase_g1", "phase_mid", "phase_g2", "well_infected_fraction"]
    rng = np.random.default_rng(20261109)
    rows = []
    for plate, model in sorted(models.items()):
        data = cells.loc[
            cells["plate"].eq(plate) & cells["condition_label_lower"].isin(["nt", "wt"])
        ].dropna(subset=features + ["replicating_ever"]).copy()
        x = data[features].to_numpy(float)
        y = data["replicating_ever"].to_numpy(int)
        base = np.clip(model.predict_proba(x)[:, 1], 1e-8, 1 - 1e-8)
        base_brier = brier_score_loss(y, base)
        base_logloss = log_loss(y, base, labels=[0, 1])
        for name, columns in groups.items():
            indices = [features.index(column) for column in columns]
            brier, losses = [], []
            for _ in range(100):
                xp = x.copy()
                order = rng.permutation(len(xp))
                xp[:, indices] = xp[order][:, indices]
                probability = np.clip(model.predict_proba(xp)[:, 1], 1e-8, 1 - 1e-8)
                brier.append(brier_score_loss(y, probability) - base_brier)
                losses.append(log_loss(y, probability, labels=[0, 1]) - base_logloss)
            rows.append({
                "plate": int(plate), "feature_group": name,
                "delta_brier": float(np.mean(brier)), "delta_logloss": float(np.mean(losses)),
                "baseline_brier": float(base_brier), "baseline_logloss": float(base_logloss),
                "n_control_cells": int(len(data)),
            })
    table = pd.DataFrame(rows)
    for plate, index in table.groupby("plate").groups.items():
        table.loc[index, "fraction_brier_importance"] = table.loc[index, "delta_brier"] / table.loc[index, "delta_brier"].sum()
        table.loc[index, "fraction_logloss_importance"] = table.loc[index, "delta_logloss"] / table.loc[index, "delta_logloss"].sum()
    weights = table["n_control_cells"].to_numpy(float)
    overall = []
    for name in groups:
        subset = table.loc[table.feature_group.eq(name)]
        overall.append({
            "plate": "all", "feature_group": name,
            "delta_brier": float(np.average(subset.delta_brier, weights=subset.n_control_cells)),
            "delta_logloss": float(np.average(subset.delta_logloss, weights=subset.n_control_cells)),
            "baseline_brier": float(np.average(subset.baseline_brier, weights=subset.n_control_cells)),
            "baseline_logloss": float(np.average(subset.baseline_logloss, weights=subset.n_control_cells)),
            "n_control_cells": int(subset.n_control_cells.sum()),
        })
    overall = pd.DataFrame(overall)
    overall["fraction_brier_importance"] = overall.delta_brier / overall.delta_brier.sum()
    overall["fraction_logloss_importance"] = overall.delta_logloss / overall.delta_logloss.sum()
    table = pd.concat([table, overall], ignore_index=True)
    methods = "artifacts/figure_3/tables/supplementary"
    run.save_table(table, methods + "/Figure3S_replication_full_model_permutation_importance.csv")
    run.save_table(overall.assign(permutation_feature_group_importance=overall.fraction_brier_importance), methods + "/Figure3S_replication_covariate_group_contribution_summary.csv")

    order = ["load", "infected_fraction", "cell_cycle"]
    labels = {"load": "Single-cell\nload", "infected_fraction": "Well infected\nfraction", "cell_cycle": "Cell-cycle\nstate"}
    plot = overall.set_index("feature_group").loc[order]
    fig, ax = plt.subplots(figsize=(4.2, 2.35), dpi=240)
    values = plot.fraction_brier_importance.to_numpy(float)
    ax.barh(range(3), values, color="#9DBBD0", edgecolor="#111827", linewidth=1.0, height=0.58)
    ax.set_yticks(range(3), [labels[name] for name in order]); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("Permutation feature-group importance"); ax.set_title("Replication correction covariates")
    ax.grid(axis="x", alpha=0.22, lw=0.7); ax.spines[["top", "right"]].set_visible(False)
    for y, value in enumerate(values):
        ax.text(value + 0.02 if value < 0.88 else value - 0.03, y, f"{value:.2f}", va="center", ha="left" if value < 0.88 else "right")
    fig.tight_layout(pad=0.6)
    out = run.work / "artifacts/figure_3/figures/supplementary"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "Figure3S_replication_covariate_group_contribution.png", dpi=350, facecolor="white")
    fig.savefig(out / "Figure3S_replication_covariate_group_contribution.svg", facecolor="white")
    plt.close(fig)


def reproduce(run):
    run.step("Infection effect prerequisite", "Regenerate the infection axis, not a saved gene-effect table.", lambda: infection(run))
    result = run.step("Replication model", "Fit NT/WT-only models per plate and calculate expected replication.", lambda: replication(run))
    legacy_panels(run, 3, ["figure3_replication_probability_load_curves_updated"])
    publish_load_curve_tables(run)
    run.step(
        "Locked infection relationships",
        "Render raw/corrected infection-versus-replication effects and publish the locked numerical alias.",
        lambda: relationships(run),
    )

    run.step(
        "Normalized load histograms",
        "Show within-group fractions per load bin while retaining each group's underlying infected-cell count.",
        lambda: histograms(run),
    )
    run.step(
        "Replication control collapse",
        "Compare within-plate NT/WT variation before and after the final NT/WT replication model.",
        lambda: replication_control_collapse(run),
    )
    run.step(
        "Replication covariate importance",
        "Jointly permute each feature group within plate-matched NT/WT cells and measure loss of predictive accuracy.",
        lambda: replication_covariate_importance(run, result),
    )
    run.step(
        "Replication hierarchical supplementary panels",
        "Recalculate the baseline-only and corrected hierarchical evidence used for the replication status-shift and replicate-agreement panels.",
        lambda: final_hierarchical_panels(run, ["replication"]),
    )
    run.require_outputs(
        "artifacts/figure_3/tables/Figure3F_replication_probability_load_curve_nt_wt_bins.csv",
        "artifacts/figure_3/tables/Figure3F_replication_probability_load_curve_nt_wt_smoothed.csv",
        "artifacts/figure_3/tables/Figure3_probability_effect_relationships_locked_infection.csv",
        "artifacts/figure_3/tables/supplementary/Figure3S_replication_control_collapse_boxplot_wells.csv",
        "artifacts/figure_3/tables/supplementary/Figure3S_replication_full_model_permutation_importance.csv",
        "artifacts/figure_3/tables/supplementary/Figure3S_vRNP_replication_raw_corrected_replicate_agreement_hierarchical_coordinates.csv",
    )


if __name__ == "__main__":
    launch(3, reproduce)
