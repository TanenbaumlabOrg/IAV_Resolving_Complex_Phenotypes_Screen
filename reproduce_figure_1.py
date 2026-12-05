"""Figure 1: annotation, prediction accuracy, and scale of the live-cell screen.

Intent: quantify what manual annotation enables, evaluate the frozen classifiers
on held-out annotated cells, and show screen scale and binomial sampling precision.
Inputs: screen HDF5 and annotated training HDF5. Segmentation/tracking and manual
labels are inputs, not regenerated. No accepted prediction CSV is used for fitting.

The historical mode intentionally preserves the preprocessing used in the paper.
Cell-level cross-validation is not independent validation of prior model selection.
Replication rescue is evaluated on the cohort used to estimate its rules; those
apparent metrics must not be described as held-out validation.
"""
from pathlib import Path
import json
import sys
from repro_common import launch, SUMMARY

MAIN = "pipeline"
BASE = "artifacts/figure_1"


def training(run):
    code = run.work / MAIN
    sys.path.insert(0, str(code))
    cli = run.load(f"{MAIN}/cli.py", "cli")
    out = run.out / "refitted_classifiers"
    if run.args.resume and all((out / f"{p}_timing_predictions.csv").exists() for p in ["infection", "replication", "export"]):
        run.warn("Resumed this run's previously refitted classifiers; no accepted predictions were used.")
        return out
    args = cli.parser(True).parse_args([
        "--data", str(run.training), "--output", str(out),
        "--mode", "historical", "--replication-rescue", "--jobs", str(run.args.jobs)])
    cli.fit(args)
    return out


def classifier_plots(run, model_dir):
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, roc_auc_score
    figs = run.work / BASE / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    colors = {"infection": "#3b6ea8", "replication": "#d99a2b", "export": "#5aa469"}
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    timing, metrics = [], []
    for task, color in colors.items():
        frame = pd.read_csv(model_dir / f"{task}_cv_predictions.csv")
        fpr, tpr, _ = roc_curve(frame.label, frame.base_probability)
        auc = roc_auc_score(frame.label, frame.base_probability)
        ax.plot(fpr, tpr, color=color, label=f"{task.title()} (AUC {auc:.3f})")
        metrics.append(dict(phenotype=task, n=len(frame), auc=auc))
        t = pd.read_csv(model_dir / f"{task}_timing_predictions.csv")
        if task != "infection":
            # The accepted scatter displays the unconstrained timing prediction,
            # even beyond a recorded track. The classifier CLI instead emits NaN
            # when it cannot index that frame. Extrapolate only that plotting case
            # on the unit-TP grid from the fresh out-of-fold offset, not old values.
            missing = t.predicted_time_point.isna()
            index = t.start_index + np.maximum(1, np.rint(t.base_index + t.predicted_offset))
            t.loc[missing, "predicted_time_point"] = (t.annotated_time_point - t.annotated_index + index)[missing]
            t["error_tp"] = t.predicted_time_point - t.annotated_time_point
        timing.append(pd.DataFrame({"classifier": task.title(), "track_id": t.unique_identifier,
            "annotated_tp_final": t.annotated_time_point,
            "predicted_tp_final": t.predicted_time_point, "error_tp_final": t.error_tp}))
    ax.plot([0, 1], [0, 1], "--", color="0.7", lw=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", xlim=(0, 1), ylim=(0, 1))
    ax.set_box_aspect(1); ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(figs / f"final_classifier_roc_curves.{ext}", dpi=300)
    plt.close(fig)
    pd.DataFrame(metrics).to_csv(figs / "final_classifier_roc_curves_summary.csv", index=False)
    all_timing = pd.concat(timing, ignore_index=True)
    table = run.save_table(all_timing, f"{BASE}/figures/timing_prediction_scatter_data.csv")
    m = run.load(f"{MAIN}/make_timing_prediction_scatter_90pct.py")
    m.OUT_DIR, m.DATA_PATH = figs, table
    m.main()


def classifier_supplementary(run, model_dir):
    """Reproduce the accepted Figure S2 classifier diagnostics.

    Confusion matrices use the final documented class call: the base out-of-fold
    call for entry and export, and the rule-rescued call for replication. Timing
    residuals use the same extrapolated predictions as Figure 1F, preventing the
    supplementary export panel from silently losing one annotated cell.
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        confusion_matrix,
        recall_score,
        precision_score,
        balanced_accuracy_score,
    )

    tasks = ["infection", "replication", "export"]
    colors = {"infection": "#4b67ad", "replication": "#d39a2c", "export": "#2f8f65"}
    figures = run.work / BASE / "figures/supplementary"
    methods = run.work / BASE / "tables/supplementary"
    figures.mkdir(parents=True, exist_ok=True); methods.mkdir(parents=True, exist_ok=True)
    rows, metric_rows = [], []
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 4.1), dpi=240)
    for ax, task in zip(axes, tasks):
        predictions = pd.read_csv(model_dir / f"{task}_cv_predictions.csv")
        if task == "replication":
            predicted = predictions["posthoc_rescue_prediction_apparent"].to_numpy(int)
            decision = "base_oof_plus_documented_rule_rescue"
        else:
            predicted = predictions["base_prediction"].to_numpy(int)
            decision = "base_oof"
        observed = predictions["label"].to_numpy(int)
        matrix = confusion_matrix(observed, predicted, labels=[0, 1])
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        cmap = {"infection": "Blues", "replication": "YlOrBr", "export": "Greens"}[task]
        ax.imshow(normalized, vmin=0, vmax=1, cmap=cmap)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]}\n{normalized[i, j]:.0%}", ha="center", va="center", color="white" if normalized[i, j] > 0.55 else "#172033")
                rows.append({
                    "phenotype": task,
                    "observed": i,
                    "predicted": j,
                    "n": int(matrix[i, j]),
                    "row_fraction": float(normalized[i, j]),
                    "decision_rule": decision,
                })
        sensitivity = recall_score(observed, predicted, pos_label=1)
        specificity = recall_score(observed, predicted, pos_label=0)
        precision = precision_score(observed, predicted, pos_label=1)
        balanced = balanced_accuracy_score(observed, predicted)
        metric_rows.append({
            "phenotype": task,
            "n": len(observed),
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": precision,
            "balanced_accuracy": balanced,
            "decision_rule": decision,
        })
        title = "Entry" if task == "infection" else task.title()
        ax.set(
            title=f"{title}\nn = {len(observed)} cells",
            xlabel="Classifier annotated class",
            ylabel="Human annotated class",
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"],
        )
        ax.text(
            0.0,
            -0.31,
            "\n".join([
                f"Sensitivity   {sensitivity:.1%}",
                f"Specificity   {specificity:.1%}",
                f"Precision     {precision:.1%}",
                f"Balanced accuracy   {balanced:.1%}",
            ]),
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
    fig.tight_layout()
    for suffix in ["png", "svg", "pdf"]:
        fig.savefig(figures / f"Figure1S_classifier_confusion_matrices.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)
    run.save_table(pd.DataFrame(rows), f"{BASE}/tables/supplementary/Figure1S_classifier_confusion_matrix_values.csv")
    run.save_table(pd.DataFrame(metric_rows), f"{BASE}/tables/supplementary/Figure1S_classifier_confusion_summary.csv")

    timing_table = pd.read_csv(
        run.work / BASE / "figures/timing_prediction_scatter_data_minutes.csv"
    ).rename(columns={
        "classifier": "phenotype",
        "error_min": "timing_error_minutes",
    })
    run.save_table(timing_table, f"{BASE}/tables/supplementary/Figure1S_classifier_timing_residuals.csv")
    timing_table["phenotype"] = timing_table["phenotype"].str.lower().replace({"infection": "infection"})
    binned_rows, timing_summaries = [], []
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.8), dpi=240)
    for ax, task in zip(axes, tasks):
        block = timing_table.loc[timing_table.phenotype.eq(task)].copy()
        counts = (
            block.groupby(["annotated_time_min", "timing_error_minutes"], sort=True)
            .size().reset_index(name="count")
        )
        ax.scatter(
            counts.annotated_time_min,
            counts.timing_error_minutes,
            s=3.0 * counts["count"],
            color="black",
            alpha=0.85,
            linewidths=0,
            zorder=2,
        )
        grouped = block.groupby("annotated_time_min", sort=True)["timing_error_minutes"]
        summary = grouped.agg(n="size", median="median").reset_index()
        summary["q10"] = grouped.quantile(0.10).to_numpy()
        summary["q90"] = grouped.quantile(0.90).to_numpy()
        summary["phenotype"] = task
        binned_rows.append(summary)
        lower = summary["median"] - summary["q10"]
        upper = summary["q90"] - summary["median"]
        ax.errorbar(
            summary.annotated_time_min,
            summary["median"],
            yerr=np.vstack([lower, upper]),
            fmt="o",
            ms=3.0,
            color=colors[task],
            ecolor=colors[task],
            lw=0.8,
            capsize=1.5,
            zorder=4,
        )
        bias = float(block.timing_error_minutes.mean())
        mae = float(block.timing_error_minutes.abs().mean())
        timing_summaries.append({
            "phenotype": task,
            "n": len(block),
            "mean_bias_minutes": bias,
            "mean_absolute_error_minutes": mae,
        })
        title = "Entry" if task == "infection" else task.title()
        ax.axhline(0, color="0.35", lw=0.8, ls="--")
        ax.set(
            title=title,
            xlabel="Annotated time (min)",
            ylabel="Residuals (min)",
        )
        ax.text(
            0.02,
            -0.30,
            f"n = {len(block)}\nMean bias = {bias:+.2f} min\nMAE = {mae:.2f} min",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for suffix in ["png", "svg", "pdf"]:
        fig.savefig(figures / f"Figure1S_classifier_timing_residuals.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    run.save_table(pd.concat(binned_rows, ignore_index=True), f"{BASE}/tables/supplementary/Figure1S_classifier_timing_residual_bins.csv")
    run.save_table(pd.DataFrame(timing_summaries), f"{BASE}/tables/supplementary/Figure1S_classifier_timing_residual_summary.csv")


def screen_scale(run, model_dir):
    import pandas as pd
    figdir = run.work / BASE / "figures"
    methods = run.work / BASE / "tables"
    methods.mkdir(parents=True, exist_ok=True)
    m = run.load("pipeline/figure1_screen_scale_smooth_funnel.py", "screen_count_builder")
    m.METHOD_DIR = methods
    m.load_counts()
    p = run.load(f"{MAIN}/figure1_screen_scale_smooth_funnel_with_broken_ridges.py")
    p.FIG_DIR, p.METHOD_DIR = figdir, methods
    p.COUNTS_PATH = methods / "Figure1_screen_scale_smooth_funnel_counts.csv"
    p.PER_GENE_PATH = methods / "Figure1_screen_scale_smooth_funnel_per_gene_counts.csv"
    p.plot()
    leverage = run.load(f"{MAIN}/figure1_annotation_leverage_bars.py")
    leverage.FIG_DIR, leverage.METHOD_DIR = figdir, methods
    # Count training tracks from this run's feature tables, not historic JSON totals.
    for name in leverage.TRAINING_SUMMARIES:
        task = name.lower()
        target = methods / f"{task}_training_count.json"
        n = len(pd.read_csv(model_dir / f"{task}_training_features.csv"))
        target.write_text(json.dumps({"n_training_tracks": n}), encoding="utf-8")
        leverage.TRAINING_SUMMARIES[name] = target
    leverage.plot_leverage(leverage.read_data())


def wilson(run):
    """Sampling precision conditional on n; not uncertainty of the correction model."""
    import h5py
    import numpy as np
    import pandas as pd
    loader = run.load("screen_analysis_summary_loader.py")
    with h5py.File(run.screen, "r") as h:
        summary = loader.load_summary_df(h, SUMMARY)
    inf = run.load("analyze_covariate_delta_entry_pruned_pool_rf_no_intensity_t1_t20.py")
    rep = run.load("plot_replication_probability_expected_over_observed_plate7_bestof_experiment.py")
    exp = run.load("plot_export_probability_core_covariates_sorted.py")
    esrc = run.load("analyze_export_probability_covariate_screen_nt_wt.py")
    r = rep.prepare_summary(summary)
    cells = {
        "infection": (inf.filtered_cells(summary), "infected"),
        "replication": (rep.filter_replication_cells(r, rep.build_well_infected_fraction(r)), "replicating_ever"),
        "export": (exp.filter_export_cells(esrc.add_well_level_covariates(esrc.add_basic_columns(summary))), "exporting_ever")}
    refs = []
    for task, (df, outcome) in cells.items():
        nt = df[df.condition_label.str.lower().eq("nt")]
        well = nt.groupby(["plate", "well_id"])[outcome].agg(["size", "sum"])
        well = well[well["size"] >= 10]
        n, k = int(well["size"].sum()), int(well["sum"].sum())
        refs.append(dict(phenotype=task, nt_total_eligible_cells=n, nt_total_success=k,
                         nt_fraction=k/n, nt_percent=100*k/n, nt_wells=len(well),
                         mean_eligible_cells_per_nt_well=n/len(well),
                         mean_eligible_cells_per_two_nt_wells=2*n/len(well)))
    m = run.load("pipeline/figure1_supp_wilson_uncertainty_reference.py")
    m.load_nt_reference = lambda: pd.DataFrame(refs)
    m.main()


def representative_traces(run, model_dir):
    """Render all approved illustrative traces from this run's predictions.

    The six cell identifiers are a frozen display choice, not a performance
    selection. Their labels, probabilities and timing predictions are read from
    the freshly refitted out-of-fold classifier outputs.
    """
    module = run.load(
        "pipeline/"
        "make_replication_representative_traces.py",
        "figure1_replication_traces_reproduction",
    )
    module.SOURCE = model_dir
    module.OUT = run.work / BASE / "figures/supplementary"
    module.main()
    entry_export = run.load(
        "pipeline/"
        "make_entry_export_representative_traces.py",
        "figure1_entry_export_traces_reproduction",
    )
    entry_export.SOURCE = model_dir
    entry_export.HDF5 = run.training
    entry_export.OUT = run.work / BASE / "figures/supplementary"
    entry_export.main()


def reproduce(run):
    models = run.step("Fit classifiers", "Refit frozen models and obtain held-out class/timing predictions from annotated tracks.", lambda: training(run))
    run.step("Classifier panels", "Render ROC and timing panels using only this run's predictions.", lambda: classifier_plots(run, models))
    run.step("Classifier supplementary diagnostics", "Calculate confusion matrices and timing residuals from the same out-of-fold predictions.", lambda: classifier_supplementary(run, models))
    run.step("Screen scale", "Count detections, tracks and annotated training cells from their source inputs.", lambda: screen_scale(run, models))
    run.step("Wilson precision", "Separate binary sampling precision from between-well or model uncertainty.", lambda: wilson(run))
    run.step(
        "Representative classifier traces",
        "Render the frozen entry, replication and export true-positive and true-negative cells from fresh out-of-fold predictions.",
        lambda: representative_traces(run, models),
    )
    run.require_outputs(
        f"{BASE}/figures/final_classifier_roc_curves_summary.csv",
        f"{BASE}/figures/timing_prediction_scatter_data.csv",
        f"{BASE}/figures/timing_prediction_scatter_summary_90pct.csv",
        f"{BASE}/tables/supplementary/Figure1S_classifier_confusion_matrix_values.csv",
        f"{BASE}/tables/supplementary/Figure1S_classifier_confusion_summary.csv",
        f"{BASE}/tables/supplementary/Figure1S_classifier_timing_residuals.csv",
        f"{BASE}/tables/supplementary/Figure1S_classifier_timing_residual_bins.csv",
        f"{BASE}/tables/supplementary/Figure1S_classifier_timing_residual_summary.csv",
        f"{BASE}/tables/supplementary/Figure1S_wilson_uncertainty_nt_reference_counts.csv",
        f"{BASE}/figures/supplementary/representative_entry_traces_selected_cells.csv",
        f"{BASE}/figures/supplementary/representative_replication_traces_selected_cells.csv",
        f"{BASE}/figures/supplementary/representative_export_traces_selected_cells.csv",
    )


if __name__ == "__main__":
    launch(1, reproduce)
