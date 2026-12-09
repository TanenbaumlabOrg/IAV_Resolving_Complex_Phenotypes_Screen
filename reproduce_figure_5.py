"""Figure 5: successful trajectories, kinetic classes, and class usage.

Class fractions are conditional on successful completion. The reported analysis
recreates the seeded seven-class fit, applies the export-confidence and expert
curation rules stated in the Methods, and refits the final six classes.
"""
import ast
import numpy as np
import pandas as pd
import h5py
import joblib
from repro_common import launch
from repro_probability import legacy_panels
from repro_kinetic import reproduce_kinetic_inference
from repro_resolution import reproduce_route_resolution


# IMPORTANT ANALYSIS DENOMINATOR
# ------------------------------
# Every route/class result below is conditional on cells that completed entry,
# replication, and export under the frozen eligibility and curation rules. Route
# fractions therefore describe heterogeneity among successful trajectories; they
# do not estimate or compare the probability that a cell reaches success.

BASE = "artifacts/figure_5"
CURATED = BASE + "/class_analysis"
CODE = "pipeline"


def successful_cells(run):
    m = run.load("class_initial_fit.py")
    cells, counts = m.prepare_success_cells(m.load_summary())
    run.save_table(
        cells,
        "intermediate/kinetic_classes/Kinetic_Only/kinetic_only_success_cells_input.csv",
    )
    old = run.load("class_initial_assignments.py")
    old.recompute_k7_routes()
    return pd.read_csv(old.OUT_DIR / "kinetic_only_k7_success_cells_with_routes.csv")


def confidence(run, routes):
    """Recalculate scores from traces without loading the entire feature matrix.

    Refit the frozen classifier specification on the training HDF5, then apply
    it to screen trajectories. No accepted prediction table is used.
    """
    import sys
    source = "pipeline"
    sys.path.insert(0, str(run.work / source))
    cli = run.load(f"{source}/cli.py", "cli")
    model_dir = run.out / "refitted_export_classifier"
    args = cli.parser(True).parse_args(["--data", str(run.training), "--output", str(model_dir),
        "--tasks", "export", "--mode", "historical", "--jobs", str(run.args.jobs), "--overwrite"])
    cli.fit(args)
    path = model_dir / "mdl_rf_export_selfnorm_3feature_psi.joblib"
    bundle = joblib.load(path)
    model = bundle["model"]
    # Import just pure feature functions; the original exploratory script executes
    # unrelated training-data comparisons at module scope.
    src = run.work / "pipeline/export_confidence_features.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    defs = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
    namespace = {"np": np, "pd": pd}
    exec(compile(defs, str(src), "exec"), namespace)
    with h5py.File(run.screen, "r") as h:
        variable_names = [
            "".join(chr(int(value)) for value in h["variable_names"][:, index]).rstrip()
            for index in range(h["variable_names"].shape[1])
        ]
        signal_name = str(bundle.get("signal_column_name", "intensity_mean-1_nucleus")).replace("-", "_")
        if signal_name not in variable_names:
            raise KeyError(f"Required export signal is absent from the screen HDF5: {signal_name}")
        col = variable_names.index(signal_name)
        ids = np.asarray(h["unique_cell_label_all"]).ravel().astype(np.int64)
        times = np.asarray(h["time_index"]).ravel()
        signal = h["feature_data"][col, :]
        key = "phenotype_prediction_rerun_psi/ann_inf" if "phenotype_prediction_rerun_psi/ann_inf" in h else "ann_inf"
        onset = h[key][1, :]
    pos = np.flatnonzero(np.isin(ids, routes.unique_cell_label_all.to_numpy(np.int64)))
    pos = pos[np.lexsort((times[pos], ids[pos]))]
    breaks = np.r_[0, np.flatnonzero(np.diff(ids[pos])) + 1, len(pos)]
    rows, features = [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        ix = pos[a:b]
        x, start = namespace["export_features"](signal[ix], onset[ix])
        rows.append({"unique_cell_label_all": int(ids[ix[0]]), "feature_start_idx": start})
        features.append(x)
    x = np.nan_to_num(np.asarray(features), nan=0, posinf=0, neginf=0)
    df = pd.DataFrame(rows)
    df["model_export_prob"] = model.predict_proba(x)[:, 1]
    df["model_export_pred"] = model.predict(x)
    df = df.merge(routes[["unique_cell_label_all", "condition_label", "unique_plate_index", "k7_route"]],
                  on="unique_cell_label_all", validate="one_to_one")
    target = "export_confidence/successful_route_cells_export_model_features_probabilities.csv"
    run.save_table(df, f"{BASE}/tables/{target}")
    del ids, times, signal, onset, pos
    return df


def curate(run):
    m = run.load(f"{CODE}/class_model.py")
    cells = m.curate()
    fresh = m.METH / "curated6_success_cells_exportp075_oldroute1_removed.csv"
    # Store the curated six-class cohort used by every downstream class panel.
    run.save_table(cells, f"{CURATED}/tables/{fresh.name}")
    original = pd.read_csv(
        run.work
        / "intermediate/kinetic_classes/Kinetic_Only/kinetic_only_k7_success_cells_with_routes.csv"
    )
    exclude = {"NT", "WT", "3XWT", "NP", "BAFA", "BAFA+NP", "BAFA+NT"}
    keys = ["NT", "WT", "3XWT", "NP"] + sorted(set(original.condition_label.str.upper()) - exclude)
    counts = pd.crosstab(cells.condition_label.str.upper(), cells.curated6_route_number).reindex(index=keys, columns=range(1, 7), fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts.index.name = "condition"
    run.save_table(counts.reset_index(), f"{BASE}/tables/supplementary/Figure5S_route_cell_count_support.csv")
    return cells


def main_panels(run, cells):
    b = run.load(f"{CODE}/class_model.py")
    b.CHROME = run.out / "external_browser_disabled"
    b.panel_a_bottom()
    b.panel_b(cells)
    # Recalculate the representative-gene summary without rendering the
    # retired split-roadmap panel that originally owned this summary.
    summary_name = "Figure5D_curated6_representative_gene_summary.csv"
    summary = []
    for route_number, route in enumerate(b.ROUTES, start=1):
        gene = b.REPS[route_number]
        fractions, n_cells = b.frac_for(cells, gene, True)
        summary.append(
            {
                "route_number": b.RNUM[route],
                "route": route,
                "route_name": b.RNAME[route],
                "representative_gene": gene,
                "route_fraction": float(fractions[route]),
                "n_success_cells": n_cells,
                "forced_in_figure": gene == "OAS3",
            }
        )
    run.save_table(
        pd.DataFrame(summary),
        f"{CURATED}/tables/{summary_name}",
    )
    # The final route panel uses parallel highways rather than the retired split map.
    highway = run.load(
        "pipeline/class_highways.py",
        "figure5_highways_reproduction",
    )
    highway.INPUT = run.work / CURATED / "tables/curated6_success_cells_exportp075_oldroute1_removed.csv"
    highway.FIGURE_DIR = run.work / BASE / "figures"
    highway.METHODS_DIR = run.work / BASE / "tables/Parallel_highways"
    highway.main()
    # Cosine similarity remains hierarchically ordered without assigning gene classes.
    s = run.load(f"{CODE}/class_similarity.py")
    s.CHROME = run.out / "external_browser_disabled"
    s.make_f(cells)
    import fitz
    for svg in s.FIG.glob("*.svg"):
        if "ungrouped" in svg.name:
            continue
        with fitz.open(stream=svg.read_bytes(), filetype="svg") as document:
            pdf = document.convert_to_pdf()
        with fitz.open(stream=pdf, filetype="pdf") as document:
            document.save(svg.with_suffix(".pdf"))
            document[0].get_pixmap(matrix=fitz.Matrix(2, 2)).save(svg.with_suffix(".png"))
    print("Editable SVGs were rendered to PNG/PDF with MuPDF.", flush=True)


def profile_selection(run, cells):
    """Select and order the displayed class-usage profiles.

    Genes require at least 14 retained successful cells. The 25 largest total
    redistributions relative to plate-matched siControl are ordered by cosine
    similarity of their signed six-class shifts. No probability is calculated.
    """
    run.execute(f"{BASE}/pipeline/class_profile_similarity.py")
    run.execute(f"{BASE}/pipeline/class_profile_rotated.py")


def reproduce(run):
    curated_path = run.work / CURATED / "tables/curated6_success_cells_exportp075_oldroute1_removed.csv"
    if run.args.resume and curated_path.exists():
        cells = run.step(
            "Curated six routes (resume)",
            "Reuse this run's own completed HDF-derived route assignments after an interrupted downstream rendering stage.",
            lambda: pd.read_csv(curated_path),
        )
    else:
        cells = run.step("Successful trajectories", "Select ordered, complete successful trajectories and reproduce original labels for the frozen exclusion rule.", lambda: successful_cells(run))
        run.step("Export confidence", "Recalculate classifier probabilities from measured trajectories.", lambda: confidence(run, cells))
        cells = run.step("Curated six routes", "Apply expert exclusion and >=.75 confidence, refit and match route identities.", lambda: curate(run))
    run.step("Main route panels", "Recreate class geometry, timing and gene-profile similarity.", lambda: main_panels(run, cells))
    legacy_panels(run, 5, ["class_usage_plot", "class_control_highways"], "Supplementary")
    run.step(
        "Top25 profile shifts",
        "Recompute plate-matched class-usage shifts for genes with at least 14 successful cells.",
        lambda: profile_selection(run, cells),
    )
    run.step("Class-resolution support", "Calculate the balanced silhouette and reconstruction curves displayed for k=2-10.", lambda: resolution(run))
    run.step(
        "Continuous kinetic inference",
        "Rebuild covariate-corrected dynamics and score eligible perturbations against pooled siControl with the prespecified 30,000-draw Manhattan test.",
        lambda: reproduce_kinetic_inference(run),
    )
    run.require_outputs(
        f"{BASE}/tables/Parallel_highways/class_highways_route_fractions.csv",
        f"{CURATED}/tables/Figure5D_curated6_representative_gene_summary.csv",
        f"{BASE}/tables/supplementary/Route_shift_exploration/Figure5S_top25_NT_route_log2_heatmap_rotated_selection.csv",
        f"{BASE}/tables/supplementary/Route_shift_exploration/Figure5S_top25_NT_route_log2_heatmap_similarity_ordered_selection.csv",
        f"{BASE}/tables/supplementary/Route_k6_support/class_resolution_plot_balanced_silhouette.csv",
        f"{BASE}/tables/supplementary/Route_k6_support/route_reconstruction_k1_to_k10.csv",
        f"{BASE}/tables/supplementary/Kinetic_Inference/kinetic_inference_summary.json",
        f"{BASE}/tables/supplementary/Kinetic_Inference/kinetic_inference_cell_membership.csv",
        f"{BASE}/tables/supplementary/Kinetic_Inference/Scoring/kinetic_manhattan_perturbation_results_boot30000.csv",
        f"{BASE}/tables/supplementary/Kinetic_Inference/Scoring/kinetic_manhattan_bh_hits.csv",
    )


def resolution(run):
    """Calculate and render only the two displayed k-resolution diagnostics."""
    input_csv = (
        run.work
        / CURATED
        / "tables/curated6_success_cells_exportp075_oldroute1_removed.csv"
    )
    support = (
        run.work
        / BASE
        / "tables/supplementary/Route_k6_support"
    )
    balanced_target = support / "well_balanced_resamples.csv"
    reconstruction_target = support / "route_reconstruction_k1_to_k10.csv"
    if not (
        run.args.resume
        and balanced_target.exists()
        and reconstruction_target.exists()
    ):
        reproduce_route_resolution(
            input_csv, balanced_target, reconstruction_target
        )

    plot = run.load(
        f"{BASE}/pipeline/class_resolution_plot.py",
        "figure5_route_k6_support_reproduction",
    )
    plot.BALANCED = balanced_target
    plot.RECONSTRUCTION = reconstruction_target
    plot.OUT = run.work / BASE / "figures/supplementary/class_resolution_plot"
    plot.main()
    # Keep one canonical table path for the panel manifest and downstream audit.
    generated = plot.OUT.with_name(plot.OUT.name + "_balanced_silhouette.csv")
    canonical = support / "class_resolution_plot_balanced_silhouette.csv"
    canonical.write_bytes(generated.read_bytes())


if __name__ == "__main__":
    launch(5, reproduce)
