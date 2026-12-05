"""Exploratory cell-level inference for vRNP export.

This matches the candidate replication analysis: the accepted per-plate NT/WT
export model supplies cell-specific expected probabilities, cross-fitted NT/WT
wells estimate unexplained replicate variation, and a two-sided parametric-
bootstrap likelihood-ratio test assesses a common perturbation effect.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import chi2

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "sans-serif"
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    from adjustText import adjust_text
except ImportError:  # pragma: no cover
    adjust_text = None


ROOT = Path(r".")
OUT = ROOT / "intermediate/probability_models" / "export_model"
CODE = ROOT / "intermediate/probability_models" / "pipeline"
CELL_SOURCE = ROOT / "data/export_probability_core_covariates_all_genes_selected_cells_updated.csv"
WELL_SOURCE = ROOT / "data/export_probability_core_covariates_all_genes_well_level_updated.csv"
CURRENT = ROOT / (
    "artifacts/figure_4/tables/Fair_Control_Volcanoes/"
    "Figure4_export_probability_ebayes_volcano_fair_controls_table.csv"
)
EXCLUSIONS = ROOT / "data/downstream_condition_exclusions.csv"

N_SIM = 50_000
SEED = 20261112
CONTROL_NAMES = {"nt", "wt"}
DISPLAY_CONTROLS = {"nt", "wt", "3xwt"}
MIN_WELL = 10
MIN_TOTAL = 31
EPS = 1e-8

COLORS = {"strong hit": "#D7191C", "weak hit": "#F4A261", "no hit": "#D4D9DF"}
ORDER = ["no hit", "weak hit", "strong hit"]
LABEL_POSITIONS = {
    "HNRNPDL": (-1.53, 4.39),
    "MCM3AP": (-1.27, 4.48),
    "RUVBL2": (-1.04, 4.39),
    "TRIM22": (-0.80, 4.48),
    "TOMM22": (-0.61, 4.39),
    "MDM2": (0.30, 4.48),
    "PRKDC": (0.55, 4.39),
    "NP": (-0.99, 3.96),
    "HSPA4": (-0.76, 3.43),
    "TRIM21": (-0.18, 3.34),
    "TP53": (-0.43, 3.11),
    "SRRM2": (-0.73, 2.78),
    "ANGPTL4": (-0.44, 2.56),
    "HNRNPR": (-0.18, 2.04),
    "ANP32A": (0.36, 1.98),
    "MAPK12": (-0.64, 1.52),
}

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CODE))
import plot_export_probability_core_covariates_sorted as expmod  # noqa: E402
from hierarchical_entry_model import LogisticNormal, Replicate, bootstrap_pvalue  # noqa: E402
from downstream_exclusions import (  # noqa: E402
    apply_downstream_exclusions,
    load_downstream_replicate_exclusions,
)


SUMMARY_EXCLUDED_REPLICATES = load_downstream_replicate_exclusions("export_summary")


def load_cells() -> pd.DataFrame:
    cells = pd.read_csv(CELL_SOURCE, low_memory=False)
    cells["condition_key"] = cells.condition_label_lower.astype(str).str.lower()
    cells = apply_downstream_exclusions(cells, scope="all_downstream")
    cells = cells.loc[~cells.condition_key.eq("bafa")].reset_index(drop=True)
    return cells


def final_predictions(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild the accepted per-cell expected probabilities and verify wells."""
    pred, training = expmod.fit_predict(cells)
    rebuilt = expmod.build_well_table(pred)
    ratios = rebuilt[["plate", "plate_control_observed_over_expected"]].drop_duplicates()
    pred = pred.merge(ratios, on="plate", how="left", validate="many_to_one")
    pred["expected_export_probability_corrected"] = np.clip(
        pred.expected_export_probability * pred.plate_control_observed_over_expected,
        EPS,
        1.0 - EPS,
    )

    accepted = pd.read_csv(WELL_SOURCE)
    merged = rebuilt.merge(
        accepted,
        on=["condition_label", "plate", "well_id"],
        suffixes=("_rebuilt", "_accepted"),
        validate="one_to_one",
    )
    for column in ["expected_fraction_raw", "expected_fraction", "log2_observed_over_expected"]:
        delta = np.abs(
            merged[f"{column}_rebuilt"].to_numpy(float)
            - merged[f"{column}_accepted"].to_numpy(float)
        )
        if float(delta.max()) > 1e-10:
            raise RuntimeError(f"Export reconstruction mismatch for {column}: {delta.max()}")
    rebuilt.to_csv(OUT / "export_well_reconstruction.csv", index=False)
    training.to_csv(OUT / "export_model_training_reconstruction.csv", index=False)
    return pred.reset_index(drop=True), rebuilt


def predict_with_training(model, frame: pd.DataFrame, train: pd.DataFrame) -> np.ndarray:
    values = frame[expmod.FEATURES].copy()
    for feature in ["well_infected_fraction", "well_replication_fraction"]:
        values[feature] = values[feature].clip(
            lower=float(train[feature].min()), upper=float(train[feature].max())
        )
    return model.predict_proba(values.to_numpy(float))[:, 1]


def crossfit_control_replicates(cells: pd.DataFrame) -> tuple[list[Replicate], pd.DataFrame]:
    reps: list[Replicate] = []
    rows: list[dict[str, float | int | str]] = []
    controls = cells.loc[cells.condition_key.isin(CONTROL_NAMES)]
    for (plate, well_id), block in controls.groupby(["plate", "well_id"], sort=True):
        plate_controls = controls.loc[controls.plate.eq(plate)]
        train = plate_controls.loc[plate_controls.well_id.ne(well_id)].dropna(
            subset=expmod.FEATURES + ["exporting_ever"]
        )
        if len(train) < expmod.MIN_TRAIN_CELLS or train.exporting_ever.nunique() < 2:
            continue
        model = expmod.make_model()
        model.fit(train[expmod.FEATURES].to_numpy(float), train.exporting_ever.to_numpy(int))
        heldout_raw = predict_with_training(model, block, train)
        train_raw = predict_with_training(model, train, train)
        n_train = len(train)
        observed_smoothed = (float(train.exporting_ever.sum()) + 0.5) / (n_train + 1.0)
        expected_smoothed = (float(train_raw.sum()) + 0.5) / (n_train + 1.0)
        ratio = observed_smoothed / max(expected_smoothed, EPS)
        expected = np.clip(heldout_raw * ratio, EPS, 1.0 - EPS)
        y = block.exporting_ever.to_numpy(int)
        reps.append(Replicate(int(well_id), int(plate), y, expected))
        rows.append(
            {
                "plate": int(plate),
                "well_id": int(well_id),
                "condition_label": str(block.condition_label.iloc[0]),
                "n_cells": len(block),
                "observed": float(y.mean()),
                "expected_crossfit": float(expected.mean()),
                "crossfit_plate_baseline_ratio": ratio,
            }
        )
        print(f"Cross-fitted export control well {well_id}", flush=True)
    return reps, pd.DataFrame(rows)


def summary_excluded(cells: pd.DataFrame) -> pd.Series:
    return cells.apply(
        lambda row: (
            str(row.condition_key), int(row.plate), int(row.well_id)
        ) in SUMMARY_EXCLUDED_REPLICATES,
        axis=1,
    )


def eligible_conditions(cells: pd.DataFrame) -> list[str]:
    usable = cells.loc[~summary_excluded(cells)].copy()
    counts = usable.groupby(["condition_key", "well_id"]).size().rename("n").reset_index()
    retained = counts.loc[counts.n.ge(MIN_WELL)]
    summary = retained.groupby("condition_key").agg(
        n_wells=("well_id", "nunique"), total_cells=("n", "sum")
    )
    return sorted(
        key
        for key, row in summary.iterrows()
        if row.n_wells == 2
        and row.total_cells >= MIN_TOTAL
        and key not in DISPLAY_CONTROLS
        and key not in {"bafa", "np"}
    )


def make_gene_replicates(cells: pd.DataFrame, condition_key: str) -> list[Replicate]:
    selected = cells.loc[cells.condition_key.eq(condition_key)].copy()
    selected = selected.loc[~summary_excluded(selected)]
    reps: list[Replicate] = []
    for (plate, well_id), block in selected.groupby(["plate", "well_id"], sort=True):
        if len(block) < MIN_WELL:
            continue
        reps.append(
            Replicate(
                int(well_id),
                int(plate),
                block.exporting_ever.to_numpy(int),
                block.expected_export_probability_corrected.to_numpy(float),
            )
        )
    return reps


def summarize_test(
    cells: pd.DataFrame,
    condition_key: str,
    reps: list[Replicate],
    engine: LogisticNormal,
    tau: float,
    rng: np.random.Generator,
) -> dict[str, float | int | str]:
    beta, statistic, ll_alt = engine.fit_beta(reps, tau)
    lower, upper = engine.profile_interval(reps, tau, beta, ll_alt)
    p_boot = bootstrap_pvalue(engine, reps, tau, statistic, N_SIM, rng)
    y = np.concatenate([rep.y for rep in reps])
    p0 = np.concatenate([rep.p0 for rep in reps])
    observed = (y.sum() + 0.5) / (len(y) + 1.0)
    expected = (p0.sum() + 0.5) / (len(p0) + 1.0)
    return {
        "condition_label": str(cells.loc[cells.condition_key.eq(condition_key), "condition_label"].iloc[0]),
        "condition_key": condition_key,
        "n_replicates": len(reps),
        "n_cells": len(y),
        "n_exporting": int(y.sum()),
        "observed_fraction": float(observed),
        "expected_fraction": float(expected),
        "display_log2_observed_expected": float(np.log2(observed / expected)),
        "beta_log_odds": beta,
        "odds_ratio": math.exp(beta),
        "beta_ci95_lower": lower,
        "beta_ci95_upper": upper,
        "lrt": statistic,
        "p_asymptotic": float(chi2.sf(statistic, 1)),
        "p_parametric_bootstrap": p_boot,
        "plate_pair": "+".join(map(str, sorted(rep.plate for rep in reps))),
        "well_ids": ";".join(map(str, sorted(rep.well_id for rep in reps))),
    }


def test_genes(
    cells: pd.DataFrame, engine: LogisticNormal, tau: float, rng: np.random.Generator
) -> pd.DataFrame:
    rows = []
    for condition_key in eligible_conditions(cells):
        reps = make_gene_replicates(cells, condition_key)
        if len(reps) != 2 or sum(len(rep.y) for rep in reps) < MIN_TOTAL:
            continue
        rows.append(summarize_test(cells, condition_key, reps, engine, tau, rng))
        print(f"Tested export {condition_key}: p={rows[-1]['p_parametric_bootstrap']:.4g}", flush=True)

    # NP is gene-like for export but appears on all plates. Use the same fair
    # plate-pair combinations as the accepted volcano, then combine p-values
    # geometrically for display.
    np_reps = make_gene_replicates(cells, "np")
    if np_reps:
        by_plate: dict[int, list[Replicate]] = {}
        for rep in np_reps:
            by_plate.setdefault(rep.plate, []).append(rep)
        pair_rows = []
        for plate_a, plate_b in ((1, 4), (2, 5), (3, 6), (7, 8)):
            for rep_a in by_plate.get(plate_a, []):
                for rep_b in by_plate.get(plate_b, []):
                    reps = [rep_a, rep_b]
                    if sum(len(rep.y) for rep in reps) < MIN_TOTAL:
                        continue
                    result = summarize_test(cells, "np", reps, engine, tau, rng)
                    result["plate_pair"] = f"{plate_a}+{plate_b}"
                    pair_rows.append(result)
                    print(
                        f"Tested NP export fair pair {plate_a}+{plate_b} "
                        f"({rep_a.well_id}, {rep_b.well_id})",
                        flush=True,
                    )
        if pair_rows:
            pair_frame = pd.DataFrame(pair_rows)
            pair_frame.to_csv(OUT / "np_export_fair_pair_bootstrap_tests.csv", index=False)
            selected = cells.loc[cells.condition_key.eq("np") & ~summary_excluded(cells)]
            y = selected.exporting_ever.to_numpy(int)
            p0 = selected.expected_export_probability_corrected.to_numpy(float)
            observed = (y.sum() + 0.5) / (len(y) + 1.0)
            expected = (p0.sum() + 0.5) / (len(p0) + 1.0)
            rows.append(
                {
                    "condition_label": "NP",
                    "condition_key": "np",
                    "n_replicates": len(np_reps),
                    "n_cells": len(y),
                    "n_exporting": int(y.sum()),
                    "observed_fraction": float(observed),
                    "expected_fraction": float(expected),
                    "display_log2_observed_expected": float(np.log2(observed / expected)),
                    "beta_log_odds": float("nan"),
                    "odds_ratio": float("nan"),
                    "beta_ci95_lower": float("nan"),
                    "beta_ci95_upper": float("nan"),
                    "lrt": float("nan"),
                    "p_asymptotic": float(np.exp(np.log(pair_frame.p_asymptotic.clip(lower=1e-300)).mean())),
                    "p_parametric_bootstrap": float(
                        np.exp(np.log(pair_frame.p_parametric_bootstrap.clip(lower=1e-300)).mean())
                    ),
                    "plate_pair": "fair pairs 1+4;2+5;3+6;7+8",
                    "well_ids": ";".join(map(str, sorted(rep.well_id for rep in np_reps))),
                    "n_fair_pairs": len(pair_frame),
                }
            )
    return pd.DataFrame(rows)


def call(effect: pd.Series, pvalue: pd.Series) -> pd.Series:
    result = pd.Series("no hit", index=effect.index, dtype=object)
    result.loc[(pvalue < 0.05) & (effect.abs() >= 0.25)] = "weak hit"
    result.loc[(pvalue < 0.01) & (effect.abs() >= 0.50)] = "strong hit"
    return result


def draw_thresholds(ax: plt.Axes) -> None:
    ax.axhline(-np.log10(0.05), color="#9299A3", ls=(0, (3, 3)), lw=1.1)
    ax.axhline(-np.log10(0.01), color="#4F5966", ls=(0, (5, 3)), lw=1.2)
    for value in (-0.25, 0.25):
        ax.axvline(value, color="#9299A3", ls=(0, (3, 3)), lw=1.1)
    for value in (-0.50, 0.50):
        ax.axvline(value, color="#4F5966", ls=(0, (5, 3)), lw=1.2)
    ax.axvline(0, color="#7D838C", lw=0.9)


def panel(
    ax: plt.Axes,
    frame: pd.DataFrame,
    p_col: str,
    category_col: str,
    title: str,
    label_changed: bool,
    y_cap: float,
) -> None:
    x = frame.moderated_log2_effect.astype(float)
    y = -np.log10(np.clip(frame[p_col].astype(float), 1e-12, 1.0))
    plotted = y.clip(upper=y_cap)
    draw_thresholds(ax)
    for category in ORDER:
        mask = frame[category_col].eq(category)
        normal = mask & y.le(y_cap)
        clipped = mask & y.gt(y_cap)
        edge = "#18222E" if category != "no hit" else "none"
        ax.scatter(
            x[normal], plotted[normal], s=34 if category == "no hit" else 53,
            c=COLORS[category], edgecolor=edge, linewidth=0.8, alpha=0.9, zorder=3,
        )
        ax.scatter(
            x[clipped], plotted[clipped], marker="^",
            s=42 if category == "no hit" else 62, c=COLORS[category],
            edgecolor=edge, linewidth=0.8, alpha=0.9, zorder=4,
        )
    if label_changed:
        changed = frame.current_rule_call.ne(frame.cell_rule_call)
        for row, xx, yy in zip(frame.loc[changed].itertuples(), x[changed], plotted[changed]):
            label_x, label_y = LABEL_POSITIONS.get(row.condition_label, (xx + 0.04, yy + 0.05))
            ax.annotate(
                row.condition_label,
                xy=(xx, yy),
                xytext=(label_x, label_y),
                textcoords="data",
                fontsize=6.5,
                color="#28323D",
                ha="center",
                va="center",
                arrowprops={"arrowstyle": "-", "color": "#87909A", "lw": 0.42},
                zorder=6,
            )
    ax.set_title(title, fontsize=13, pad=9)
    ax.set_xlabel("vRNP-export effect, log2(observed / expected)", fontsize=10)
    ax.grid(color="#E6E9ED", lw=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_comparison(frame: pd.DataFrame) -> None:
    y_cap = 4.55
    x = frame.moderated_log2_effect.to_numpy(float)
    xlim = (float(x.min() - 0.18), float(max(1.0, x.max() + 0.18)))
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.7), sharex=True, sharey=True)
    panel(
        axes[0], frame, "current_plot_p", "current_rule_call",
        "Current replicate-level eBayes", False, y_cap,
    )
    panel(
        axes[1], frame, "p_parametric_bootstrap", "cell_rule_call",
        "Exploratory cell-level bootstrap", True, y_cap,
    )
    for ax in axes:
        ax.set_xlim(xlim)
        ax.set_ylim(0, y_cap + 0.12)
    axes[0].set_ylabel("-log10(p-value)", fontsize=10)
    handles = [
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=COLORS[category],
            markeredgecolor="#18222E" if category != "no hit" else "none",
            markersize=7, label=category,
        )
        for category in ("strong hit", "weak hit", "no hit")
    ] + [
        Line2D([0], [0], color="#4F5966", ls=(0, (5, 3)), lw=1.2, label="strong thresholds"),
        Line2D([0], [0], color="#9299A3", ls=(0, (3, 3)), lw=1.1, label="weak thresholds"),
    ]
    axes[1].legend(
        handles=handles, frameon=False, fontsize=8.5,
        loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0,
    )
    fig.suptitle("vRNP-export support: current and bootstrap analyses", fontsize=15, y=0.995)
    fig.text(
        0.5, 0.945,
        "Identical exploratory rules applied independently; labels mark changed assignments",
        ha="center", fontsize=9.2, color="#555D67",
    )
    fig.text(
        0.5, 0.012,
        "Exploratory comparison only. Strong: p < 0.01 and |effect| >= 0.5; "
        "weak: p < 0.05 and |effect| >= 0.25. No multiplicity adjustment. "
        "Upward triangles exceed the displayed y-range.",
        ha="center", fontsize=8.5, color="#555D67",
    )
    fig.subplots_adjust(left=0.065, right=0.84, bottom=0.13, top=0.88, wspace=0.10)
    for extension in ["png", "svg"]:
        fig.savefig(
            OUT / f"export_volcano_original_vs_cell_level_bootstrap.{extension}",
            dpi=300 if extension == "png" else None,
        )
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cells = load_cells()
    cells, _ = final_predictions(cells)
    controls, control_meta = crossfit_control_replicates(cells)
    engine = LogisticNormal(quadrature=11)
    tau, residuals = engine.fit_tau(controls)
    control_meta.merge(residuals, on=["plate", "well_id"], suffixes=("", "_fit")).to_csv(
        OUT / "export_crossfit_control_residuals.csv", index=False
    )
    genes = test_genes(cells, engine, tau, rng)
    genes.to_csv(OUT / "cell_level_export_gene_tests_unadjusted.csv", index=False)

    current = pd.read_csv(CURRENT)
    current = current.loc[~current.condition_label_lower.isin(DISPLAY_CONTROLS)].copy()
    merged = current.merge(genes, on="condition_label", how="inner", validate="one_to_one")
    merged["current_plot_p"] = merged.moderated_p
    fair = merged.fair_control_geomean_p.notna()
    merged.loc[fair, "current_plot_p"] = merged.loc[fair, "fair_control_geomean_p"]
    merged["current_rule_call"] = call(merged.moderated_log2_effect, merged.current_plot_p)
    merged["cell_rule_call"] = call(
        merged.moderated_log2_effect, merged.p_parametric_bootstrap
    )
    merged.to_csv(OUT / "export_current_vs_cell_level_comparison.csv", index=False)
    plot_comparison(merged)

    summary = pd.DataFrame(
        [
            {
                "n_selected_cells": len(cells),
                "n_control_wells_crossfit": len(controls),
                "tau_logit_sd_nt_wt": tau,
                "n_current_noncontrol_tests": len(current),
                "n_two_replicate_bootstrap_tests": len(genes),
                "n_merged_comparison": len(merged),
                "n_changed_calls": int(merged.current_rule_call.ne(merged.cell_rule_call).sum()),
                "bootstrap_simulations": N_SIM,
            }
        ]
    )
    summary.to_csv(OUT / "export_cell_level_analysis_summary.csv", index=False)
    print("\nCurrent calls:")
    print(merged.current_rule_call.value_counts().to_string())
    print("\nCell-level bootstrap calls:")
    print(merged.cell_rule_call.value_counts().to_string())
    print("\nTransitions:")
    print(pd.crosstab(merged.current_rule_call, merged.cell_rule_call).to_string())
    print(f"\nCross-fitted control tau: {tau:.6f}")
    print(f"Outputs: {OUT}")


if __name__ == "__main__":
    main()
