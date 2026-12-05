"""Exploratory cell-level inference for vRNP replication.

This is a matched counterpart to the entry analysis analysis. It preserves
the accepted per-plate NT+WT random-forest expected probabilities, estimates
unexplained replicate variation from individually held-out NT/WT wells, and
uses a two-sided parametric-bootstrap likelihood-ratio test. No multiplicity
adjustment or manuscript classification decision is made here.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import chi2


ROOT = Path(r".")
OUT = ROOT / "intermediate/probability_models" / "replication_model"
CODE = ROOT / "intermediate/probability_models" / "pipeline"
CELL_SOURCE = ROOT / (
    "artifacts/figure_3/tables/"
    "Figure3_replication_model_ntwt_vs_ntwt3xwt_cell_predictions.csv"
)
WELL_SOURCE = ROOT / (
    "artifacts/figure_3/tables/"
    "Figure3_probability_relationship_replication_ntwt_rf_well_level_unfiltered.csv"
)
CURRENT = ROOT / (
    "artifacts/figure_4/tables/Fair_Control_Volcanoes/"
    "Figure4_replication_probability_ebayes_volcano_fair_controls_table.csv"
)
EXCLUSIONS = ROOT / "data" / "downstream_condition_exclusions.csv"

N_SIM = 50_000
SEED = 20261112
CONTROL_NAMES = {"nt", "wt"}
DISPLAY_CONTROLS = {"nt", "wt", "3xwt"}
MIN_WELL = 10
MIN_TOTAL = 31

COLORS = {"strong hit": "#D7191C", "weak hit": "#F4A261", "no hit": "#D4D9DF"}
ORDER = ["no hit", "weak hit", "strong hit"]
LABEL_POSITIONS = {
    "SRSF3": (-1.75, 4.38),
    "PLK3": (-0.46, 3.58),
    "RRM1": (-0.49, 3.00),
    "MCM3AP": (-0.45, 2.70),
    "COPG1": (-0.73, 2.10),
    "PRKACG": (-0.90, 1.78),
    "PHLDA2": (-0.47, 1.94),
    "RAB5A": (-0.27, 1.60),
    "HLA-B": (-0.20, 1.40),
    "NCBP3": (-0.12, 1.24),
    "PGD": (-0.52, 0.79),
    "TNPO1": (-0.31, 0.94),
    "LGALS3BP": (0.50, 3.07),
}

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CODE))
import plot_replication_probability_expected_over_observed_plate7_bestof_experiment as repmod  # noqa: E402
from hierarchical_entry_model import (  # noqa: E402
    LogisticNormal,
    Replicate,
    bootstrap_pvalue,
)
from downstream_exclusions import apply_downstream_exclusions  # noqa: E402


def load_cells() -> pd.DataFrame:
    cells = pd.read_csv(CELL_SOURCE, low_memory=False)
    cells = cells.loc[cells["model_name"].eq("nt_wt_only")].copy()
    cells["condition_key"] = cells.condition_label.astype(str).str.lower()
    cells = apply_downstream_exclusions(cells, scope="all_downstream")
    cells = cells.loc[~cells.condition_key.eq("bafa")].copy()
    cells = cells.reset_index(drop=True)
    return cells


def verify_well_reconstruction(cells: pd.DataFrame) -> pd.DataFrame:
    rebuilt = repmod.build_well_table(cells)
    accepted = pd.read_csv(WELL_SOURCE)
    accepted = apply_downstream_exclusions(accepted, scope="all_downstream")
    merged = rebuilt.merge(
        accepted,
        on=["condition_label", "plate", "well_id"],
        suffixes=("_rebuilt", "_accepted"),
        validate="one_to_one",
    )
    for column in ["expected_fraction", "observed_fraction", "log2fc_observed_over_expected"]:
        delta = np.abs(
            merged[f"{column}_rebuilt"].to_numpy(float)
            - merged[f"{column}_accepted"].to_numpy(float)
        )
        if float(delta.max()) > 1e-10:
            raise RuntimeError(f"Replication reconstruction mismatch for {column}: {delta.max()}")
    return rebuilt


def crossfit_control_replicates(cells: pd.DataFrame) -> tuple[list[Replicate], pd.DataFrame]:
    reps: list[Replicate] = []
    rows: list[dict[str, float | int | str]] = []
    for (plate, well_id), block in cells.loc[
        cells.condition_key.isin(CONTROL_NAMES)
    ].groupby(["plate", "well_id"], sort=True):
        plate_cells = cells.loc[cells.plate.eq(plate)]
        train = plate_cells.loc[
            plate_cells.condition_key.isin(CONTROL_NAMES)
            & plate_cells.well_id.ne(well_id)
        ].dropna(subset=repmod.FEATURE_COLS + ["replicating_ever"])
        if len(train) < repmod.MIN_TRAIN_CELLS or train.replicating_ever.nunique() < 2:
            continue
        model = repmod.fit_rf(train)
        expected = model.predict_proba(block[repmod.FEATURE_COLS].to_numpy(float))[:, 1]
        y = block.replicating_ever.to_numpy(int)
        reps.append(Replicate(int(well_id), int(plate), y, expected))
        rows.append(
            {
                "plate": int(plate),
                "well_id": int(well_id),
                "condition_label": str(block.condition_label.iloc[0]),
                "n_cells": len(block),
                "observed": float(y.mean()),
                "expected_crossfit": float(expected.mean()),
            }
        )
        print(f"Cross-fitted replication control well {well_id}", flush=True)
    return reps, pd.DataFrame(rows)


def eligible_conditions(cells: pd.DataFrame) -> list[str]:
    counts = (
        cells.groupby(["condition_key", "well_id"]).size().rename("n").reset_index()
    )
    retained = counts.loc[counts.n.ge(MIN_WELL)]
    summary = retained.groupby("condition_key").agg(
        n_wells=("well_id", "nunique"), total_cells=("n", "sum")
    )
    return sorted(
        key for key, row in summary.iterrows()
        if row.n_wells == 2 and row.total_cells >= MIN_TOTAL
        and key not in DISPLAY_CONTROLS and key != "bafa"
    )


def make_gene_replicates(cells: pd.DataFrame, condition_key: str) -> list[Replicate]:
    reps: list[Replicate] = []
    selected = cells.loc[cells.condition_key.eq(condition_key)]
    for (plate, well_id), block in selected.groupby(["plate", "well_id"], sort=True):
        if len(block) < MIN_WELL:
            continue
        reps.append(
            Replicate(
                int(well_id), int(plate),
                block.replicating_ever.to_numpy(int),
                block.expected_replication_prob.to_numpy(float),
            )
        )
    return reps


def test_genes(
    cells: pd.DataFrame, engine: LogisticNormal, tau: float, rng: np.random.Generator
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for condition_key in eligible_conditions(cells):
        reps = make_gene_replicates(cells, condition_key)
        if len(reps) != 2 or sum(len(rep.y) for rep in reps) < MIN_TOTAL:
            continue
        beta, statistic, ll_alt = engine.fit_beta(reps, tau)
        lower, upper = engine.profile_interval(reps, tau, beta, ll_alt)
        p_boot = bootstrap_pvalue(
            engine, reps, tau, statistic, N_SIM, rng
        )
        y = np.concatenate([rep.y for rep in reps])
        p0 = np.concatenate([rep.p0 for rep in reps])
        observed = (y.sum() + 0.5) / (len(y) + 1)
        expected = float(p0.mean())
        rows.append(
            {
                "condition_label": str(
                    cells.loc[cells.condition_key.eq(condition_key), "condition_label"].iloc[0]
                ),
                "condition_key": condition_key,
                "n_replicates": 2,
                "n_cells": len(y),
                "n_replicating": int(y.sum()),
                "observed_fraction": float(observed),
                "expected_fraction": expected,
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
        )
        print(f"Tested {condition_key}: beta={beta:.3f}, p={p_boot:.4g}", flush=True)
    # NP is represented repeatedly across all plates. Match the accepted
    # "fair-fight" display by testing every available two-well combination
    # within the established plate pairs, then summarize support geometrically.
    np_reps = make_gene_replicates(cells, "np")
    if np_reps:
        by_plate: dict[int, list[Replicate]] = {}
        for rep in np_reps:
            by_plate.setdefault(rep.plate, []).append(rep)
        pair_results: list[dict[str, float | int | str]] = []
        for plate_a, plate_b in ((1, 4), (2, 5), (3, 6), (7, 8)):
            for rep_a in by_plate.get(plate_a, []):
                for rep_b in by_plate.get(plate_b, []):
                    reps = [rep_a, rep_b]
                    if sum(len(rep.y) for rep in reps) < MIN_TOTAL:
                        continue
                    beta, statistic, _ = engine.fit_beta(reps, tau)
                    pair_results.append(
                        {
                            "plate_pair": f"{plate_a}+{plate_b}",
                            "well_ids": f"{rep_a.well_id};{rep_b.well_id}",
                            "beta": beta,
                            "lrt": statistic,
                            "p_asymptotic": float(chi2.sf(statistic, 1)),
                            "p_parametric_bootstrap": bootstrap_pvalue(
                                engine, reps, tau, statistic, N_SIM, rng
                            ),
                        }
                    )
                    print(
                        f"Tested NP fair pair {plate_a}+{plate_b} "
                        f"({rep_a.well_id}, {rep_b.well_id})",
                        flush=True,
                    )
        if pair_results:
            pair_frame = pd.DataFrame(pair_results)
            selected = cells.loc[cells.condition_key.eq("np")]
            y = selected.replicating_ever.to_numpy(int)
            p0 = selected.expected_replication_prob.to_numpy(float)
            observed = (y.sum() + 0.5) / (len(y) + 1)
            expected = float(p0.mean())
            rows.append(
                {
                    "condition_label": "NP",
                    "condition_key": "np",
                    "n_replicates": len(np_reps),
                    "n_cells": len(y),
                    "n_replicating": int(y.sum()),
                    "observed_fraction": float(observed),
                    "expected_fraction": expected,
                    "display_log2_observed_expected": float(np.log2(observed / expected)),
                    "beta_log_odds": float("nan"),
                    "odds_ratio": float("nan"),
                    "beta_ci95_lower": float("nan"),
                    "beta_ci95_upper": float("nan"),
                    "lrt": float("nan"),
                    "p_asymptotic": float(
                        np.exp(np.log(pair_frame.p_asymptotic.clip(lower=1e-300)).mean())
                    ),
                    "p_parametric_bootstrap": float(
                        np.exp(
                            np.log(
                                pair_frame.p_parametric_bootstrap.clip(lower=1e-300)
                            ).mean()
                        )
                    ),
                    "plate_pair": "fair pairs 1+4;2+5;3+6;7+8",
                    "well_ids": ";".join(map(str, sorted(rep.well_id for rep in np_reps))),
                    "n_fair_pairs": len(pair_frame),
                }
            )
            pair_frame.to_csv(OUT / "np_fair_pair_bootstrap_tests.csv", index=False)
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
    ax: plt.Axes, frame: pd.DataFrame, p_col: str, category_col: str,
    title: str, changed_labels: bool, y_cap: float,
) -> None:
    x = frame.moderated_log2_effect.astype(float)
    y = -np.log10(np.clip(frame[p_col].astype(float), 1e-12, 1))
    y_plot = y.clip(upper=y_cap)
    draw_thresholds(ax)
    for category in ORDER:
        category_mask = frame[category_col].eq(category)
        normal = category_mask & y.le(y_cap)
        clipped = category_mask & y.gt(y_cap)
        edge = "#18222E" if category != "no hit" else "none"
        ax.scatter(x[normal], y_plot[normal], s=34 if category == "no hit" else 53,
                   c=COLORS[category], edgecolor=edge, linewidth=0.8, alpha=0.9, zorder=3)
        ax.scatter(x[clipped], y_plot[clipped], marker="^",
                   s=42 if category == "no hit" else 62, c=COLORS[category],
                   edgecolor=edge, linewidth=0.8, alpha=0.9, zorder=4)
    if changed_labels:
        changed = frame.current_rule_call.ne(frame.cell_rule_call)
        for row, xx, yy in zip(frame.loc[changed].itertuples(), x[changed], y_plot[changed]):
            label_xy = LABEL_POSITIONS.get(row.condition_label, (xx + 0.03, yy + 0.06))
            ax.annotate(
                row.condition_label,
                (xx, yy),
                xytext=label_xy,
                textcoords="data",
                fontsize=6.5,
                color="#28323D",
                arrowprops={"arrowstyle": "-", "color": "#87909A", "lw": 0.45},
                zorder=6,
            )
    ax.set_title(title, fontsize=13, pad=9)
    ax.set_xlabel("vRNP-replication effect, log2(observed / expected)", fontsize=10)
    ax.grid(color="#E6E9ED", lw=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_comparison(merged: pd.DataFrame) -> None:
    y_cap = 4.55
    x = merged.moderated_log2_effect.to_numpy(float)
    xlim = (float(x.min() - 0.18), float(max(1.0, x.max() + 0.18)))
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.7), sharex=True, sharey=True)
    panel(axes[0], merged, "current_plot_p", "current_rule_call",
          "Original replicate-level eBayes", False, y_cap)
    panel(axes[1], merged, "p_parametric_bootstrap", "cell_rule_call",
          "Exploratory cell-level bootstrap", True, y_cap)
    for ax in axes:
        ax.set_xlim(xlim)
        ax.set_ylim(0, y_cap + 0.12)
    axes[0].set_ylabel("-log10(p-value)", fontsize=10)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[c],
               markeredgecolor="#18222E" if c != "no hit" else "none",
               markersize=7, label=c)
        for c in ("strong hit", "weak hit", "no hit")
    ] + [
        Line2D([0], [0], color="#4F5966", ls=(0, (5, 3)), lw=1.2,
               label="strong thresholds"),
        Line2D([0], [0], color="#9299A3", ls=(0, (3, 3)), lw=1.1,
               label="weak thresholds"),
    ]
    axes[1].legend(handles=handles, frameon=False, fontsize=8.5,
                   loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    fig.suptitle("vRNP-replication support: original and bootstrap analyses", fontsize=15, y=0.995)
    fig.text(0.5, 0.945,
             "Identical exploratory rules applied independently; labels mark changed assignments",
             ha="center", fontsize=9.2, color="#555D67")
    fig.text(0.5, 0.012,
             "Exploratory comparison only. Strong: p < 0.01 and |effect| >= 0.5; "
             "weak: p < 0.05 and |effect| >= 0.25. No multiplicity adjustment. "
             "Upward triangles exceed the displayed y-range.",
             ha="center", fontsize=8.5, color="#555D67")
    fig.subplots_adjust(left=0.065, right=0.84, bottom=0.13, top=0.88, wspace=0.10)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"replication_volcano_original_vs_cell_level_bootstrap.{suffix}",
                    dpi=300 if suffix == "png" else None)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cells = load_cells()
    rebuilt = verify_well_reconstruction(cells)
    rebuilt.to_csv(OUT / "replication_well_reconstruction.csv", index=False)
    controls, control_meta = crossfit_control_replicates(cells)
    engine = LogisticNormal(quadrature=11)
    tau, residuals = engine.fit_tau(controls)
    control_meta.merge(residuals, on=["plate", "well_id"], suffixes=("", "_fit")).to_csv(
        OUT / "replication_crossfit_control_residuals.csv", index=False
    )
    genes = test_genes(cells, engine, tau, rng)
    genes.to_csv(OUT / "cell_level_replication_gene_tests_unadjusted.csv", index=False)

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
    merged.to_csv(OUT / "replication_current_vs_cell_level_comparison.csv", index=False)
    plot_comparison(merged)

    summary = pd.DataFrame([
        {
            "n_cells": len(cells),
            "n_control_wells_crossfit": len(controls),
            "tau_logit_sd_nt_wt": tau,
            "n_current_noncontrol_tests": len(current),
            "n_cell_level_tests": len(genes),
            "n_matched_tests": len(merged),
            "simulations_per_gene": N_SIM,
            "simulation_p_floor": 1 / (N_SIM + 1),
        }
    ])
    summary.to_csv(OUT / "analysis_summary.csv", index=False)
    print("\nSummary:")
    print(summary.to_string(index=False))
    print("\nCurrent calls:")
    print(merged.current_rule_call.value_counts().to_string())
    print("\nCell-level calls under the same provisional rules:")
    print(merged.cell_rule_call.value_counts().to_string())
    print("\nTransitions:")
    print(pd.crosstab(merged.current_rule_call, merged.cell_rule_call).to_string())


if __name__ == "__main__":
    main()
