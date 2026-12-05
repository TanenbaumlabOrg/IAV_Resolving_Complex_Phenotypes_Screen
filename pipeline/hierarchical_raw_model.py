"""Run cell-level phenotype tests without covariate correction.

Expected probabilities are constant within a plate and are estimated only
from the phenotype-specific reference population. The binary outcomes,
eligibility rules, replicate structure, random-intercept likelihood, and NP
fair-pair handling match the covariate-corrected cell-level analyses.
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
BH_ROOT = ROOT / "intermediate/probability_models"
CODE = BH_ROOT / "pipeline"
OUT = BH_ROOT / "raw_model"

sys.path.insert(0, str(CODE))
import hierarchical_entry_model as entrymod  # noqa: E402
import hierarchical_export_model as exportmod  # noqa: E402
import hierarchical_replication_model as repmod  # noqa: E402


COLORS = {
    "strong hit": "#D7191C",
    "weak hit": "#F4A261",
    "no hit": "#D4D9DF",
}
ORDER = ["no hit", "weak hit", "strong hit"]
METHODS = [
    ("raw", "Raw p"),
    ("bh", "Benjamini-Hochberg"),
    ("holm", "Holm"),
    ("bonferroni", "Bonferroni"),
]
PLATE_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8))


def boolean_series(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    return values.astype(str).str.lower().eq("true")


def adjust_bh(pvalues: np.ndarray) -> np.ndarray:
    count = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted_ranked = ranked * count / np.arange(1, count + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty(count, dtype=float)
    adjusted[order] = np.clip(adjusted_ranked, 0.0, 1.0)
    return adjusted


def adjust_holm(pvalues: np.ndarray) -> np.ndarray:
    count = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted_ranked = ranked * np.arange(count, 0, -1)
    adjusted_ranked = np.maximum.accumulate(adjusted_ranked)
    adjusted = np.empty(count, dtype=float)
    adjusted[order] = np.clip(adjusted_ranked, 0.0, 1.0)
    return adjusted


def add_adjustments(frame: pd.DataFrame, p_source: str, prefix: str) -> None:
    pvalues = frame[p_source].to_numpy(float)
    frame[f"{prefix}_p_raw"] = pvalues
    frame[f"{prefix}_p_bh"] = adjust_bh(pvalues)
    frame[f"{prefix}_p_holm"] = adjust_holm(pvalues)
    frame[f"{prefix}_p_bonferroni"] = np.clip(pvalues * len(pvalues), 0.0, 1.0)
    for method, _ in METHODS:
        frame[f"{prefix}_call_{method}"] = call(
            frame[f"{prefix}_effect"], frame[f"{prefix}_p_{method}"]
        )


def call(effect: pd.Series, pvalue: pd.Series) -> pd.Series:
    result = pd.Series("no hit", index=effect.index, dtype=object)
    result.loc[(pvalue < 0.05) & (effect.abs() >= 0.25)] = "weak hit"
    result.loc[(pvalue < 0.01) & (effect.abs() >= 0.50)] = "strong hit"
    return result


def parse_wells(value: object) -> set[int]:
    if pd.isna(value):
        return set()
    return {int(part) for part in str(value).split(";") if part}


def plate_probability(
    cells: pd.DataFrame,
    outcome: str,
    reference_mask: pd.Series,
    plate: int,
    excluded_wells: set[int],
) -> float:
    selected = cells.loc[
        reference_mask
        & cells.plate.eq(plate)
        & ~cells.well_id.isin(excluded_wells),
        outcome,
    ].dropna()
    if selected.empty:
        raise RuntimeError(f"No reference cells remain for plate {plate}")
    return float((selected.sum() + 0.5) / (len(selected) + 1.0))


def crossfit_controls(
    cells: pd.DataFrame,
    outcome: str,
    control_mask: pd.Series,
    reference_mask: pd.Series,
) -> tuple[list[entrymod.Replicate], pd.DataFrame]:
    reps: list[entrymod.Replicate] = []
    rows = []
    controls = cells.loc[control_mask].copy()
    for (plate, well_id), block in controls.groupby(["plate", "well_id"], sort=True):
        baseline = plate_probability(
            cells, outcome, reference_mask, int(plate), {int(well_id)}
        )
        y = block[outcome].to_numpy(int)
        p0 = np.full(len(block), baseline, dtype=float)
        reps.append(entrymod.Replicate(int(well_id), int(plate), y, p0))
        rows.append(
            {
                "plate": int(plate),
                "well_id": int(well_id),
                "condition_label": str(block.condition_label.iloc[0]),
                "n_cells": len(block),
                "observed": float(y.mean()),
                "expected_crossfit": baseline,
            }
        )
    return reps, pd.DataFrame(rows)


def make_replicates(
    cells: pd.DataFrame,
    outcome: str,
    reference_mask: pd.Series,
    row: pd.Series,
) -> list[entrymod.Replicate]:
    wells = parse_wells(row.well_ids)
    selected = cells.loc[
        cells.condition_key.eq(row.condition_key) & cells.well_id.isin(wells)
    ].copy()
    reps = []
    for (plate, well_id), block in selected.groupby(["plate", "well_id"], sort=True):
        baseline = plate_probability(cells, outcome, reference_mask, int(plate), wells)
        y = block[outcome].to_numpy(int)
        reps.append(
            entrymod.Replicate(
                int(well_id), int(plate), y,
                np.full(len(block), baseline, dtype=float),
            )
        )
    return reps


def summarize_replicates(
    engine: entrymod.LogisticNormal,
    tau: float,
    reps: list[entrymod.Replicate],
) -> dict[str, float | int | str]:
    beta, statistic, ll_alt = engine.fit_beta(reps, tau)
    lower, upper = engine.profile_interval(reps, tau, beta, ll_alt)
    y = np.concatenate([rep.y for rep in reps])
    p0 = np.concatenate([rep.p0 for rep in reps])
    observed = (y.sum() + 0.5) / (len(y) + 1.0)
    expected = float(p0.mean())
    return {
        "n_replicates": len(reps),
        "n_cells": len(y),
        "n_success": int(y.sum()),
        "observed_fraction": float(observed),
        "expected_fraction": expected,
        "display_log2_observed_expected": float(np.log2(observed / expected)),
        "beta_log_odds": beta,
        "odds_ratio": math.exp(beta),
        "beta_ci95_lower": lower,
        "beta_ci95_upper": upper,
        "lrt": statistic,
        "p_asymptotic": float(chi2.sf(statistic, 1)),
        "plate_pair": "+".join(map(str, sorted(rep.plate for rep in reps))),
        "well_ids": ";".join(map(str, sorted(rep.well_id for rep in reps))),
    }


def test_family(
    cells: pd.DataFrame,
    outcome: str,
    reference_mask: pd.Series,
    corrected: pd.DataFrame,
    engine: entrymod.LogisticNormal,
    tau: float,
    np_fair_pairs: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    pair_rows = []
    for corrected_row in corrected.itertuples(index=False):
        row = pd.Series(corrected_row._asdict())
        reps = make_replicates(cells, outcome, reference_mask, row)
        if np_fair_pairs and row.condition_key == "np":
            by_plate: dict[int, list[entrymod.Replicate]] = {}
            for rep in reps:
                by_plate.setdefault(rep.plate, []).append(rep)
            local_pairs = []
            for plate_a, plate_b in PLATE_PAIRS:
                for rep_a in by_plate.get(plate_a, []):
                    for rep_b in by_plate.get(plate_b, []):
                        result = summarize_replicates(engine, tau, [rep_a, rep_b])
                        result.update(
                            condition_label="NP",
                            condition_key="np",
                            plate_pair=f"{plate_a}+{plate_b}",
                        )
                        local_pairs.append(result)
                        pair_rows.append(result)
            pair_frame = pd.DataFrame(local_pairs)
            if pair_frame.empty:
                continue
            y = np.concatenate([rep.y for rep in reps])
            p0 = np.concatenate([rep.p0 for rep in reps])
            observed = (y.sum() + 0.5) / (len(y) + 1.0)
            expected = float(p0.mean())
            rows.append(
                {
                    "condition_label": "NP",
                    "condition_key": "np",
                    "n_replicates": len(reps),
                    "n_cells": len(y),
                    "n_success": int(y.sum()),
                    "observed_fraction": float(observed),
                    "expected_fraction": expected,
                    "display_log2_observed_expected": float(np.log2(observed / expected)),
                    "beta_log_odds": np.nan,
                    "odds_ratio": np.nan,
                    "beta_ci95_lower": np.nan,
                    "beta_ci95_upper": np.nan,
                    "lrt": np.nan,
                    "p_asymptotic": float(
                        np.exp(np.log(pair_frame.p_asymptotic.clip(lower=1e-300)).mean())
                    ),
                    "plate_pair": "fair pairs 1+4;2+5;3+6;7+8",
                    "well_ids": ";".join(map(str, sorted(rep.well_id for rep in reps))),
                    "n_fair_pairs": len(pair_frame),
                }
            )
            continue

        if len(reps) != 2:
            raise RuntimeError(
                f"Expected two replicates for {row.condition_key}, found {len(reps)}"
            )
        result = summarize_replicates(engine, tau, reps)
        result.update(
            condition_label=str(row.condition_label),
            condition_key=str(row.condition_key),
        )
        rows.append(result)
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def draw_thresholds(ax: plt.Axes) -> None:
    ax.axhline(-np.log10(0.05), color="#9299A3", ls=(0, (3, 3)), lw=1.0)
    ax.axhline(-np.log10(0.01), color="#4F5966", ls=(0, (5, 3)), lw=1.1)
    for value in (-0.25, 0.25):
        ax.axvline(value, color="#9299A3", ls=(0, (3, 3)), lw=1.0)
    for value in (-0.50, 0.50):
        ax.axvline(value, color="#4F5966", ls=(0, (5, 3)), lw=1.1)
    ax.axvline(0, color="#7D838C", lw=0.8)


def plot_adjustments(
    phenotype: str,
    frame: pd.DataFrame,
    output: Path,
    y_cap: float | None,
) -> None:
    x = frame.raw_effect.to_numpy(float)
    all_p = frame[[f"raw_p_{method}" for method, _ in METHODS]].to_numpy(float)
    all_y = -np.log10(np.clip(all_p, 1e-300, 1.0))
    ymax = float(y_cap + 0.12) if y_cap is not None else float(all_y.max() * 1.04 + 0.25)

    fig, axes = plt.subplots(1, 4, figsize=(20.0, 5.3), sharex=True, sharey=True)
    for ax, (method, title) in zip(axes, METHODS):
        p = frame[f"raw_p_{method}"].to_numpy(float)
        y = -np.log10(np.clip(p, 1e-300, 1.0))
        plotted = np.minimum(y, y_cap) if y_cap is not None else y
        draw_thresholds(ax)
        for category in ORDER:
            mask = frame[f"raw_call_{method}"].eq(category).to_numpy()
            normal = mask if y_cap is None else mask & (y <= y_cap)
            clipped = np.zeros(len(frame), dtype=bool) if y_cap is None else mask & (y > y_cap)
            edge = "#18222E" if category != "no hit" else "none"
            ax.scatter(
                x[normal], plotted[normal],
                s=27 if category == "no hit" else 43,
                c=COLORS[category], edgecolor=edge, linewidth=0.7,
                alpha=0.9, zorder=3 if category != "no hit" else 2,
            )
            if clipped.any():
                ax.scatter(
                    x[clipped], plotted[clipped], marker="^",
                    s=35 if category == "no hit" else 52,
                    c=COLORS[category], edgecolor=edge, linewidth=0.7,
                    alpha=0.9, zorder=4,
                )
        counts = frame[f"raw_call_{method}"].value_counts()
        ax.set_title(
            f"{title}\nstrong {counts.get('strong hit', 0)} | weak {counts.get('weak hit', 0)}",
            fontsize=10.5, pad=8,
        )
        ax.set_xlim(float(x.min() - 0.15), float(x.max() + 0.15))
        ax.set_ylim(0, ymax)
        ax.set_xlabel("log2(observed / plate reference)", fontsize=9)
        ax.grid(color="#E6E9ED", lw=0.65, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("-log10(p-value)", fontsize=10)
    handles = [
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=COLORS[category],
            markeredgecolor="#18222E" if category != "no hit" else "none",
            markersize=7, label=category,
        )
        for category in ("strong hit", "weak hit", "no hit")
    ]
    axes[-1].legend(
        handles=handles, frameon=False, fontsize=8.5,
        loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0,
    )
    fig.suptitle(
        f"vRNP-{phenotype}: baseline-only cell-level likelihood-ratio tests",
        fontsize=15, y=0.995,
    )
    note = (
        f"No covariate correction; expected probability is the plate-specific reference baseline. "
        f"Adjustments use the {len(frame)} eligible {phenotype} tests."
    )
    if y_cap is not None:
        note += " Upward triangles exceed the displayed y-range."
    fig.text(0.5, 0.012, note, ha="center", fontsize=8.5, color="#555D67")
    fig.subplots_adjust(left=0.055, right=0.89, bottom=0.14, top=0.86, wspace=0.10)
    suffix = "threshold_zoom" if y_cap is not None else "full_range"
    fig.savefig(output / f"{phenotype}_baseline_only_adjustments_{suffix}.png", dpi=300)
    fig.savefig(output / f"{phenotype}_baseline_only_adjustments_{suffix}.svg")
    plt.close(fig)


def prepare_phenotype(phenotype: str) -> tuple[pd.DataFrame, str, pd.Series, pd.Series, pd.DataFrame, bool]:
    if phenotype == "entry":
        cells, _, _, _ = entrymod.load_prepared()
        cells["condition_key"] = cells.condition_label.astype(str).str.lower()
        baseline_allowed = boolean_series(cells.baseline_allowed)
        reference_mask = baseline_allowed
        control_mask = cells.condition_key.isin(entrymod.CONTROL_NAMES) & baseline_allowed
        corrected = pd.read_csv(
            BH_ROOT / "entry_model" / "cell_level_entry_gene_tests_unadjusted.csv"
        )
        return cells, "infected", control_mask, reference_mask, corrected, False
    if phenotype == "replication":
        cells = repmod.load_cells()
        reference_mask = cells.condition_key.isin(repmod.CONTROL_NAMES)
        corrected = pd.read_csv(
            BH_ROOT
            / "replication_model"
            / "cell_level_replication_gene_tests_unadjusted.csv"
        )
        return cells, "replicating_ever", reference_mask, reference_mask, corrected, True
    if phenotype == "export":
        cells = exportmod.load_cells()
        cells = cells.loc[~exportmod.summary_excluded(cells)].reset_index(drop=True)
        reference_mask = cells.condition_key.isin(exportmod.CONTROL_NAMES)
        corrected = pd.read_csv(
            BH_ROOT / "export_model" / "cell_level_export_gene_tests_unadjusted.csv"
        )
        return cells, "exporting_ever", reference_mask, reference_mask, corrected, True
    raise ValueError(phenotype)


def run_phenotype(phenotype: str) -> pd.DataFrame:
    cells, outcome, control_mask, reference_mask, corrected, np_fair_pairs = prepare_phenotype(phenotype)
    output = OUT / phenotype.capitalize()
    output.mkdir(parents=True, exist_ok=True)

    controls, control_audit = crossfit_controls(
        cells, outcome, control_mask, reference_mask
    )
    engine = entrymod.LogisticNormal(quadrature=11)
    tau, residuals = engine.fit_tau(controls)
    control_audit.merge(
        residuals, on=["plate", "well_id"], suffixes=("", "_fit")
    ).to_csv(output / f"{phenotype}_baseline_only_control_crossfit.csv", index=False)

    raw, pair_rows = test_family(
        cells, outcome, reference_mask, corrected, engine, tau, np_fair_pairs
    )
    raw.to_csv(output / f"{phenotype}_baseline_only_gene_tests.csv", index=False)
    if not pair_rows.empty:
        pair_rows.to_csv(output / f"{phenotype}_baseline_only_np_fair_pairs.csv", index=False)

    merged = raw.merge(
        corrected[
            ["condition_key", "display_log2_observed_expected", "p_asymptotic"]
        ].rename(
            columns={
                "display_log2_observed_expected": "corrected_effect",
                "p_asymptotic": "corrected_p_source",
            }
        ),
        on="condition_key",
        how="inner",
        validate="one_to_one",
    )
    merged = merged.rename(
        columns={
            "display_log2_observed_expected": "raw_effect",
            "p_asymptotic": "raw_p_source",
        }
    )
    add_adjustments(merged, "raw_p_source", "raw")
    add_adjustments(merged, "corrected_p_source", "corrected")

    transitions = []
    for method, title in METHODS:
        table = pd.crosstab(
            merged[f"raw_call_{method}"], merged[f"corrected_call_{method}"]
        )
        for raw_call in ORDER:
            for corrected_call in ORDER:
                transitions.append(
                    {
                        "phenotype": phenotype,
                        "adjustment": title,
                        "raw_call": raw_call,
                        "corrected_call": corrected_call,
                        "n_genes": int(table.get(corrected_call, {}).get(raw_call, 0))
                        if hasattr(table.get(corrected_call, {}), "get")
                        else 0,
                    }
                )
    pd.DataFrame(transitions).to_csv(
        output / f"{phenotype}_raw_vs_corrected_call_transitions.csv", index=False
    )
    merged.to_csv(output / f"{phenotype}_baseline_only_vs_corrected_full_table.csv", index=False)
    plot_adjustments(phenotype, merged, output, y_cap=None)
    plot_adjustments(phenotype, merged, output, y_cap=5.0)

    print(f"\n{phenotype}: tau={tau:.4f}, tests={len(merged)}")
    for method, title in METHODS:
        raw_counts = merged[f"raw_call_{method}"].value_counts()
        corrected_counts = merged[f"corrected_call_{method}"].value_counts()
        print(
            f"  {title}: raw strong/weak={raw_counts.get('strong hit', 0)}/"
            f"{raw_counts.get('weak hit', 0)}; corrected strong/weak="
            f"{corrected_counts.get('strong hit', 0)}/{corrected_counts.get('weak hit', 0)}"
        )
    return merged


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for phenotype in ("entry", "replication", "export"):
        frame = run_phenotype(phenotype)
        frame.insert(0, "phenotype", phenotype)
        all_rows.append(frame)
    pd.concat(all_rows, ignore_index=True).to_csv(
        OUT / "all_phenotypes_baseline_only_vs_corrected.csv", index=False
    )


if __name__ == "__main__":
    main()
