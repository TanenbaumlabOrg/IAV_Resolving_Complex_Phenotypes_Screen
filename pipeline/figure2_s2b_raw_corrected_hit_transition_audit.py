"""Audit raw-to-corrected infection hit transitions for Supplementary Figure 2B."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(r".")
VOLCANO_SCRIPT = (
    ROOT / "artifacts" / "figure_4" / "pipeline"
    / "figure4_probability_ebayes_volcanoes_fair_control_pvalues.py"
)
WELL_TABLE = (
    ROOT / "artifacts" / "figure_2" / "tables"
    / "Fair_Control_Volcanoes" / "locked_model_infection_well_effects.csv"
)
CORRECTED_TABLE = (
    ROOT / "artifacts" / "figure_2" / "tables"
    / "Fair_Control_Volcanoes"
    / "Figure2_infection_probability_ebayes_volcano_fair_controls_table.csv"
)
OUT_DIR = (
    ROOT / "artifacts" / "figure_2" / "tables"
    / "supplementary" / "Locked_Infection_Correction"
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_ebayes_table(base) -> pd.DataFrame:
    well = pd.read_csv(WELL_TABLE)
    well["condition_label_lower"] = well["condition_label"].astype(str).str.lower()
    well = well.loc[
        ~well["condition_label_lower"].isin(base.EXCLUDE_LABELS)
        & well["n_cells"].ge(base.MIN_WELL_CELLS)
        & np.isfinite(well["raw_log2_effect"])
    ].copy()
    totals = well.groupby("condition_label", sort=False)["n_cells"].sum()
    well = well.loc[well["condition_label"].isin(totals[totals >= base.MIN_TOTAL_CELLS].index)].copy()

    spec = {
        "effect_well": "raw_log2_effect",
        "weight_well": "n_cells",
        "count_well": "n_cells",
        "success_well": "n_infected",
        "effect_score": "weighted_mean_log2fc",
        "control_labels": {"nt", "np", "wt", "3xwt"},
    }
    score = base.summarize_gene_table(well, spec)
    values, weights = base.build_replicate_matrix(score, well, spec)
    ebayes = base.run_pylimma(values, weights)
    result = score.merge(ebayes, on="condition_label", how="left")
    result["ebayes_category"] = base.assign_ebayes_category(result, spec["control_labels"])
    result["limma_n_replicates"] = values.notna().sum(axis=1).reindex(result["condition_label"]).to_numpy()
    return result


def normalized_category(value: str) -> str:
    if value == "robust_hit":
        return "robust"
    if value == "candidate_hit":
        return "candidate"
    return "non-hit"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fair = load_module("accepted_ebayes", VOLCANO_SCRIPT)
    base = fair.base
    raw = raw_ebayes_table(base)
    corrected = pd.read_csv(CORRECTED_TABLE)

    keep = [
        "condition_label", "condition_label_lower", "is_control", "n_wells", "n_plates",
        "total_cells", "weighted_mean_log2fc", "moderated_p", "moderated_q",
        "ebayes_category", "limma_n_replicates",
    ]
    merged = raw[keep].merge(
        corrected[keep],
        on="condition_label",
        how="outer",
        suffixes=("_raw", "_corrected"),
    )
    merged["raw_call"] = merged["ebayes_category_raw"].map(normalized_category)
    merged["corrected_call"] = merged["ebayes_category_corrected"].map(normalized_category)
    merged["transition"] = merged["raw_call"] + " -> " + merged["corrected_call"]
    controls = merged["is_control_raw"].fillna(merged["is_control_corrected"]).fillna(False).astype(bool)
    merged["transition_class"] = "unchanged"
    false_positive = {
        "robust -> candidate",
        "robust -> non-hit",
        "candidate -> non-hit",
    }
    revealed = {"non-hit -> candidate", "non-hit -> robust"}
    merged.loc[merged["transition"].isin(false_positive), "transition_class"] = "apparent_false_positive"
    merged.loc[merged["transition"].isin(revealed), "transition_class"] = "revealed_after_correction"
    merged.loc[merged["transition"].eq("candidate -> robust"), "transition_class"] = "strengthened_after_correction"
    merged.loc[controls, "transition_class"] = "control"
    merged = merged.sort_values(["transition_class", "transition", "condition_label"]).reset_index(drop=True)
    merged.to_csv(OUT_DIR / "Figure2S2B_raw_corrected_ebayes_hit_transitions.csv", index=False)

    screen = merged.loc[merged["transition_class"].ne("control")].copy()
    print("Transition counts (screen genes):")
    print(screen["transition"].value_counts().sort_index().to_string())
    print("\nRevealed after correction:")
    cols = [
        "condition_label", "transition", "weighted_mean_log2fc_raw", "moderated_p_raw",
        "weighted_mean_log2fc_corrected", "moderated_p_corrected",
    ]
    print(screen.loc[screen["transition_class"].eq("revealed_after_correction"), cols].to_string(index=False))
    print("\nStrengthened candidate to robust:")
    print(screen.loc[screen["transition_class"].eq("strengthened_after_correction"), cols].to_string(index=False))


if __name__ == "__main__":
    main()
