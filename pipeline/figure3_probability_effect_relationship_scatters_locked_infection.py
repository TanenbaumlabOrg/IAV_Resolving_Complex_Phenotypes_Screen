"""Regenerate Figure 3 probability-effect scatters with the locked infection model.

The accepted NT+WT-only random-forest replication correction, replication
eligibility rule, gene aggregation, and plotting style are imported from the
final Figure 3 generator. Only the infection input is replaced:

* raw infection effects use the fixed seed-pool plate baseline; and
* corrected infection effects use the locked five-draw L2-logistic model.

This separation avoids silently changing the replication analysis while the
infection-correction strategy is being revised.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(r".")
ACCEPTED_SCRIPT = (
    ROOT / "artifacts" / "figure_3" / "pipeline"
    / "figure3_probability_effect_relationship_scatters_ntwt_rf.py"
)
LOCKED_INFECTION_WELLS = (
    ROOT / "artifacts" / "figure_2" / "tables"
    / "Fair_Control_Volcanoes" / "locked_model_infection_well_effects.csv"
)
REPLICATION_WELLS = (
    ROOT / "artifacts" / "figure_3" / "tables"
    / "Figure3_replication_model_ntwt_vs_ntwt3xwt_well_residuals.csv"
)
SCRIPT_PATH = Path(__file__).resolve()
if "final" in SCRIPT_PATH.parts:
    OUTPUT_ROOT = ROOT / "artifacts" / "final" / "figure_3"
else:
    OUTPUT_ROOT = ROOT / "artifacts" / "figure_3"
OUT_FIG = OUTPUT_ROOT / "figures"
OUT_METHOD = OUTPUT_ROOT / "tables"


def load_accepted_module():
    spec = importlib.util.spec_from_file_location("figure3_accepted_scatter", ACCEPTED_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load accepted Figure 3 generator: {ACCEPTED_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def locked_infection_summaries(accepted) -> tuple[pd.DataFrame, pd.DataFrame]:
    wells = accepted.apply_downstream_exclusions(pd.read_csv(LOCKED_INFECTION_WELLS))
    if "excluded_from_summary" in wells:
        excluded = wells["excluded_from_summary"].astype(str).str.lower().eq("true")
        wells = wells.loc[~excluded].copy()

    raw = accepted.summarize_well(wells, "raw_log2_effect", "n_cells", "raw_infection")
    corrected = accepted.summarize_well(
        wells,
        "log2_actual_over_expected",
        "n_cells",
        "corrected_infection",
    )
    # Compatibility fields for the accepted merge table; neither is plotted.
    corrected["infection_category"] = "not_used_for_relationship_plot"
    corrected["infection_hit_score"] = np.nan
    return raw, corrected


def main() -> None:
    accepted = load_accepted_module()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_METHOD.mkdir(parents=True, exist_ok=True)

    # Redirect all generated audit tables and figures to versioned Analysis paths.
    accepted.OUT_FIG = OUT_FIG
    accepted.OUT_METHOD = OUT_METHOD
    accepted.REP_NTWT_WELL_PRED = REPLICATION_WELLS
    accepted.load_infection = lambda: locked_infection_summaries(accepted)

    data = accepted.build_table()
    accepted.plot_relationship(
        data,
        "raw_infection_mean",
        "raw_replication_mean",
        "Raw infection probability effect\nmean log2(observed / fixed plate baseline)",
        "Raw replication probability effect\nmean log2(observed / plate NT baseline)",
        "Raw Infection vs Raw Replication Probability",
        "Figure3_raw_infection_vs_raw_replication_probability_effects_current",
        x_clip=-3.0,
        y_clip=-3.0,
    )
    accepted.plot_relationship(
        data,
        "corrected_infection_mean",
        "corrected_replication_mean",
        "Corrected infection probability effect\nmean log2(observed / expected; locked logistic model)",
        "Corrected replication probability effect\nmean log2(observed / expected; NT+WT RF)",
        "Corrected Infection vs Corrected Replication Probability",
        "Figure3_corrected_infection_vs_corrected_replication_probability_effects_current",
    )
    data.to_csv(OUT_METHOD / "Figure3_probability_effect_relationships_updated_current.csv", index=False)
    print(f"Plotted {len(data)} genes after requiring at least two replication-supported wells.")


if __name__ == "__main__":
    main()
