"""Final corrected-dynamics weighted-Manhattan kinetic inference.

This changes only the number of empirical null draws from 5,000 to 30,000
and restricts computation to Manhattan energy. The frozen 9,950-cell cohort,
covariate-corrected timing coordinates, pooled-NT reference, control-derived
median/IQR scaling, one-third entry contribution, unrestricted sampling with
replacement, seed logic, eligibility, and BH family remain unchanged.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(r".")
CODE = ROOT / "pipeline"
SOURCE = CODE / "kinetic_pooled_engine.py"
OUT = ROOT / (
    "artifacts/figure_5/tables/supplementary/"
    "Complete9950_corrected_manhattan_entry1over3_boot30000"
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    analysis = load_module("corrected_weighted_metric_engine_boot30000", SOURCE)
    analysis.OUT = OUT
    analysis.METRICS = {"manhattan_energy": "cityblock"}
    analysis.N_DRAWS = 30_000
    analysis.main()

    aliases = {
        "perturbation_four_metric_results_boot5000.csv":
            "kinetic_manhattan_perturbation_results_boot30000.csv",
        "perturbation_four_metric_summary.csv":
            "kinetic_manhattan_perturbation_summary_boot30000.csv",
    }
    for source_name, target_name in aliases.items():
        shutil.copy2(OUT / source_name, OUT / target_name)

    results = pd.read_csv(
        OUT / aliases["perturbation_four_metric_results_boot5000.csv"]
    )
    family_mask = results.in_gene_bh_family.astype(str).str.lower().eq("true")
    family = results.loc[family_mask].copy()
    family.loc[family.q_bh_within_metric.lt(0.05)].to_csv(
        OUT / "kinetic_manhattan_bh_hits.csv", index=False
    )

    specification_path = OUT / "analysis_specification.json"
    specification = json.loads(specification_path.read_text(encoding="utf-8"))
    specification.update({
        "status": "final corrected-dynamics pooled-NT Manhattan kinetic inference",
        "coordinate_representation": "covariate-corrected",
        "primary_cohort_exclusion": (
            "frozen list of 97 manually reviewed unreliable trajectories; newly "
            "predicted seventh-class assignments remain included"
        ),
        "comparison_invariant": (
            "All choices match the 5,000-draw corrected analysis except that the "
            "empirical null uses 30,000 draws and only Manhattan is computed."
        ),
    })
    specification_path.write_text(
        json.dumps(specification, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
