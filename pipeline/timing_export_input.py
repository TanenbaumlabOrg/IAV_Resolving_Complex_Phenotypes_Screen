"""Build the all-gene export timing input with a buffered replication-load covariate.

The established export timing table is retained unchanged. This script creates a
separate copy whose ``log2_load`` is derived from the single buffered maximum
``feature43_max_pre9_repminus2`` in the replication timing table. Cell IDs are
required to match one-to-one before any output is written.
"""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(r".")
EXPORT_INPUT = ROOT / "data/export_probability_core_covariates_all_genes_selected_cells_updated.csv"
REPLICATION_INPUT = ROOT / (
    "artifacts/figure_3/tables/"
    "Figure3_replication_model_ntwt_vs_ntwt3xwt_cell_predictions.csv"
)
OUTPUT = ROOT / "data/export_probability_core_covariates_all_genes_selected_cells_buffered_load.csv"


def main() -> None:
    export = pd.read_csv(EXPORT_INPUT)
    buffered = pd.read_csv(
        REPLICATION_INPUT,
        usecols=["unique_cell_label_all", "feature43_max_pre9_repminus2"],
    ).drop_duplicates("unique_cell_label_all")
    buffered = buffered.rename(columns={"unique_cell_label_all": "cell_id"})

    if buffered.cell_id.duplicated().any():
        raise ValueError("Buffered load table has duplicate cell IDs.")
    merged = export.drop(columns=["log2_load"]).merge(
        buffered, on="cell_id", how="left", validate="one_to_one"
    )
    if merged.feature43_max_pre9_repminus2.isna().any():
        missing = int(merged.feature43_max_pre9_repminus2.isna().sum())
        raise ValueError(f"{missing} export timing cells lack a buffered load value.")

    merged["log2_load"] = np.log2(
        pd.to_numeric(merged.feature43_max_pre9_repminus2, errors="raise").clip(lower=1)
    )
    merged.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(merged)} cells to {OUTPUT}")


if __name__ == "__main__":
    main()
