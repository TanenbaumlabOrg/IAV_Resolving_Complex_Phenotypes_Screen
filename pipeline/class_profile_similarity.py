"""Select the 25 largest class-usage shifts and order similar profiles."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist, squareform


PRODUCTION = Path(r".\artifacts")
BASE = PRODUCTION / "figure_5"
CONTEXT = BASE
DATA = CONTEXT / "tables/supplementary/Route_shift_exploration"
DATA.mkdir(parents=True, exist_ok=True)
STEM = "Figure5S_top25_NT_route_log2_heatmap_similarity_ordered"
CELLS = (
    BASE
    / "class_analysis/tables"
    / "curated6_success_cells_exportp075_oldroute1_removed.csv"
)
ROUTES = list(range(1, 7))
EXCLUDED = {"NT", "NP", "WT", "3XWT", "BAFA", "BAFA+NP", "BAFA+NT"}


def fractions(frame):
    return (
        frame["curated6_route_number"]
        .value_counts()
        .reindex(ROUTES, fill_value=0)
        .to_numpy(float)
        / len(frame)
    )


cells = pd.read_csv(CELLS)
cells["gene"] = cells["condition_label"].astype(str).str.upper()
nt_by_plate = {
    int(plate): fractions(frame)
    for plate, frame in cells.loc[cells["gene"].eq("NT")].groupby("unique_plate_index")
}

selection_rows = []
value_rows = []
for gene, frame in cells.loc[~cells["gene"].isin(EXCLUDED)].groupby("gene"):
    if len(frame) < 14:
        continue
    observed = fractions(frame)
    expected = sum(
        len(plate_cells) * nt_by_plate[int(plate)]
        for plate, plate_cells in frame.groupby("unique_plate_index")
    ) / len(frame)
    shift = observed - expected
    selection_rows.append(
        {
            "gene": gene,
            "n": len(frame),
            "redistributed_fraction": float(np.abs(shift).sum() / 2),
        }
    )
    with np.errstate(divide="ignore"):
        log2_fold_change = np.log2(observed / expected)
    for index, route in enumerate(ROUTES):
        value_rows.append(
            {
                "gene": gene,
                "route": route,
                "observed_fraction": observed[index],
                "expected_NT_fraction": expected[index],
                "shift": shift[index],
                "log2_fold_change": log2_fold_change[index],
                "zero_observed": observed[index] == 0,
                "display_log2_fold_change": np.clip(log2_fold_change[index], -2, 2),
            }
        )

selection = (
    pd.DataFrame(selection_rows)
    .sort_values(["redistributed_fraction", "gene"], ascending=[False, True])
    .head(25)
    .reset_index(drop=True)
)
selection["effect_rank"] = np.arange(1, len(selection) + 1)
values = pd.DataFrame(value_rows)
values = values.loc[values["gene"].isin(selection["gene"])].copy()
shifts = (
    values.pivot(index="gene", columns="route", values="shift")
    .reindex(index=selection["gene"], columns=ROUTES)
)
distance = pdist(shifts.to_numpy(), metric="cosine")
tree = linkage(distance, method="average", optimal_ordering=True)
order = shifts.index[leaves_list(tree)].tolist()
selection = selection.set_index("gene").loc[order].reset_index()
selection["display_order"] = np.arange(1, len(selection) + 1)

selection.to_csv(DATA / f"{STEM}_selection.csv", index=False)
values.to_csv(DATA / f"{STEM}_values.csv", index=False)
pd.DataFrame(
    1 - squareform(distance), index=shifts.index, columns=shifts.index
).to_csv(DATA / f"{STEM}_cosine_similarity.csv")
pd.DataFrame(
    tree, columns=["left", "right", "distance", "members"]
).to_csv(DATA / f"{STEM}_linkage.csv", index=False)
