"""Render the rotated class-usage heatmap without an inferential annotation."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


PRODUCTION = Path(r".\artifacts")
BASE = PRODUCTION / "figure_5"
CONTEXT = BASE
DATA = CONTEXT / "tables/supplementary/Route_shift_exploration"
OUT = CONTEXT / "figures/supplementary"
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = "Figure5S_top25_NT_route_log2_heatmap_similarity_ordered"
STEM = "Figure5S_top25_NT_route_log2_heatmap_rotated"
ROUTES = list(range(1, 7))

selection = pd.read_csv(DATA / f"{SOURCE}_selection.csv").sort_values("display_order")
values = pd.read_csv(DATA / f"{SOURCE}_values.csv")
order = selection["gene"].tolist()
selection.to_csv(DATA / f"{STEM}_selection.csv", index=False)

matrix = (
    values.pivot(index="gene", columns="route", values="display_log2_fold_change")
    .reindex(index=order, columns=ROUTES)
)
zeros = (
    values.pivot(index="gene", columns="route", values="zero_observed")
    .reindex(index=order, columns=ROUTES)
    .astype(bool)
)

plt.rcParams.update(
    {"font.family": "Arial", "font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42}
)
cmap = LinearSegmentedColormap.from_list(
    "blue_white_red", ["#2166ac", "#ffffff", "#b2182b"]
)
norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
n_genes = len(selection)

fig = plt.figure(figsize=(15.2, 5.8), facecolor="white")
ax = fig.add_axes([0.055, 0.39, 0.86, 0.40])
image = ax.imshow(
    matrix.to_numpy().T,
    cmap=cmap,
    norm=norm,
    aspect="auto",
    interpolation="nearest",
)
for route_index, gene_index in np.argwhere(zeros.to_numpy().T):
    ax.text(gene_index, route_index, "0", ha="center", va="center", fontsize=8, color="white")

ax.set_xticks(range(n_genes), labels=order, rotation=90)
ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False, length=0, pad=5)
ax.set_yticks(range(6), labels=[f"Class {route}" for route in ROUTES])
ax.yaxis.tick_right()
ax.tick_params(axis="y", left=False, right=True, labelleft=False, labelright=True, length=0, pad=8)
ax.set_xticks(np.arange(-0.5, n_genes, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=0.8)
ax.tick_params(which="minor", length=0)
for spine in ax.spines.values():
    spine.set_linewidth(0.7)
    spine.set_color("#687483")

annotation = fig.add_axes([0.055, 0.29, 0.86, 0.055])
annotation.set_xlim(-0.5, n_genes - 0.5)
annotation.set_ylim(0.5, -0.5)
annotation.set_xticks([])
annotation.set_yticks([0], labels=["n cells"])
annotation.yaxis.tick_right()
annotation.tick_params(axis="y", left=False, right=True, labelleft=False, labelright=True, length=0, pad=8)
annotation.set_xticks(np.arange(-0.5, n_genes, 1), minor=True)
annotation.grid(which="minor", color="#d9dee5", linewidth=0.65)
annotation.tick_params(which="minor", length=0)
for spine in annotation.spines.values():
    spine.set_linewidth(0.7)
    spine.set_color("#687483")
for gene_index, row in enumerate(selection.itertuples()):
    annotation.text(gene_index, 0, str(int(row.n)), ha="center", va="center", fontsize=8.2, color="#394657")

cax = fig.add_axes([0.22, 0.145, 0.54, 0.025])
colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")
colorbar.set_ticks([-2, -1, 0, 1, 2], labels=[r"$\leq -2$", "-1", "0", "+1", r"$\geq +2$"])
colorbar.ax.tick_params(labelsize=9, length=3)
colorbar.set_label(
    "log2(observed / plate-matched siControl class use)   (+1 = twice; -1 = half)",
    fontsize=9.5,
    labelpad=6,
)
colorbar.outline.set_linewidth(0.6)

fig.suptitle("Class-use changes relative to siControl", fontsize=16, y=0.985)
fig.text(
    0.485,
    0.925,
    "Top 25 total class redistributions; similar profiles are adjacent; n >= 14 retained successful cells.",
    ha="center",
    fontsize=9.5,
    color="#596875",
)
fig.text(
    0.055,
    0.035,
    "0 marks an unobserved class. Colors saturate at +/-2; no pseudocounts were added.",
    fontsize=8.3,
    color="#596875",
)

for extension in ("png", "svg", "pdf"):
    fig.savefig(OUT / f"{STEM}.{extension}", dpi=300, facecolor="white")
plt.close(fig)
