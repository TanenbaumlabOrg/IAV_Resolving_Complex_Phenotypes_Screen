"""Analysis S2D: full state profiles of four selected correction examples.

Rows are individual replicate wells. State features are summarized per well and
expressed as plate-matched robust z-scores against the frozen 63-well seed
auxiliary reference. The aligned bar reports the proportional reduction in the
absolute infection effect after the locked correction model is applied.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle


mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})

ROOT = Path(r".")
SOURCE = (
    ROOT
    / "artifacts/figure_2/tables"
    / "Locked_Infection_Correction_Model/Reproduction"
)
FIG2 = ROOT / "artifacts" / "figure_2"
MEMBERSHIP = (
    FIG2 / "tables" / "Locked_Infection_Relationship_Pool"
    / "all_well_membership_flags.csv"
)
SELECTED_EFFECTS = (
    FIG2 / "tables" / "Figure2E_Locked_Model_Shifts"
    / "selected_replacement_wells.csv"
)
OUT_FIG = (
    FIG2 / "figures" / "supplementary" / "Locked_Infection_Correction"
)
OUT_METHOD = (
    FIG2 / "tables" / "supplementary" / "Locked_Infection_Correction"
)

SELECTED_WELLS = [
    ("THEMIS2", 5),
    ("CRKL", 1),
    ("MDM2", 8),
    ("MYH10", 8),
]

FEATURE_GROUPS = [
    ("Nuclear morphology", [
        ("nuclear_area", "Area"),
        ("nuclear_perimeter", "Perimeter"),
        ("nuclear_solidity", "Solidity"),
        ("nuclear_extent", "Extent"),
    ]),
    ("Local cell context", [
        ("nn_distance", "Nearest-neighbor\ndistance"),
        ("density_k10", "k10 density"),
        ("neighbors100", "Neighbors\nr = 100"),
        ("neighbors200", "Neighbors\nr = 200"),
        ("relative_crowding", "Relative\ncrowding"),
        ("gaussian20", "Gaussian\n20"),
        ("gaussian50", "Gaussian\n50"),
        ("gaussian100", "Gaussian\n100"),
        ("neighbor_fraction", "Neighbor\nfraction"),
    ]),
    ("Well-scale density", [
        ("well_count", "Well count"),
        ("occupancy", "Nuclear\noccupancy"),
    ]),
]
MODEL_FEATURES = [
    "nuclear_area", "nuclear_perimeter", "nuclear_solidity", "nuclear_extent",
    "nn_distance", "density_k10", "neighbors50", "neighbors100", "neighbors200",
    "relative_crowding", "gaussian20", "gaussian50", "gaussian100",
    "neighbor_fraction", "well_count", "occupancy",
]
DISPLAY_FEATURES = [item for _, group in FEATURE_GROUPS for item, _ in group]
FEATURE_LABELS = [label for _, group in FEATURE_GROUPS for _, label in group]


def robust_center_scale(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    if not np.isfinite(scale) or scale < 1e-9:
        scale = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
    if not np.isfinite(scale) or scale < 1e-9:
        scale = 1.0
    return center, scale


def load_profiles() -> pd.DataFrame:
    cells = pd.read_csv(SOURCE / "common_cells.csv.gz")
    membership = pd.read_csv(MEMBERSHIP)
    membership = membership[[
        "plate", "well_id", "condition_label", "baseline_allowed", "relationship_allowed"
    ]].drop_duplicates()
    cells = cells.merge(
        membership,
        on=["plate", "well_id", "condition_label"],
        how="left",
        validate="many_to_one",
    )
    cells["baseline_allowed"] = cells["baseline_allowed"].fillna(False).astype(bool)

    selected_mask = np.zeros(len(cells), dtype=bool)
    for condition_label, plate in SELECTED_WELLS:
        selected_mask |= cells["condition_label"].eq(condition_label) & cells["plate"].eq(plate)
    seed_mask = (
        cells["baseline_allowed"]
        & ~cells["condition_label"].str.lower().isin(["nt", "np"])
    )
    retain = (selected_mask | seed_mask).to_numpy(bool)
    retained = cells.loc[retain, ["plate", "well_id", "condition_label", "baseline_allowed"]].copy()

    with np.load(SOURCE / "feature_arrays.npz") as bank:
        mean_features = np.asarray(bank["draw0"][:, : len(MODEL_FEATURES)], dtype=float).copy()
        for draw in range(1, 5):
            mean_features += np.asarray(bank[f"draw{draw}"][:, : len(MODEL_FEATURES)], dtype=float)
        mean_features /= 5.0
    mean_features = mean_features[retain]
    if not np.isfinite(mean_features).all():
        raise RuntimeError("Feature bank contains non-finite values")
    for index, feature in enumerate(MODEL_FEATURES):
        retained[feature] = mean_features[:, index]

    well_profiles = (
        retained.groupby(["plate", "well_id", "condition_label"], as_index=False)[MODEL_FEATURES]
        .median()
    )
    membership_wells = retained[[
        "plate", "well_id", "condition_label", "baseline_allowed"
    ]].drop_duplicates()
    well_profiles = well_profiles.merge(
        membership_wells,
        on=["plate", "well_id", "condition_label"],
        how="left",
        validate="one_to_one",
    )
    seed_wells = (
        well_profiles["baseline_allowed"]
        & ~well_profiles["condition_label"].str.lower().isin(["nt", "np"])
    )
    if int(seed_wells.sum()) != 63:
        raise RuntimeError(f"Expected 63 seed auxiliary wells, found {int(seed_wells.sum())}")

    for feature in MODEL_FEATURES:
        z_column = feature + "_seed_robust_z"
        well_profiles[z_column] = np.nan
        for plate in sorted(well_profiles["plate"].unique()):
            reference = well_profiles.loc[seed_wells & well_profiles["plate"].eq(plate), feature]
            center, scale = robust_center_scale(reference.to_numpy(float))
            plate_rows = well_profiles["plate"].eq(plate)
            well_profiles.loc[plate_rows, z_column] = (
                well_profiles.loc[plate_rows, feature] - center
            ) / scale

    selected_rows = []
    for condition_label, plate in SELECTED_WELLS:
        match = well_profiles.loc[
            well_profiles["condition_label"].eq(condition_label)
            & well_profiles["plate"].eq(plate)
        ]
        if len(match) != 1:
            raise RuntimeError(
                f"Expected one {condition_label} well on plate {plate}, found {len(match)}"
            )
        selected_rows.append(match.iloc[0])
    selected = pd.DataFrame(selected_rows).reset_index(drop=True)

    effects = pd.read_csv(SELECTED_EFFECTS)
    effects = effects[[
        "plate", "well_id", "condition_label", "n_cells", "raw_log2_effect",
        "corrected_log2_effect", "shift_toward_zero",
    ]]
    selected = selected.merge(
        effects,
        on=["plate", "well_id", "condition_label"],
        how="left",
        validate="one_to_one",
    )
    selected["effect_size_reduction_fraction"] = (
        selected["raw_log2_effect"].abs() - selected["corrected_log2_effect"].abs()
    ) / selected["raw_log2_effect"].abs()
    selected["row_label"] = selected.apply(
        lambda row: f"{row.condition_label}  P{int(row.plate)}", axis=1
    )
    return selected


def group_spans() -> list[tuple[int, int, str]]:
    spans = []
    cursor = 0
    for label, group in FEATURE_GROUPS:
        spans.append((cursor, cursor + len(group) - 1, label))
        cursor += len(group)
    return spans


def plot(profile: pd.DataFrame) -> plt.Figure:
    z_columns = [feature + "_seed_robust_z" for feature in DISPLAY_FEATURES]
    matrix = profile[z_columns].to_numpy(float)
    n_rows, n_columns = matrix.shape

    fig = plt.figure(figsize=(15.2, 5.6), dpi=260)
    grid = fig.add_gridspec(1, 3, width_ratios=[13.0, 2.1, 0.38], wspace=0.26)
    ax = fig.add_subplot(grid[0, 0])
    bar_ax = fig.add_subplot(grid[0, 1], sharey=ax)
    color_ax = fig.add_subplot(grid[0, 2])

    image = ax.imshow(
        matrix,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6),
        aspect="auto",
        zorder=1,
    )
    for row in range(n_rows):
        for column in range(n_columns):
            ax.add_patch(Rectangle(
                (column - 0.5, row - 0.5), 1, 1,
                fill=False, edgecolor="white", linewidth=1.0, zorder=3,
            ))
            value = matrix[row, column]
            text_color = "white" if abs(value) >= 3.5 else "#111827"
            ax.text(
                column, row, f"{value:.1f}", ha="center", va="center",
                fontsize=6.4, color=text_color,
                fontweight="bold" if text_color == "white" else "normal", zorder=4,
            )

    ax.set_yticks(np.arange(n_rows), profile["row_label"])
    ax.set_xticks(np.arange(n_columns), FEATURE_LABELS)
    ax.tick_params(axis="x", length=0, labelsize=7.2, pad=6)
    ax.tick_params(axis="y", length=0, labelsize=10.0, pad=8)
    for label in ax.get_xticklabels():
        label.set_rotation(55)
        label.set_ha("right")
        label.set_rotation_mode("anchor")
    ax.spines[:].set_visible(False)

    for start, end, label in group_spans():
        ax.add_patch(Rectangle(
            (start - 0.5, -0.5), end - start + 1, n_rows,
            fill=False, edgecolor="#111827", linewidth=0.8, zorder=5,
        ))
        ax.text(
            (start + end) / 2, -0.86, label,
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            color="#111827", clip_on=False,
        )

    reductions = profile["effect_size_reduction_fraction"].to_numpy(float) * 100
    positions = np.arange(n_rows)
    bar_ax.barh(
        positions, reductions, height=0.56,
        color="#7896a8", edgecolor="#111827", linewidth=0.6,
    )
    bar_ax.set_xlim(0, 100)
    bar_ax.set_xticks([0, 50, 100])
    bar_ax.set_xlabel("Absolute effect-size\nreduction (%)", fontsize=8.1)
    bar_ax.tick_params(axis="x", labelsize=7.5)
    bar_ax.tick_params(axis="y", left=False, labelleft=False)
    bar_ax.grid(axis="x", color="#d1d5db", linewidth=0.6, alpha=0.7)
    bar_ax.spines[["top", "right", "left"]].set_visible(False)
    for row, value in enumerate(reductions):
        bar_ax.text(
            min(value + 3, 95), row, f"{value:.0f}%",
            ha="left" if value < 90 else "right", va="center",
            fontsize=7.6, color="#111827",
        )

    colorbar = fig.colorbar(image, cax=color_ax)
    colorbar.set_ticks([-6, -3, 0, 3, 6])
    colorbar.set_label("Shift versus plate-matched seed reference\n(robust z; color clipped at +/-6)", fontsize=8.0)
    colorbar.ax.tick_params(labelsize=7.5)

    fig.suptitle("Cell-state profiles of selected correction examples", fontsize=13.0, y=0.99)
    fig.text(
        0.055, 0.025,
        "Rows are individual replicate wells. Feature deviations are descriptive and do not partition the model correction among individual covariates.",
        ha="left", va="bottom", fontsize=8.0, color="#4b5563",
    )
    fig.subplots_adjust(left=0.10, right=0.95, top=0.82, bottom=0.34)
    return fig


def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_METHOD.mkdir(parents=True, exist_ok=True)
    profile = load_profiles()
    audit_columns = [
        "plate", "well_id", "condition_label", "row_label", "n_cells",
        "raw_log2_effect", "corrected_log2_effect", "shift_toward_zero",
        "effect_size_reduction_fraction",
    ]
    audit_columns += DISPLAY_FEATURES
    audit_columns += [feature + "_seed_robust_z" for feature in DISPLAY_FEATURES]
    profile[audit_columns].to_csv(
        OUT_METHOD / "Figure2S2D_selected_well_full_state_profiles.csv", index=False
    )
    fig = plot(profile)
    stem = OUT_FIG / "Figure2S2D_selected_well_full_state_profiles"
    fig.savefig(stem.with_suffix(".png"), dpi=400, facecolor="white", bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(profile[[
        "row_label", "well_id", "raw_log2_effect", "corrected_log2_effect",
        "effect_size_reduction_fraction",
    ]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
