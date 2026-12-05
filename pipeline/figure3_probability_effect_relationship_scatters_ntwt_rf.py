from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(r".")
sys.path.insert(0, str(ROOT))
from downstream_exclusions import apply_downstream_exclusions  # noqa: E402

OUT_FIG = ROOT / "artifacts" / "figure_3" / "figures"
OUT_METHOD = ROOT / "artifacts" / "figure_3" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_METHOD.mkdir(parents=True, exist_ok=True)

INF_WELL = ROOT / "data" / "infection_probability_well_frame_rf_no_intensity_t1_t20_hit_scoring_well_level.csv"
INF_SCORE = ROOT / "data" / "infection_probability_well_frame_rf_no_intensity_t1_t20_hit_scoring.csv"
REP_NTWT_WELL_PRED = OUT_METHOD / "Figure3_replication_model_ntwt_vs_ntwt3xwt_well_residuals.csv"

CONTROL_COLORS = {
    "nt": "#2a9d8f",
    "np": "#d00000",
    "wt": "#577590",
    "3xwt": "#355070",
    "bafa": "#7f5539",
}
SCREEN_COLOR = "#6c757d"
MIN_KEEP = 30
MIN_REPLICATION_SUPPORTED_WELLS = 2
LABEL_ALWAYS = {"nt", "NP", "wt", "3xwt", "BafA", "RAN", "COPA", "COPB1", "COPG1", "SRSF3", "PGD", "PRKACG", "TNPO1", "RRAD", "IPO7"}

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})


def point_color(label: str) -> str:
    return CONTROL_COLORS.get(str(label).lower(), SCREEN_COLOR)


def weighted_mean(vals: pd.Series, weights: pd.Series) -> float:
    v = vals.to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float(np.nanmean(v))
    return float(np.average(v[ok], weights=w[ok]))


def sign_consistency(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.nan
    if np.all(values == 0):
        return 1.0
    ref = np.sign(np.average(values))
    if ref == 0:
        ref = np.sign(np.median(values))
    if ref == 0:
        return 1.0
    return float(np.mean(np.sign(values) == ref))


def summarize_well(well: pd.DataFrame, effect_col: str, weight_col: str, prefix: str) -> pd.DataFrame:
    rows = []
    for label, grp in well.groupby("condition_label", sort=False):
        vals = grp[effect_col].astype(float)
        weights = grp[weight_col].astype(float)
        rows.append({
            "condition_label": label,
            f"{prefix}_mean": float(vals.mean()),
            f"{prefix}_weighted_mean": weighted_mean(vals, weights),
            f"{prefix}_sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            f"{prefix}_span": float(vals.max() - vals.min()) if len(vals) else np.nan,
            f"{prefix}_n_wells": int(len(grp)),
            f"{prefix}_n_plates": int(grp["plate"].nunique()) if "plate" in grp else np.nan,
            f"{prefix}_total_n": int(weights.sum()),
        })
    return pd.DataFrame(rows)


def load_infection() -> tuple[pd.DataFrame, pd.DataFrame]:
    inf_well = apply_downstream_exclusions(pd.read_csv(INF_WELL))
    inf_score = apply_downstream_exclusions(pd.read_csv(INF_SCORE))
    raw = summarize_well(inf_well, "raw_log2fc_vs_entry_pruned_pool", "n_cells", "raw_infection")
    corr = pd.DataFrame({
        "condition_label": inf_score["condition_label"],
        "corrected_infection_mean": inf_score["mean_log2_actual_over_expected"],
        "corrected_infection_weighted_mean": inf_score["weighted_mean_log2_actual_over_expected"],
        "corrected_infection_sd": inf_score["sd_log2_actual_over_expected"],
        "corrected_infection_n_wells": inf_score["n_wells"],
        "corrected_infection_n_plates": inf_score["n_plates"],
        "corrected_infection_total_n": inf_score["total_cells"],
        "infection_category": inf_score["category"],
        "infection_hit_score": inf_score["hit_score"],
    })
    return raw, corr


def score_replication_ntwt(well: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Exactly mirrors the current minobs31 support strategy, but starts from NT+WT-only RF expected fractions.
    original_genes = set(well["condition_label"].astype(str))
    kept = well.loc[well["n_infected"] > MIN_KEEP].copy()
    kept_genes = set(kept["condition_label"].astype(str))
    dropped = (
        well.groupby("condition_label", as_index=False)
        .agg(n_original_wells=("condition_label", "size"), max_observations=("n_infected", "max"), total_observations=("n_infected", "sum"))
    )
    dropped = dropped.loc[~dropped["condition_label"].isin(kept_genes)].copy()
    dropped["phenotype"] = "replication_probability_ntwt_rf"
    dropped["reason"] = f"all wells had n_infected <= {MIN_KEEP}"

    control_labels = {"nt", "wt"}
    kept["is_control_pool"] = kept["condition_label_lower"].isin(control_labels)
    controls = kept.loc[kept["is_control_pool"]].copy()
    control_well_sd = float(controls["log2fc_observed_over_expected"].std(ddof=1))

    rows = []
    for condition, g in kept.groupby("condition_label", sort=False):
        vals = g["log2fc_observed_over_expected"].to_numpy(dtype=float)
        weights = g["n_infected"].to_numpy(dtype=float)
        weighted = float(np.average(vals, weights=weights)) if weights.sum() > 0 else float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        span = float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 0.0
        sc = sign_consistency(vals)
        z = abs(weighted) / control_well_sd if control_well_sd > 0 else np.nan
        support = min(1.0, g["n_infected"].sum() / 500.0) * min(1.0, len(g) / 2.0)
        consistency = 0.5 * sc + 0.5 * (1.0 / (1.0 + sd + 0.5 * span))
        label_lower = str(g["condition_label_lower"].iloc[0]).lower()
        if label_lower in control_labels:
            category = "controls"
        elif abs(weighted) >= 0.45 and z >= 3.5 and sc >= 0.80 and len(g) >= 2 and g["plate"].nunique() >= 2 and g["n_infected"].sum() >= 150:
            category = "robust_hit"
        elif abs(weighted) >= 0.18 and z >= 1.5 and sc >= 0.65 and len(g) >= 2 and g["n_infected"].sum() >= 60:
            category = "candidate_hit"
        elif abs(weighted) <= 0.12 and z <= 1.2 and sd <= 0.16 and span <= 0.35:
            category = "non_hit_like"
        else:
            category = "ambiguous"
        rows.append({
            "condition_label": condition,
            "condition_label_lower": label_lower,
            "n_wells": int(len(g)),
            "n_plates": int(g["plate"].nunique()),
            "total_infected": int(g["n_infected"].sum()),
            "mean_log2fc": float(np.mean(vals)),
            "weighted_mean_log2fc": weighted,
            "sd_log2fc": sd,
            "span_log2fc": span,
            "sign_consistency": sc,
            "z_vs_control_sd": z,
            "support_weight": support,
            "consistency_weight": consistency,
            "hit_score": 1.5 * abs(weighted) * z * support * consistency,
            "category": category,
        })
    gene = pd.DataFrame(rows).sort_values(["weighted_mean_log2fc", "condition_label"]).reset_index(drop=True)
    kept = kept.merge(gene[["condition_label", "category", "hit_score"]], on="condition_label", how="left")
    if original_genes - kept_genes:
        print("Dropped replication genes:", ", ".join(sorted(original_genes - kept_genes)))
    return kept, gene, dropped


def load_replication_ntwt() -> tuple[pd.DataFrame, pd.DataFrame]:
    all_well = apply_downstream_exclusions(pd.read_csv(REP_NTWT_WELL_PRED))
    rep_well = all_well.loc[all_well["model_name"].eq("nt_wt_only")].copy()
    # Keep only the same fields/semantics needed downstream.
    rep_well.to_csv(OUT_METHOD / "Figure3_probability_relationship_replication_ntwt_rf_well_level_unfiltered.csv", index=False)
    rep_well_kept, rep_score, dropped = score_replication_ntwt(rep_well)
    rep_well_kept.to_csv(OUT_METHOD / "Figure3_probability_relationship_replication_ntwt_rf_well_level_minobs31.csv", index=False)
    rep_score.to_csv(OUT_METHOD / "Figure3_probability_relationship_replication_ntwt_rf_gene_summary_minobs31.csv", index=False)
    dropped.to_csv(OUT_METHOD / "Figure3_probability_relationship_replication_ntwt_rf_dropped_minobs31.csv", index=False)

    nt_base = rep_well_kept.loc[rep_well_kept["condition_label_lower"].eq("nt")].groupby("plate", as_index=False).agg(
        nt_infected=("n_infected", "sum"), nt_replicating=("n_replicating", "sum")
    )
    nt_base["nt_baseline"] = nt_base["nt_replicating"] / nt_base["nt_infected"]
    raw_well = rep_well_kept.merge(nt_base[["plate", "nt_baseline"]], on="plate", how="left")
    raw_well["observed_smoothed"] = (raw_well["n_replicating"] + 0.5) / (raw_well["n_infected"] + 1.0)
    raw_well["baseline_smoothed"] = (raw_well["nt_baseline"] * raw_well["n_infected"] + 0.5) / (raw_well["n_infected"] + 1.0)
    raw_well["raw_replication_log2fc"] = np.log2(raw_well["observed_smoothed"] / raw_well["baseline_smoothed"])
    raw_well.to_csv(OUT_METHOD / "Figure3_probability_relationship_raw_replication_ntwt_rf_well_level.csv", index=False)
    raw = summarize_well(raw_well, "raw_replication_log2fc", "n_infected", "raw_replication")

    corr = pd.DataFrame({
        "condition_label": rep_score["condition_label"],
        "corrected_replication_mean": rep_score["mean_log2fc"],
        "corrected_replication_weighted_mean": rep_score["weighted_mean_log2fc"],
        "corrected_replication_sd": rep_score["sd_log2fc"],
        "corrected_replication_n_wells": rep_score["n_wells"],
        "corrected_replication_n_plates": rep_score["n_plates"],
        "corrected_replication_total_n": rep_score["total_infected"],
        "replication_category": rep_score["category"],
        "replication_hit_score": rep_score["hit_score"],
    })
    return raw, corr


def build_table() -> pd.DataFrame:
    inf_raw, inf_corr = load_infection()
    rep_raw, rep_corr = load_replication_ntwt()
    df = inf_raw.merge(rep_raw, on="condition_label", how="inner")
    df = df.merge(inf_corr, on="condition_label", how="left")
    df = df.merge(rep_corr, on="condition_label", how="left")
    df["condition_label_lower"] = df["condition_label"].astype(str).str.lower()
    df["is_control"] = df["condition_label_lower"].isin(CONTROL_COLORS)
    unfiltered = df.copy()
    excluded = unfiltered.loc[unfiltered["corrected_replication_n_wells"].fillna(0) < MIN_REPLICATION_SUPPORTED_WELLS].copy()
    df = unfiltered.loc[unfiltered["corrected_replication_n_wells"].fillna(0) >= MIN_REPLICATION_SUPPORTED_WELLS].copy()
    unfiltered.to_csv(OUT_METHOD / "Figure3_probability_effect_relationships_ntwt_rf_unfiltered.csv", index=False)
    excluded.to_csv(OUT_METHOD / "Figure3_probability_effect_relationships_ntwt_rf_excluded_lt2_replication_replicates.csv", index=False)
    df.to_csv(OUT_METHOD / "Figure3_probability_effect_relationships_ntwt_rf.csv", index=False)
    return df


def legend_handles(include_clip_x: bool = False, include_clip_y: bool = False) -> list[Line2D]:
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SCREEN_COLOR, markeredgecolor="white", markersize=7, label="screen genes"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CONTROL_COLORS["nt"], markeredgecolor="black", markersize=7, label="nt"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CONTROL_COLORS["np"], markeredgecolor="black", markersize=7, label="NP"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CONTROL_COLORS["wt"], markeredgecolor="black", markersize=7, label="wt"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CONTROL_COLORS["3xwt"], markeredgecolor="black", markersize=7, label="3xWT"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CONTROL_COLORS["bafa"], markeredgecolor="black", markersize=7, label="BafA"),
    ]
    if include_clip_x:
        handles.append(Line2D([0], [0], marker="<", color="none", markerfacecolor="#d00000", markeredgecolor="black", markersize=7, label="x clipped"))
    if include_clip_y:
        handles.append(Line2D([0], [0], marker="v", color="none", markerfacecolor="#d00000", markeredgecolor="black", markersize=7, label="y clipped"))
    return handles


def plot_relationship(df: pd.DataFrame, x_col: str, y_col: str, x_label: str, y_label: str, title: str, stem: str, x_clip: float | None = None, y_clip: float | None = None) -> None:
    plot_df = df[np.isfinite(df[x_col]) & np.isfinite(df[y_col])].copy()
    x = plot_df[x_col].to_numpy(dtype=float)
    y = plot_df[y_col].to_numpy(dtype=float)
    pearson = float(pd.Series(x).corr(pd.Series(y), method="pearson"))
    spearman = float(pd.Series(x).corr(pd.Series(y), method="spearman"))

    fig, ax = plt.subplots(figsize=(7.25, 6.2), dpi=260)
    for _, row in plot_df.iterrows():
        xv = float(row[x_col]); yv = float(row[y_col])
        x_clipped = x_clip is not None and xv < x_clip
        y_clipped = y_clip is not None and yv < y_clip
        marker = "D" if (x_clipped and y_clipped) else ("<" if x_clipped else ("v" if y_clipped else "o"))
        ax.scatter(
            max(xv, x_clip) if x_clip is not None else xv,
            max(yv, y_clip) if y_clip is not None else yv,
            s=62 if row["is_control"] else 38,
            marker=marker,
            color=point_color(row["condition_label"]),
            edgecolor="black" if row["is_control"] else "white",
            linewidth=0.75 if row["is_control"] else 0.35,
            alpha=0.95 if row["is_control"] else 0.76,
            zorder=5 if row["is_control"] else 3,
            clip_on=False,
        )

    fit = np.isfinite(x) & np.isfinite(y)
    if x_clip is not None:
        fit &= x >= x_clip
    if y_clip is not None:
        fit &= y >= y_clip
    if fit.sum() > 2:
        slope, intercept = np.polyfit(x[fit], y[fit], 1)
        xmin = x_clip if x_clip is not None else np.nanmin(x)
        xmax = np.nanmax(np.maximum(x, x_clip)) if x_clip is not None else np.nanmax(x)
        xline = np.linspace(xmin, xmax, 200)
        ax.plot(xline, slope * xline + intercept, color="#343a40", linewidth=1.5, alpha=0.78, zorder=2)

    ax.axhline(0, color="black", linewidth=1.0, alpha=0.55, zorder=1)
    ax.axvline(0, color="black", linewidth=1.0, alpha=0.55, zorder=1)
    if x_clip is not None:
        ax.axvline(x_clip, color="#d00000", linestyle="--", linewidth=1.0, alpha=0.65)
        ax.set_xlim(left=x_clip - 0.08)
    if y_clip is not None:
        ax.axhline(y_clip, color="#d00000", linestyle="--", linewidth=1.0, alpha=0.65)
        ax.set_ylim(bottom=y_clip - 0.08)

    score = np.hypot(plot_df[x_col].to_numpy(dtype=float), plot_df[y_col].to_numpy(dtype=float))
    label_set = set(plot_df.loc[plot_df["is_control"], "condition_label"])
    label_set.update(plot_df.iloc[np.argsort(score)[-10:]]["condition_label"])
    label_set.update([g for g in LABEL_ALWAYS if g in set(plot_df["condition_label"])])
    for _, row in plot_df[plot_df["condition_label"].isin(label_set)].iterrows():
        xv = float(row[x_col]); yv = float(row[y_col])
        xp = max(xv, x_clip) if x_clip is not None else xv
        yp = max(yv, y_clip) if y_clip is not None else yv
        ax.annotate(row["condition_label"], (xp, yp), xytext=(4, 4), textcoords="offset points", fontsize=7.0, color=point_color(row["condition_label"]), zorder=10)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.text(0.03, 0.97, f"n = {len(plot_df)} genes\nPearson r = {pearson:.2f}\nSpearman rho = {spearman:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=9, bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#ced4da", "alpha": 0.92})
    ax.legend(handles=legend_handles(x_clip is not None, y_clip is not None), loc="lower right", frameon=False, fontsize=8)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(OUT_FIG / f"{stem}.png", dpi=320, bbox_inches="tight")
    fig.savefig(OUT_FIG / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = build_table()
    plot_relationship(
        df,
        "raw_infection_mean",
        "raw_replication_mean",
        "Raw infection probability effect\nmean log2(observed / plate reference)",
        "Raw replication probability effect\nmean log2(observed / plate NT baseline)",
        "Raw Infection vs Raw Replication Probability",
        "Figure3_raw_infection_vs_raw_replication_probability_effects_ntwt_rf",
        x_clip=-3.0,
        y_clip=-3.0,
    )
    plot_relationship(
        df,
        "raw_infection_mean",
        "corrected_replication_mean",
        "Raw infection probability effect\nmean log2(observed / plate reference)",
        "Corrected replication probability effect\nmean log2(observed / expected; NT+WT RF)",
        "Raw Infection vs Corrected Replication Probability",
        "Figure3_raw_infection_vs_corrected_replication_probability_effects_ntwt_rf",
        x_clip=-3.0,
    )
    plot_relationship(
        df,
        "corrected_infection_mean",
        "corrected_replication_mean",
        "Corrected infection probability effect\nmean log2(observed / expected)",
        "Corrected replication probability effect\nmean log2(observed / expected; NT+WT RF)",
        "Corrected Infection vs Corrected Replication Probability",
        "Figure3_corrected_infection_vs_corrected_replication_probability_effects_ntwt_rf",
    )
    print(f"Plotted {len(df)} genes using NT+WT-only RF replication correction")
    print(df[["condition_label", "raw_infection_mean", "raw_replication_mean", "corrected_infection_mean", "corrected_replication_mean", "corrected_replication_n_wells"]].sort_values("corrected_replication_mean").head(12).to_string(index=False))


if __name__ == "__main__":
    main()
