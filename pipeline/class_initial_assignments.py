from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

ROOT = Path(r".")
OUT_DIR = ROOT / "intermediate/kinetic_classes" / "Kinetic_Only"
INPUT_CSV = OUT_DIR / "kinetic_only_success_cells_input.csv"

ROUTE_MAP = {
    6: "early_compact_regular",
    3: "early_regular_slower_export",
    0: "early_slow_rep_fast_export",
    1: "fast_rep_regular_export",
    2: "slow_export",
    4: "mid_late_slow_rep",
    5: "late_fastish_progression",
}
ROUTE_ORDER = [
    "early_compact_regular",
    "early_regular_slower_export",
    "early_slow_rep_fast_export",
    "fast_rep_regular_export",
    "slow_export",
    "mid_late_slow_rep",
    "late_fastish_progression",
]
ROUTE_NAMES = {
    "early_compact_regular": "Early compact regular",
    "early_regular_slower_export": "Early regular slower-export",
    "early_slow_rep_fast_export": "Early slow-rep fast-export",
    "fast_rep_regular_export": "Fast-rep regular-export",
    "slow_export": "Slow-export",
    "mid_late_slow_rep": "Mid/late slow-rep",
    "late_fastish_progression": "Late fast-ish progression",
}
ROUTE_DEFINITIONS = {
    "early_compact_regular": "early infection, regular replication, faster export",
    "early_regular_slower_export": "early infection, regular replication, slower export",
    "early_slow_rep_fast_export": "early infection, delayed replication, rapid export",
    "fast_rep_regular_export": "rapid replication after infection, regular export",
    "slow_export": "regular replication, delayed export/output phase",
    "mid_late_slow_rep": "mid/late infection with delayed replication",
    "late_fastish_progression": "late infection, fast-ish downstream progression",
}
ROUTE_COLORS = {
    "early_compact_regular": "#3b6ea8",
    "early_regular_slower_export": "#60a5b8",
    "early_slow_rep_fast_export": "#d99a2b",
    "fast_rep_regular_export": "#5aa469",
    "slow_export": "#7b5ea7",
    "mid_late_slow_rep": "#b56576",
    "late_fastish_progression": "#c85a54",
}
CONTROL_LABELS = {"nt", "np", "wt", "3xwt"}
START = (0.50, 0.945)
EARLY_HUB = (0.50, 0.79)
END = (0.50, 0.075)


def cubic_path(points):
    return MplPath(points, [MplPath.MOVETO] + [MplPath.CURVE4] * (len(points) - 1))


def sample_cubic(p0, p1, p2, p3, n=90):
    t = np.linspace(0, 1, n)
    one = 1 - t
    return (
        one[:, None] ** 3 * np.asarray(p0)
        + 3 * one[:, None] ** 2 * t[:, None] * np.asarray(p1)
        + 3 * one[:, None] * t[:, None] ** 2 * np.asarray(p2)
        + t[:, None] ** 3 * np.asarray(p3)
    )


def sample_path(points):
    pieces = []
    for i in range(0, len(points) - 1, 3):
        seg = sample_cubic(points[i], points[i + 1], points[i + 2], points[i + 3])
        if pieces:
            seg = seg[1:]
        pieces.append(seg)
    return np.vstack(pieces)


def visual_lw(frac, min_lw=0.75, max_extra=31.0):
    return min_lw + max_extra * (max(float(frac), 0.0) ** 1.28)


def route_paths():
    return {
        "trunk": [START, (0.49, 0.90), (0.50, 0.84), EARLY_HUB],
        "early_compact_regular": [EARLY_HUB, (0.43, 0.70), (0.36, 0.56), (0.39, 0.39), (0.41, 0.25), (0.45, 0.14), END],
        "early_regular_slower_export": [EARLY_HUB, (0.57, 0.70), (0.65, 0.55), (0.64, 0.39), (0.63, 0.25), (0.56, 0.14), END],
        "early_slow_rep_fast_export": [EARLY_HUB, (0.49, 0.68), (0.45, 0.52), (0.46, 0.36), (0.46, 0.23), (0.48, 0.13), END],
        "fast_rep_regular_export": [EARLY_HUB, (0.36, 0.74), (0.20, 0.61), (0.18, 0.43), (0.17, 0.27), (0.31, 0.13), END],
        "slow_export": [EARLY_HUB, (0.65, 0.74), (0.82, 0.61), (0.84, 0.43), (0.85, 0.27), (0.70, 0.13), END],
        "mid_late_slow_rep": [START, (0.55, 0.88), (0.66, 0.77), (0.68, 0.64), (0.69, 0.47), (0.62, 0.27), (0.55, 0.15), (0.53, 0.11), (0.51, 0.09), END],
        "late_fastish_progression": [START, (0.44, 0.88), (0.34, 0.77), (0.32, 0.64), (0.31, 0.48), (0.36, 0.29), (0.44, 0.15), (0.46, 0.11), (0.49, 0.09), END],
    }


def draw_path(ax, points, color, lw, alpha, zorder, arrow_at=0.62):
    ax.add_patch(PathPatch(cubic_path(points), facecolor="none", edgecolor=color, lw=lw, alpha=alpha, capstyle="round", joinstyle="round", zorder=zorder))
    sampled = sample_path(points)
    idx = int(np.clip(arrow_at, 0.12, 0.92) * (len(sampled) - 8))
    idx = min(max(idx, 6), len(sampled) - 7)
    ax.annotate(
        "",
        xy=sampled[idx + 6], xytext=sampled[idx - 6],
        arrowprops={"arrowstyle": "-|>", "mutation_scale": 5.4 + 0.50 * lw, "lw": max(0.65, lw * 0.23), "color": color, "alpha": min(1.0, alpha + 0.08), "shrinkA": 0, "shrinkB": 0},
        zorder=zorder + 1,
    )


def draw_node(ax, xy, text, size):
    ax.scatter(*xy, s=size, color="#111827", edgecolor="white", linewidth=1.0, zorder=30)
    ax.text(*xy, text, ha="center", va="center", fontsize=6.5, color="white", zorder=31)


def map_clusters_to_routes(out):
    profiles = out.groupby("k7_cluster").agg(inf_tp=("inf_tp", "median"), rep_delay_tp=("rep_delay_tp", "median"), exp_delay_tp=("exp_delay_tp", "median"))
    remaining = set(profiles.index)
    mapping = {}
    early_slow = profiles.loc[list(remaining)].assign(score=lambda x: x["rep_delay_tp"] - x["exp_delay_tp"] - x["inf_tp"])["score"].idxmax()
    mapping[int(early_slow)] = "early_slow_rep_fast_export"; remaining.remove(early_slow)
    slow_export = profiles.loc[list(remaining), "exp_delay_tp"].idxmax()
    mapping[int(slow_export)] = "slow_export"; remaining.remove(slow_export)
    fast_rep = profiles.loc[list(remaining), "rep_delay_tp"].idxmin()
    mapping[int(fast_rep)] = "fast_rep_regular_export"; remaining.remove(fast_rep)
    late_fastish = profiles.loc[list(remaining), "inf_tp"].idxmax()
    mapping[int(late_fastish)] = "late_fastish_progression"; remaining.remove(late_fastish)
    mid_late_slow = profiles.loc[list(remaining)].assign(score=lambda x: x["inf_tp"] + 0.6 * x["rep_delay_tp"])["score"].idxmax()
    mapping[int(mid_late_slow)] = "mid_late_slow_rep"; remaining.remove(mid_late_slow)
    rest_sorted = profiles.loc[list(remaining)].sort_values("exp_delay_tp").index.tolist()
    mapping[int(rest_sorted[0])] = "early_compact_regular"
    mapping[int(rest_sorted[1])] = "early_regular_slower_export"
    return mapping


def recompute_k7_routes():
    df = pd.read_csv(INPUT_CSV)
    features = ["inf_tp", "log2_rep_delay", "log2_exp_delay"]
    X = df[features].replace([np.inf, -np.inf], np.nan).dropna()
    used = df.loc[X.index].copy()
    x_arr = X.to_numpy(dtype=float)
    lo = np.nanpercentile(x_arr, 1, axis=0)
    hi = np.nanpercentile(x_arr, 99, axis=0)
    x_scaled = RobustScaler().fit_transform(np.clip(x_arr, lo, hi))
    labels = KMeans(n_clusters=7, n_init=80, random_state=20260831).fit_predict(x_scaled)
    used["k7_cluster"] = labels
    used["k7_route"] = used["k7_cluster"].map(ROUTE_MAP)
    used.to_csv(OUT_DIR / "kinetic_only_k7_success_cells_with_routes.csv", index=False)
    counts = pd.crosstab(used["condition_label"].astype(str), used["k7_route"]).reindex(columns=ROUTE_ORDER, fill_value=0).fillna(0).astype(int)
    fractions = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    dominance = pd.DataFrame({"condition_label": counts.index, "n_success": counts.sum(axis=1).values, "dominant_route": fractions.idxmax(axis=1).values, "dominant_fraction": fractions.max(axis=1).values})
    for route in ROUTE_ORDER:
        dominance[f"{route}_n"] = counts[route].values
        dominance[f"{route}_fraction"] = fractions[route].values
    dominance.to_csv(OUT_DIR / "kinetic_only_k7_gene_route_dominance.csv", index=False)
    profiles = used.groupby("k7_route").agg(cells=("k7_route", "size"), inf_tp=("inf_tp", "median"), rep_delay_tp=("rep_delay_tp", "median"), exp_delay_tp=("exp_delay_tp", "median"), total_tp=("total_tp", "median")).reindex(ROUTE_ORDER)
    profiles.to_csv(OUT_DIR / "kinetic_only_k7_named_route_profiles.csv")
    return dominance, profiles


def choose_representatives(dominance):
    reps = []
    d = dominance.copy()
    d["condition_lower"] = d["condition_label"].astype(str).str.lower()
    genes = d[~d["condition_lower"].isin(CONTROL_LABELS)].copy()
    for route in ROUTE_ORDER:
        cand = genes[(genes["n_success"] >= 20) & (genes["dominant_route"] == route)].copy()
        fallback = False
        if cand.empty:
            cand = genes[genes["n_success"] >= 20].copy()
            fallback = True
        cand = cand.sort_values([f"{route}_fraction", "n_success"], ascending=False)
        row = cand.iloc[0]
        reps.append({"route": route, "route_name": ROUTE_NAMES[route], "representative_gene": row["condition_label"], "n_success": int(row["n_success"]), "route_fraction": float(row[f"{route}_fraction"]), "dominant_route": row["dominant_route"], "dominant_fraction": float(row["dominant_fraction"]), "fallback_not_dominant": bool(fallback)})
    reps = pd.DataFrame(reps)
    reps.to_csv(OUT_DIR / "kinetic_only_k7_route_representatives.csv", index=False)
    return reps


def draw_route_panel(ax, title, fractions, subtitle):
    paths = route_paths()
    draw_path(ax, paths["trunk"], "#9ca3af", 10.0, 0.32, 1, arrow_at=0.55)
    for route in sorted(ROUTE_ORDER, key=lambda r: fractions.get(r, 0), reverse=True):
        frac = float(fractions.get(route, 0.0))
        draw_path(ax, paths[route], ROUTE_COLORS[route], visual_lw(frac), 0.88 if frac > 0 else 0.35, 6, arrow_at=0.56 if route in {"mid_late_slow_rep", "late_fastish_progression"} else 0.62)
    ax.scatter(*EARLY_HUB, s=44, color="#6b7280", edgecolor="white", linewidth=0.7, zorder=25)
    draw_node(ax, START, "Start", 210)
    draw_node(ax, END, "Rome", 265)
    ax.text(0.40, 0.792, "early split", ha="right", va="center", fontsize=6.1, color="#4b5563")
    ax.text(0.61, 0.665, "late-entry arms", ha="left", va="center", fontsize=5.7, color="#6b7280")
    ax.text(0.50, -0.010, subtitle, ha="center", va="top", fontsize=6.4, color="#4b5563", transform=ax.transAxes)
    ax.set_title(title, fontsize=10.6, pad=4)
    ax.set_xlim(0.06, 0.94); ax.set_ylim(0.0, 1.0); ax.set_aspect("equal", adjustable="box"); ax.axis("off")


def draw_legend(ax, representatives):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.02, 0.985, "Route classes", ha="left", va="top", fontsize=12.0, fontweight="bold", color="#111827")
    ax.text(
        0.02, 0.935,
        "Each panel shows a representative gene.\nLine width shows that gene's full successful-cell\nroute composition using the latest roadmap scaling.",
        ha="left", va="top", fontsize=7.4, color="#4b5563", linespacing=1.18,
    )
    y = 0.790
    for route in ROUTE_ORDER:
        row = representatives[representatives["route"] == route].iloc[0]
        extra = "strongest use" if row["fallback_not_dominant"] else "main route"
        ax.plot([0.03, 0.17], [y, y], color=ROUTE_COLORS[route], lw=5.8, solid_capstyle="round")
        ax.text(0.205, y + 0.016, ROUTE_NAMES[route], ha="left", va="bottom", fontsize=7.9, color="#111827")
        ax.text(
            0.205, y - 0.010,
            textwrap.fill(f"{ROUTE_DEFINITIONS[route]} | {extra}: {row['representative_gene']}", width=48),
            ha="left", va="top", fontsize=6.55, color="#4b5563", linespacing=1.12,
        )
        y -= 0.100
    ax.text(
        0.02, 0.035,
        "Note: the rare early slow-rep/fast-export class has no\nnon-control gene where it is the dominant route; its panel is\ntherefore flagged as strongest supported use, not main route.",
        ha="left", va="bottom", fontsize=6.6, color="#6b7280", linespacing=1.12,
    )


def draw_blank_note(ax):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.06, 0.78, "Rare-route note", ha="left", va="top", fontsize=11.0, fontweight="bold", color="#111827")
    ax.text(
        0.06, 0.66,
        "No non-control gene has the\nearly slow-rep / fast-export\nroute as its largest k=7 route.\n\nBAG2 is shown because it is the\nbest-supported non-control example\nfor that route, but it is not a\ntrue dominant-route representative.",
        ha="left", va="top", fontsize=7.4, color="#4b5563", linespacing=1.22,
    )
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white", "axes.facecolor": "white"})
    dominance, profiles = recompute_k7_routes()
    reps = choose_representatives(dominance)
    indexed = dominance.set_index("condition_label")

    fig = plt.figure(figsize=(18.6, 8.85), dpi=240)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.42], wspace=0.055, hspace=0.22)
    slots = [gs[0, 0], gs[0, 1], gs[0, 2], gs[0, 3], gs[1, 0], gs[1, 1], gs[1, 2]]
    for slot, (_, row) in zip(slots, reps.iterrows()):
        ax = fig.add_subplot(slot)
        gene = row["representative_gene"]
        route = row["route"]
        fractions = indexed.loc[gene, [f"{r}_fraction" for r in ROUTE_ORDER]]
        fractions.index = ROUTE_ORDER
        title = f"{gene}\n{ROUTE_NAMES[route]}"
        if row["fallback_not_dominant"]:
            subtitle = f"strongest supported use {row['route_fraction']:.0%}; n={row['n_success']} cells"
        else:
            subtitle = f"main route {row['route_fraction']:.0%}; n={row['n_success']} successful cells"
        draw_route_panel(ax, title, fractions, subtitle)

    draw_blank_note(fig.add_subplot(gs[1, 3]))
    draw_legend(fig.add_subplot(gs[:, 4]), reps)
    fig.suptitle("Kinetic routes: representative genes by dominant route", fontsize=16.0, y=0.988)
    fig.subplots_adjust(left=0.030, right=0.988, bottom=0.060, top=0.900)
    out = OUT_DIR / "kinetic_only_k7_main_route_representative_roadmaps"
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    md = ["# Kinetic-only k=7 main-route representative roadmaps", "", "Each panel shows one non-control gene selected because its most common successful-cell kinetic route is the indicated route, except for the rare early slow-rep/fast-export route where no non-control gene has that class as its dominant route.", "Route width uses the same visual scaling as the latest roadmaps, so widths are comparable across panels but intentionally emphasize composition differences.", "", "## Representative genes", "", "```csv\n" + reps.to_csv(index=False).strip() + "\n```", "", "## Route profiles", "", "```csv\n" + profiles.reset_index().rename(columns={"k7_route": "route"}).to_csv(index=False).strip() + "\n```", ""]
    (OUT_DIR / "KINETIC_ONLY_K7_MAIN_ROUTE_REPRESENTATIVES.md").write_text("\n".join(md), encoding="utf-8")
    print("Saved", out.with_suffix(".png"))
    print("Saved", out.with_suffix(".svg"))
    print(reps[["route", "representative_gene", "n_success", "route_fraction", "dominant_route", "fallback_not_dominant"]].to_string(index=False))

if __name__ == "__main__":
    main()



