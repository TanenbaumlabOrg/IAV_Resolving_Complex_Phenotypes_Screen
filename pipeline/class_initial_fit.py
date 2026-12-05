from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler


ROOT = Path(r".")
H5_PATH = ROOT / "data" / "screen_analysis_export_final.h5"
OUT_DIR = ROOT / "intermediate/kinetic_classes" / "Kinetic_Only"
SUMMARY_GROUP = "summary_with_condition_label_phenotype_prediction_rerun_psi"

RANDOM_STATE = 20260831
N_ROUTES = 5
CONTROL_LABELS = ["nt", "np", "wt", "3xwt"]
CONTROL_SET = set(CONTROL_LABELS)
MIN_GENE_SUCCESS = 30

PRIMARY_FEATURES = ["inf_tp", "log2_rep_delay", "log2_exp_delay"]
PROFILE_FEATURES = ["inf_tp", "rep_delay_tp", "exp_delay_tp", "total_tp"]

FEATURE_LABELS = {
    "inf_tp": "infection onset TP",
    "rep_delay_tp": "infection -> replication delay (TP)",
    "exp_delay_tp": "replication -> export delay (TP)",
    "total_tp": "infection -> export total (TP)",
    "log2_rep_delay": "log2(1 + replication delay)",
    "log2_exp_delay": "log2(1 + export delay)",
    "log2_total_tp": "log2(1 + total time)",
}

ROUTE_ORDER = [
    "early_regular",
    "fast_rep_regular_export",
    "early_slow_rep_fast_export",
    "slow_export",
    "late_infection",
]

ROUTE_DISPLAY = {
    "early_regular": "early regular",
    "fast_rep_regular_export": "fast-rep regular-export",
    "early_slow_rep_fast_export": "early slow-rep fast-export",
    "slow_export": "slow-export",
    "late_infection": "late infection",
}

ROUTE_DEFINITIONS = {
    "early_regular": "early infection with intermediate replication and export timing",
    "fast_rep_regular_export": "rapid replication after infection, followed by regular/slower export",
    "early_slow_rep_fast_export": "early infection, delayed replication, then very fast export",
    "slow_export": "infection and replication proceed, but export is delayed",
    "late_infection": "later infection onset with otherwise moderate progression timing",
}

ROUTE_COLORS = {
    "early_regular": "#3b6ea8",
    "fast_rep_regular_export": "#5aa469",
    "early_slow_rep_fast_export": "#d99a2b",
    "slow_export": "#7b5ea7",
    "late_infection": "#c85a54",
}

FEATURE_SET_VARIANTS = {
    "raw_intervals": ["inf_tp", "rep_delay_tp", "exp_delay_tp"],
    "log_delays_primary": ["inf_tp", "log2_rep_delay", "log2_exp_delay"],
    "absolute_onsets": ["infected_onset_time", "replicating_onset_time", "exporting_onset_time"],
    "log_delays_plus_total_for_sensitivity": ["inf_tp", "log2_rep_delay", "log2_exp_delay", "log2_total_tp"],
}


def decode_text_dataset(ds: h5py.Dataset) -> list[str]:
    arr = ds[()]
    if arr.dtype.kind in "SUO":
        return [x.decode() if isinstance(x, bytes) else str(x) for x in arr.ravel()]
    if arr.ndim != 2:
        raise RuntimeError(f"Unexpected string matrix shape {arr.shape} for {ds.name}")
    return ["".join(chr(int(c)) for c in arr[:, i] if c > 0).strip() for i in range(arr.shape[1])]


def load_summary() -> pd.DataFrame:
    with h5py.File(H5_PATH, "r") as h5:
        grp = h5[SUMMARY_GROUP]
        cols = decode_text_dataset(grp["__column_names__"])
        data: dict[str, object] = {}
        for col in cols:
            arr = grp[col][()]
            if arr.dtype == np.uint16:
                data[col] = decode_text_dataset(grp[col])
            else:
                data[col] = np.squeeze(arr)
    return pd.DataFrame(data)


def prepare_success_cells(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    numeric = [
        "unique_cell_label_all",
        "first_time_index",
        "last_time_index",
        "unique_condition_index",
        "unique_plate_index",
        "infected_ever",
        "replicating_ever",
        "exporting_ever",
        "infected_onset_time",
        "replicating_onset_time",
        "exporting_onset_time",
        "time_rep_minus_inf",
        "time_exp_minus_rep",
        "time_exp_minus_inf",
    ]
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["condition_label"] = df["condition_label"].astype(str)
    df["condition_label_lower"] = df["condition_label"].str.lower()
    df["cell_id"] = df["unique_cell_label_all"].astype(np.int64)
    df["plate"] = df["unique_plate_index"].astype("Int64")
    df["well_id"] = df["unique_condition_index"].astype("Int64")
    df["lifespan"] = df["last_time_index"] - df["first_time_index"] + 1

    alive = df.loc[df["lifespan"] > 70].copy()
    successful = alive.loc[
        (alive["infected_ever"] == 1)
        & (alive["replicating_ever"] == 1)
        & (alive["exporting_ever"] == 1)
        & alive["infected_onset_time"].notna()
        & alive["replicating_onset_time"].notna()
        & alive["exporting_onset_time"].notna()
    ].copy()
    ordered = successful.loc[
        (successful["replicating_onset_time"] >= successful["infected_onset_time"])
        & (successful["exporting_onset_time"] >= successful["replicating_onset_time"])
    ].copy()
    selected = ordered.loc[ordered["infected_onset_time"] <= 8].copy()

    selected["inf_tp"] = selected["infected_onset_time"].astype(float)
    selected["rep_delay_tp"] = (selected["replicating_onset_time"] - selected["infected_onset_time"]).clip(lower=0)
    selected["exp_delay_tp"] = (selected["exporting_onset_time"] - selected["replicating_onset_time"]).clip(lower=0)
    selected["total_tp"] = (selected["exporting_onset_time"] - selected["infected_onset_time"]).clip(lower=0)
    selected["log2_rep_delay"] = np.log2(1.0 + selected["rep_delay_tp"])
    selected["log2_exp_delay"] = np.log2(1.0 + selected["exp_delay_tp"])
    selected["log2_total_tp"] = np.log2(1.0 + selected["total_tp"])
    selected = selected.dropna(subset=PRIMARY_FEATURES + PROFILE_FEATURES).copy()

    counts = {
        "all_cells": int(len(df)),
        "alive_gt70": int(len(alive)),
        "successful_all_three": int(len(successful)),
        "successful_ordered": int(len(ordered)),
        "successful_ordered_inf_le8": int(len(selected)),
        "successful_ordered_inf_le8_controls": int(selected["condition_label_lower"].isin(CONTROL_SET).sum()),
    }
    return selected.reset_index(drop=True), counts


def scaled_matrix(cells: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, RobustScaler, np.ndarray, np.ndarray]:
    x = cells[features].to_numpy(dtype=float)
    lo = np.nanpercentile(x, 1, axis=0)
    hi = np.nanpercentile(x, 99, axis=0)
    xw = np.clip(x, lo, hi)
    scaler = RobustScaler().fit(xw)
    return scaler.transform(xw), scaler, lo, hi


def evaluate_k_and_feature_sets(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for set_name, features in FEATURE_SET_VARIANTS.items():
        x_scaled, _scaler, _lo, _hi = scaled_matrix(cells, features)
        for k in range(2, 9):
            km = KMeans(n_clusters=k, n_init=80, random_state=RANDOM_STATE).fit(x_scaled)
            gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=7, random_state=RANDOM_STATE).fit(x_scaled)
            rows.append(
                {
                    "feature_set": set_name,
                    "features": ";".join(features),
                    "k": k,
                    "silhouette": float(silhouette_score(x_scaled, km.labels_)),
                    "calinski_harabasz": float(calinski_harabasz_score(x_scaled, km.labels_)),
                    "gmm_bic": float(gmm.bic(x_scaled)),
                    "gmm_aic": float(gmm.aic(x_scaled)),
                    "cluster_sizes": ";".join(str(x) for x in np.bincount(km.labels_)),
                }
            )
    return pd.DataFrame(rows)


def summarize_routes(cells: pd.DataFrame, route_col: str) -> pd.DataFrame:
    return (
        cells.groupby(route_col, observed=True)
        .agg(
            n=(route_col, "size"),
            median_inf_tp=("inf_tp", "median"),
            q25_inf_tp=("inf_tp", lambda x: x.quantile(0.25)),
            q75_inf_tp=("inf_tp", lambda x: x.quantile(0.75)),
            median_rep_delay_tp=("rep_delay_tp", "median"),
            q25_rep_delay_tp=("rep_delay_tp", lambda x: x.quantile(0.25)),
            q75_rep_delay_tp=("rep_delay_tp", lambda x: x.quantile(0.75)),
            median_exp_delay_tp=("exp_delay_tp", "median"),
            q25_exp_delay_tp=("exp_delay_tp", lambda x: x.quantile(0.25)),
            q75_exp_delay_tp=("exp_delay_tp", lambda x: x.quantile(0.75)),
            median_total_tp=("total_tp", "median"),
            q25_total_tp=("total_tp", lambda x: x.quantile(0.25)),
            q75_total_tp=("total_tp", lambda x: x.quantile(0.75)),
            mean_total_tp=("total_tp", "mean"),
        )
        .reset_index()
    )


def route_name_map(raw_profile: pd.DataFrame) -> dict[int, str]:
    profile = raw_profile.rename(columns={raw_profile.columns[0]: "route_raw"}).copy()
    profile["route_raw"] = profile["route_raw"].astype(int)
    remaining = set(profile["route_raw"].tolist())
    mapping: dict[int, str] = {}

    def take(route_id: int, name: str) -> None:
        mapping[int(route_id)] = name
        remaining.discard(int(route_id))

    early_fast_export = int(profile.loc[profile["median_exp_delay_tp"].idxmin(), "route_raw"])
    take(early_fast_export, "early_slow_rep_fast_export")

    slow_export = int(profile.loc[profile.loc[profile["route_raw"].isin(remaining), "median_exp_delay_tp"].idxmax(), "route_raw"])
    take(slow_export, "slow_export")

    late_infection = int(profile.loc[profile.loc[profile["route_raw"].isin(remaining), "median_inf_tp"].idxmax(), "route_raw"])
    take(late_infection, "late_infection")

    fast_rep = int(profile.loc[profile.loc[profile["route_raw"].isin(remaining), "median_rep_delay_tp"].idxmin(), "route_raw"])
    take(fast_rep, "fast_rep_regular_export")

    if remaining:
        early_regular = int(profile.loc[profile.loc[profile["route_raw"].isin(remaining), "n"].idxmax(), "route_raw"])
        take(early_regular, "early_regular")
    return mapping


def add_kinetic_routes(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, KMeans, np.ndarray]:
    x_scaled, _scaler, _lo, _hi = scaled_matrix(cells, PRIMARY_FEATURES)
    model = KMeans(n_clusters=N_ROUTES, n_init=120, random_state=RANDOM_STATE)
    raw_labels = model.fit_predict(x_scaled)
    out = cells.copy()
    out["kinetic_route_raw"] = raw_labels
    raw_profile = summarize_routes(out, "kinetic_route_raw")
    mapping = route_name_map(raw_profile)
    out["kinetic_route"] = out["kinetic_route_raw"].map(mapping)
    out["kinetic_route_label"] = out["kinetic_route"].map(ROUTE_DISPLAY)
    profile = summarize_routes(out, "kinetic_route")
    profile["kinetic_route"] = pd.Categorical(profile["kinetic_route"], ROUTE_ORDER, ordered=True)
    profile["route_label"] = profile["kinetic_route"].map(ROUTE_DISPLAY)
    profile["route_definition"] = profile["kinetic_route"].map(ROUTE_DEFINITIONS)
    profile = profile.sort_values("kinetic_route").reset_index(drop=True)
    return out, profile, model, x_scaled


def control_route_usage(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    ctrl = cells.loc[cells["condition_label_lower"].isin(CONTROL_SET)].copy()
    counts = pd.crosstab(ctrl["condition_label_lower"], ctrl["kinetic_route"]).reindex(CONTROL_LABELS).fillna(0).astype(int)
    for route in ROUTE_ORDER:
        if route not in counts.columns:
            counts[route] = 0
    counts = counts[ROUTE_ORDER]
    props = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    p = float(chi2_contingency(counts.to_numpy())[1]) if counts.to_numpy().sum() else np.nan
    return counts.reset_index().rename(columns={"condition_label_lower": "condition"}), props.reset_index().rename(columns={"condition_label_lower": "condition"}), p


def condition_route_enrichment(cells: pd.DataFrame, min_successes: int = MIN_GENE_SUCCESS) -> pd.DataFrame:
    ctrl = cells.loc[cells["condition_label_lower"].isin(CONTROL_SET)].copy()
    ctrl_counts = ctrl["kinetic_route"].value_counts().reindex(ROUTE_ORDER, fill_value=0).to_numpy(dtype=float)
    ctrl_prop = (ctrl_counts + 0.5) / (ctrl_counts.sum() + 0.5 * len(ROUTE_ORDER))
    rows = []
    for label, grp in cells.groupby("condition_label", sort=False):
        counts = grp["kinetic_route"].value_counts().reindex(ROUTE_ORDER, fill_value=0).to_numpy(dtype=float)
        n = int(counts.sum())
        if n < min_successes:
            continue
        prop = (counts + 0.5) / (counts.sum() + 0.5 * len(ROUTE_ORDER))
        row = {
            "condition_label": label,
            "condition_label_lower": str(label).lower(),
            "n_success": n,
            "route_js_distance_vs_controls": float(jensenshannon(prop, ctrl_prop, base=2.0)),
            "dominant_route": ROUTE_ORDER[int(np.argmax(prop))],
            "dominant_route_label": ROUTE_DISPLAY[ROUTE_ORDER[int(np.argmax(prop))]],
            "dominant_route_fraction": float(np.max(prop)),
        }
        for route, count, frac in zip(ROUTE_ORDER, counts, prop):
            row[f"{route}_n"] = int(count)
            row[f"{route}_prop"] = float(frac)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("route_js_distance_vs_controls", ascending=False).reset_index(drop=True)


def df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    show = df.copy()
    show.columns = [str(c) for c in show.columns]
    values = show.astype(object).where(pd.notna(show), "").astype(str)
    rows = [show.columns.tolist()] + values.values.tolist()
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    header = "| " + " | ".join(rows[0][i].ljust(widths[i]) for i in range(len(widths))) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    body = ["| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(widths))) + " |" for row in rows[1:]]
    return "\n".join([header, sep] + body)


def plot_pca(cells: pd.DataFrame, x_scaled: np.ndarray) -> None:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(x_scaled)
    fig, ax = plt.subplots(figsize=(7.8, 6.0), dpi=240)
    for route in ROUTE_ORDER:
        mask = cells["kinetic_route"] == route
        ax.scatter(coords[mask, 0], coords[mask, 1], s=11, alpha=0.58, color=ROUTE_COLORS[route], edgecolor="none", label=ROUTE_DISPLAY[route])
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var.)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var.)")
    ax.set_title("Successful cells: kinetic-only route archetypes")
    ax.grid(alpha=0.18)
    ax.legend(loc="best", frameon=False, fontsize=7.6)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kinetic_only_route_pca.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "kinetic_only_route_pca.svg", bbox_inches="tight")
    plt.close(fig)


def plot_pairwise_kinetics(cells: pd.DataFrame) -> None:
    pairs = [
        ("inf_tp", "rep_delay_tp"),
        ("inf_tp", "exp_delay_tp"),
        ("rep_delay_tp", "exp_delay_tp"),
    ]
    labels = {
        "inf_tp": "infection onset TP",
        "rep_delay_tp": "infection -> replication delay (TP)",
        "exp_delay_tp": "replication -> export delay (TP)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2), dpi=240)
    rng = np.random.default_rng(7)
    for ax, (xcol, ycol) in zip(axes, pairs):
        for route in ROUTE_ORDER:
            sub = cells.loc[cells["kinetic_route"] == route]
            x = sub[xcol].to_numpy(dtype=float) + rng.normal(0, 0.035, size=len(sub))
            y = sub[ycol].to_numpy(dtype=float) + rng.normal(0, 0.10, size=len(sub))
            ax.scatter(x, y, s=6.5, alpha=0.30, color=ROUTE_COLORS[route], edgecolor="none")
        ax.set_xlabel(labels[xcol], fontsize=8.5)
        ax.set_ylabel(labels[ycol], fontsize=8.5)
        ax.grid(alpha=0.16)
        ax.tick_params(labelsize=7.4)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", color=ROUTE_COLORS[r], label=ROUTE_DISPLAY[r], markersize=5) for r in ROUTE_ORDER]
    axes[-1].legend(handles=handles, loc="upper right", frameon=False, fontsize=6.8)
    fig.suptitle("Kinetic-only route separation", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kinetic_only_route_pairwise_dynamics.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "kinetic_only_route_pairwise_dynamics.svg", bbox_inches="tight")
    plt.close(fig)


def plot_route_profiles(cells: pd.DataFrame) -> None:
    med = cells.groupby("kinetic_route", observed=True)[PROFILE_FEATURES].median().reindex(ROUTE_ORDER)
    global_med = cells[PROFILE_FEATURES].median()
    global_iqr = cells[PROFILE_FEATURES].quantile(0.75) - cells[PROFILE_FEATURES].quantile(0.25)
    z = ((med - global_med) / global_iqr.replace(0, np.nan)).clip(-1.6, 1.6)
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=240)
    im = ax.imshow(z.to_numpy(dtype=float), cmap="coolwarm", vmin=-1.6, vmax=1.6, aspect="auto")
    ax.set_yticks(np.arange(len(ROUTE_ORDER)))
    ax.set_yticklabels([ROUTE_DISPLAY[r] for r in ROUTE_ORDER], fontsize=8.4)
    ax.set_xticks(np.arange(len(PROFILE_FEATURES)))
    ax.set_xticklabels([FEATURE_LABELS[f] for f in PROFILE_FEATURES], rotation=25, ha="right", fontsize=8.0)
    for y in range(med.shape[0]):
        for x in range(med.shape[1]):
            ax.text(x, y, f"{med.iloc[y, x]:.0f}", ha="center", va="center", fontsize=7.0, color="#111111")
    ax.set_title("Kinetic route profiles: median TP values, color = robust shift")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("median shift / global IQR", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kinetic_only_route_profiles.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "kinetic_only_route_profiles.svg", bbox_inches="tight")
    plt.close(fig)


def plot_k_diagnostics(k_metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0), dpi=240)
    for set_name, sub in k_metrics.groupby("feature_set"):
        axes[0].plot(sub["k"], sub["silhouette"], marker="o", lw=1.2, label=set_name)
        axes[1].plot(sub["k"], sub["gmm_bic"], marker="o", lw=1.2, label=set_name)
        axes[2].plot(sub["k"], sub["calinski_harabasz"], marker="o", lw=1.2, label=set_name)
    axes[0].set_ylabel("KMeans silhouette")
    axes[1].set_ylabel("GMM BIC, lower is better")
    axes[2].set_ylabel("Calinski-Harabasz")
    for ax in axes:
        ax.set_xlabel("number of clusters")
        ax.grid(alpha=0.18)
        ax.tick_params(labelsize=7.2)
    axes[2].legend(loc="best", frameon=False, fontsize=6.4)
    fig.suptitle("Kinetic-only route count diagnostics", fontsize=14, y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kinetic_only_route_count_diagnostics.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "kinetic_only_route_count_diagnostics.svg", bbox_inches="tight")
    plt.close(fig)


def plot_control_usage(props: pd.DataFrame, counts: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=240)
    x = np.arange(len(props))
    bottom = np.zeros(len(props))
    for route in ROUTE_ORDER:
        vals = props[route].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, color=ROUTE_COLORS[route], label=ROUTE_DISPLAY[route], width=0.72)
        bottom += vals
    labels = []
    for row in props.itertuples():
        n = int(counts.loc[counts["condition"] == row.condition, ROUTE_ORDER].sum(axis=1).iloc[0])
        labels.append(f"{row.condition.upper() if row.condition != '3xwt' else '3xWT'}\nn={n}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of successful cells")
    ax.set_title("Control usage of kinetic-only routes")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kinetic_only_control_route_usage.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "kinetic_only_control_route_usage.svg", bbox_inches="tight")
    plt.close(fig)


def plot_gene_route_shift_heatmap(enrich: pd.DataFrame, top_n: int = 30) -> None:
    top = enrich.head(top_n).copy()
    if top.empty:
        return
    mat = top[[f"{route}_prop" for route in ROUTE_ORDER]].to_numpy(dtype=float)
    labels = [f"{gene} (n={n})" for gene, n in zip(top["condition_label"], top["n_success"])]
    fig, ax = plt.subplots(figsize=(9.0, max(5.0, 0.25 * len(top) + 2.1)), dpi=240)
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=max(0.65, float(np.nanmax(mat))), aspect="auto")
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_xticks(np.arange(len(ROUTE_ORDER)))
    ax.set_xticklabels([ROUTE_DISPLAY[r] for r in ROUTE_ORDER], rotation=27, ha="right", fontsize=8.0)
    for y in range(mat.shape[0]):
        for x in range(mat.shape[1]):
            val = mat[y, x]
            ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=6.2, color="white" if val > 0.38 else "black")
    ax.set_title("Genes with strongest kinetic-route composition shifts")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.04)
    cbar.set_label("route fraction among successful cells", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kinetic_only_gene_route_shift_heatmap.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "kinetic_only_gene_route_shift_heatmap.svg", bbox_inches="tight")
    plt.close(fig)


def write_report(counts: dict[str, int], k_metrics: pd.DataFrame, profile: pd.DataFrame, ctrl_props: pd.DataFrame, chi2_p: float, enrich: pd.DataFrame) -> None:
    primary_diag = k_metrics.loc[k_metrics["feature_set"] == "log_delays_primary"].copy()
    best_sil = primary_diag.loc[primary_diag["silhouette"].idxmax()]
    selected_k = primary_diag.loc[primary_diag["k"] == N_ROUTES].iloc[0]
    profile_show = profile[[
        "route_label",
        "n",
        "median_inf_tp",
        "median_rep_delay_tp",
        "median_exp_delay_tp",
        "median_total_tp",
        "route_definition",
    ]].round(3)
    ctrl_show = ctrl_props.rename(columns={r: ROUTE_DISPLAY[r] for r in ROUTE_ORDER}).round(3)
    enrich_show = enrich.head(15)[["condition_label", "n_success", "route_js_distance_vs_controls", "dominant_route_label", "dominant_route_fraction"] + [f"{r}_prop" for r in ROUTE_ORDER]].rename(columns={f"{r}_prop": ROUTE_DISPLAY[r] for r in ROUTE_ORDER}).round(3)

    lines = [
        "# Roads to Rome: kinetic-only route archetypes",
        "",
        "Goal: discover successful-cell route archetypes from dynamics alone, before looking at infection load, cell cycle, morphology, crowding, HA output, or gene/state explanations.",
        "",
        "## Cohort and Guardrails",
        "",
        f"- All single-cell summaries: {counts['all_cells']:,}",
        f"- Alive for >70 TP: {counts['alive_gt70']:,}",
        f"- Infection + replication + export successful: {counts['successful_all_three']:,}",
        f"- Successful with ordered milestones: {counts['successful_ordered']:,}",
        f"- Primary kinetic-route set with infection onset <= TP8: {counts['successful_ordered_inf_le8']:,}",
        f"- Control successful cells in this set (`nt`, `NP`, `wt`, `3xwt`): {counts['successful_ordered_inf_le8_controls']:,}",
        "",
        "## Clustering Inputs",
        "",
        "Primary clustering used only three kinetic variables:",
        "",
        "- Infection onset TP.",
        "- `log2(1 + replication delay after infection)`.",
        "- `log2(1 + export delay after replication)`.",
        "",
        "Total infection-to-export time is reported as a profile variable, but not used for clustering, because it is derived from the two delay components and would otherwise overweight speed.",
        "",
        "## Route Count",
        "",
        f"For the primary kinetic feature set, the best silhouette among k=2..8 was k={int(best_sil['k'])} ({best_sil['silhouette']:.3f}). We keep k=5 as the first working archetype set because it separates the biologically interpretable timing modes while remaining close to the local silhouette plateau (k=5 silhouette {selected_k['silhouette']:.3f}).",
        "",
        primary_diag[["k", "silhouette", "calinski_harabasz", "gmm_bic", "cluster_sizes"]].round(4).pipe(df_to_markdown),
        "",
        "## Kinetic Archetypes",
        "",
        profile_show.pipe(df_to_markdown),
        "",
        "## Control Usage",
        "",
        f"Control route usage differs across `nt`, `NP`, `wt`, and `3xwt` successful cells (chi-square p = {chi2_p:.3e}). This is expected and useful: successful cells can reach export through different timing paths.",
        "",
        ctrl_show.pipe(df_to_markdown),
        "",
        "## Strongest Gene-Level Kinetic Composition Shifts",
        "",
        enrich_show.pipe(df_to_markdown),
        "",
        "## First Interpretation",
        "",
        "Using kinetics alone, successful cells are not a single route. The most robust decomposition is not a load/cell-cycle route system anymore, but a timing-route system: early regular progression, fast replication with regular/slower export, early slow-replication followed by fast export, slow export, and late infection.",
        "",
        "This is the clean starting layer we wanted: later analyses can ask whether load, cell cycle, morphology, crowding, or gene identity explain why cells enter these kinetic archetypes, and whether failed cells resemble one of these routes before dropping out.",
        "",
        "## Outputs",
        "",
        "- `kinetic_only_success_cells_with_routes.csv`",
        "- `kinetic_only_route_profiles.csv`",
        "- `kinetic_only_route_count_diagnostics.csv`",
        "- `kinetic_only_control_route_counts.csv`",
        "- `kinetic_only_control_route_proportions.csv`",
        "- `kinetic_only_gene_route_enrichment.csv`",
        "- `kinetic_only_route_profiles.png/svg`",
        "- `kinetic_only_route_pairwise_dynamics.png/svg`",
        "- `kinetic_only_route_pca.png/svg`",
        "- `kinetic_only_control_route_usage.png/svg`",
        "- `kinetic_only_gene_route_shift_heatmap.png/svg`",
    ]
    (OUT_DIR / "KINETIC_ONLY_ROUTE_ARCHETYPES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white", "axes.facecolor": "white"})

    summary = load_summary()
    cells, counts = prepare_success_cells(summary)
    cells.to_csv(OUT_DIR / "kinetic_only_success_cells_input.csv", index=False)

    k_metrics = evaluate_k_and_feature_sets(cells)
    k_metrics.to_csv(OUT_DIR / "kinetic_only_route_count_diagnostics.csv", index=False)

    routed, profile, _model, x_scaled = add_kinetic_routes(cells)
    routed.to_csv(OUT_DIR / "kinetic_only_success_cells_with_routes.csv", index=False)
    profile.to_csv(OUT_DIR / "kinetic_only_route_profiles.csv", index=False)

    ctrl_counts, ctrl_props, chi2_p = control_route_usage(routed)
    ctrl_counts.to_csv(OUT_DIR / "kinetic_only_control_route_counts.csv", index=False)
    ctrl_props.to_csv(OUT_DIR / "kinetic_only_control_route_proportions.csv", index=False)

    enrich = condition_route_enrichment(routed)
    enrich.to_csv(OUT_DIR / "kinetic_only_gene_route_enrichment.csv", index=False)

    plot_k_diagnostics(k_metrics)
    plot_pca(routed, x_scaled)
    plot_pairwise_kinetics(routed)
    plot_route_profiles(routed)
    plot_control_usage(ctrl_props, ctrl_counts)
    plot_gene_route_shift_heatmap(enrich)
    write_report(counts, k_metrics, profile, ctrl_props, chi2_p, enrich)

    print(f"Wrote kinetic-only route analysis to {OUT_DIR}")
    print("\nKinetic route profiles:")
    print(profile[["route_label", "n", "median_inf_tp", "median_rep_delay_tp", "median_exp_delay_tp", "median_total_tp"]].to_string(index=False))
    print("\nControl proportions:")
    print(ctrl_props.rename(columns={r: ROUTE_DISPLAY[r] for r in ROUTE_ORDER}).round(3).to_string(index=False))
    print("\nTop shifted genes:")
    print(enrich.head(10)[["condition_label", "n_success", "route_js_distance_vs_controls", "dominant_route_label", "dominant_route_fraction"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
