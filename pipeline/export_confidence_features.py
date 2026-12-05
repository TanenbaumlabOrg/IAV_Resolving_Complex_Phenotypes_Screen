
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import h5py
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(r".")
MODEL_PATH = ROOT / "Phenotype_predict_scripts" / "mdl_rf_export_selfnorm_3feature_psi.joblib"
TRAIN_H5 = ROOT / "input_data" / "training_input_bundle.h5"
FULL_H5 = ROOT / "data" / "screen_analysis_export_final.h5"
ROUTE_CSV = ROOT / "intermediate/kinetic_classes" / "Kinetic_Only" / "kinetic_only_k7_success_cells_with_routes.csv"
MAPPING_CSV = ROOT / "artifacts" / "figure_5" / "tables" / "export_classifier_training_cells_mapped_to_full_hdf5_and_routes.csv"
OUT_DIR = ROOT / "artifacts" / "figure_5" / "tables" / "export_confidence"
FIG_DIR = ROOT / "artifacts" / "figure_5" / "figures" / "export_confidence"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

ROUTE_LABELS = {
    1: "R1 slow-rep fast-export",
    2: "R2 early compact",
    3: "R3 fast-rep regular-export",
    4: "R4 late fast-ish",
    5: "R5 early slow-export",
    6: "R6 mid/late slow-rep",
    7: "R7 slow-export",
}
ROUTE_COLORS = {
    1: "#d99a2b",
    2: "#3f73ad",
    3: "#55a267",
    4: "#cc5b55",
    5: "#63adbf",
    6: "#bd667a",
    7: "#7d60ad",
}

def decode_chars(a):
    arr = np.asarray(a)
    if arr.dtype.kind in "SUO":
        return "".join(x.decode() if isinstance(x, bytes) else str(x) for x in arr.ravel()).strip("\x00 ")
    arr = arr.astype(int)
    # MATLAB char arrays can be rows/columns of uint16.
    chars = [chr(x) for x in arr.ravel() if x != 0]
    return "".join(chars).strip()

def read_table_group(f, group_path):
    g = f[group_path]
    vals = np.asarray(g["values"])
    cols_raw = np.asarray(g["columns"])
    cols = []
    if cols_raw.ndim == 2:
        # try both orientations; choose the one with plausible count
        if cols_raw.shape[0] == vals.shape[1]:
            cols = [decode_chars(cols_raw[i, :]) for i in range(cols_raw.shape[0])]
        elif cols_raw.shape[1] == vals.shape[1]:
            cols = [decode_chars(cols_raw[:, i]) for i in range(cols_raw.shape[1])]
        else:
            cols = [f"col{i}" for i in range(vals.shape[1])]
    else:
        cols = [decode_chars(x) for x in cols_raw]
    return pd.DataFrame(vals, columns=cols)

def movmean_matlab(x, window):
    x = np.asarray(x, dtype=float)
    n = len(x)
    out = np.empty(n, dtype=float)
    left = (window - 1) // 2
    right = window - 1 - left
    for i in range(n):
        start = max(0, i - left)
        end = min(n, i + right + 1)
        out[i] = np.nanmean(x[start:end])
    return out

def baseline_mean3(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 1.0
    baseline = float(np.nanmean(x[: min(3, x.size)]))
    return 1.0 if abs(baseline) < 1e-6 or not np.isfinite(baseline) else baseline

def export_features(signal, infection_onset_mask=None):
    signal = np.asarray(signal, dtype=float).reshape(-1)
    start_idx = 0
    if infection_onset_mask is not None:
        onset_pos = np.flatnonzero(np.asarray(infection_onset_mask).reshape(-1) == 1)
        if onset_pos.size:
            t = int(onset_pos[0])
            if t + 2 < len(signal):
                start_idx = t + 2
            elif t + 1 < len(signal):
                start_idx = t + 1
            else:
                start_idx = t
            signal = signal[start_idx:]
    if len(signal) == 0:
        signal = np.array([0.0])
    signal = signal / baseline_mean3(signal)
    d3 = np.full_like(signal, np.nan)
    d3[3:] = signal[3:] - signal[:-3]
    diff_w4 = movmean_matlab(signal, 4) - movmean_matlab(signal, 20)
    return np.array([
        float(np.nanmean(signal)),
        float(np.nanmean(d3)),
        float(np.nanmax(diff_w4)),
    ], dtype=float), start_idx

def proba_positive(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    return pred.astype(float)

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
signal_name = str(bundle.get("signal_column_name", "intensity_mean-1_nucleus"))
feature_names = bundle.get("feature_names", ["mean_signal_T00_div_mean3", "mean_signal_T03_div_mean3", "max_window_rank1_w4_div_mean3"])

# ---------------- Training bundle: manual labels, predictions, false positives ----------------
with h5py.File(TRAIN_H5, "r") as f:
    ann = read_table_group(f, "tables/annotation_manual")
    feat = read_table_group(f, "tables/feature_data")
    meta = read_table_group(f, "tables/meta_data")
    inf = read_table_group(f, "tables/infection_annotation")
    time_idx = np.asarray(f["tables/time_index/values"]).reshape(-1)

normalized_training_columns = [name.replace("-", "_") for name in feat.columns]
normalized_signal_name = signal_name.replace("-", "_")
if normalized_signal_name not in normalized_training_columns:
    raise KeyError(f"Required export signal is absent from the training HDF5: {signal_name}")
signal_col = normalized_training_columns.index(normalized_signal_name)

label_col = "annotation_manual5"
if label_col not in ann.columns:
    raise RuntimeError(f"{label_col} missing; available: {list(ann.columns)}")

uid = meta["unique_identifier"].to_numpy()
manual_rows = np.flatnonzero(~pd.isna(ann[label_col].to_numpy()))
manual_uids = np.unique(uid[manual_rows])

train_rows = []
for cell_uid in manual_uids:
    pos = np.flatnonzero(uid == cell_uid)
    pos = pos[np.argsort(time_idx[pos])]
    label_vals = ann.iloc[pos][label_col].dropna().to_numpy(dtype=float)
    if label_vals.size == 0:
        continue
    # Cell-level manual label: majority/rounded; annotation is binary and constant enough per track.
    label = int(np.nanmean(label_vals) >= 0.5)
    signal = feat.iloc[pos, signal_col].to_numpy(dtype=float)
    inf_onset = inf.iloc[pos, 1].to_numpy(dtype=float) if inf.shape[1] > 1 else None
    x, start_idx = export_features(signal, inf_onset)
    train_rows.append({
        "training_unique_identifier": float(cell_uid),
        "manual_export_label": label,
        "n_manual_rows": int(label_vals.size),
        "feature_start_idx": int(start_idx),
        **{name: val for name, val in zip(feature_names, x)},
    })
train_df = pd.DataFrame(train_rows)
X_train = np.nan_to_num(train_df[feature_names].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
train_df["model_export_pred"] = model.predict(X_train).astype(int)
train_df["model_export_prob"] = proba_positive(model, X_train)
train_df["model_error_type"] = np.select(
    [
        (train_df.manual_export_label == 0) & (train_df.model_export_pred == 1),
        (train_df.manual_export_label == 1) & (train_df.model_export_pred == 0),
        (train_df.manual_export_label == 1) & (train_df.model_export_pred == 1),
        (train_df.manual_export_label == 0) & (train_df.model_export_pred == 0),
    ],
    ["false_positive", "false_negative", "true_positive", "true_negative"],
    default="unknown",
)

# Attach prior full-HDF mapping/routes if available. The training bundle uses the same
# cell identity as unique_cell_label_all for these curated export examples.
map_df = pd.read_csv(MAPPING_CSV)
train_df["unique_cell_label_all"] = train_df["training_unique_identifier"].round().astype("int64")
map_df["unique_cell_label_all"] = map_df["unique_cell_label_all"].round().astype("int64")
train_df = train_df.merge(map_df, on="unique_cell_label_all", how="left", suffixes=("", "_mapped"))
if "speed_route_number" in train_df.columns:
    train_df["mapped_speed_route_number"] = pd.to_numeric(train_df["speed_route_number"], errors="coerce")
elif "k7_route" in train_df.columns:
    ROUTE_NAME_TO_SPEED_FOR_MAPPING = {
        "early_slow_rep_fast_export": 1,
        "early_compact_regular": 2,
        "fast_rep_regular_export": 3,
        "late_fastish_progression": 4,
        "early_regular_slower_export": 5,
        "mid_late_slow_rep": 6,
        "slow_export": 7,
    }
    train_df["mapped_speed_route_number"] = train_df["k7_route"].map(ROUTE_NAME_TO_SPEED_FOR_MAPPING)
else:
    train_df["mapped_speed_route_number"] = np.nan

# ---------------- Full HDF route cells: export model score by route ----------------
routes = pd.read_csv(ROUTE_CSV)
ROUTE_NAME_TO_SPEED = {
    "early_slow_rep_fast_export": 1,
    "early_compact_regular": 2,
    "fast_rep_regular_export": 3,
    "late_fastish_progression": 4,
    "early_regular_slower_export": 5,
    "mid_late_slow_rep": 6,
    "slow_export": 7,
}
routes = routes.dropna(subset=["unique_cell_label_all", "k7_route"]).copy()
routes["unique_cell_label_all"] = routes["unique_cell_label_all"].astype(np.int64)
routes["speed_route_number"] = routes["k7_route"].map(ROUTE_NAME_TO_SPEED).astype(int)
route_ids = np.array(sorted(routes["unique_cell_label_all"].unique()), dtype=np.int64)
route_id_set = set(route_ids.tolist())

# Read row-level arrays once and collect positions for route cells. This is memory-tolerable for the few needed arrays.
with h5py.File(FULL_H5, "r") as f:
    variable_names = [
        "".join(chr(int(value)) for value in f["variable_names"][:, index]).rstrip()
        for index in range(f["variable_names"].shape[1])
    ]
    normalized_full_columns = [name.replace("-", "_") for name in variable_names]
    if normalized_signal_name not in normalized_full_columns:
        raise KeyError(f"Required export signal is absent from the screen HDF5: {signal_name}")
    signal_col = normalized_full_columns.index(normalized_signal_name)
    row_cell = np.asarray(f["unique_cell_label_all"]).reshape(-1).astype(np.int64)
    time_all = np.asarray(f["time_index"]).reshape(-1)
    signal_all = np.asarray(f["feature_data"])[signal_col, :].astype(float)
    # Use updated infection annotations if present, otherwise root.
    if "phenotype_prediction_rerun_psi" in f and "ann_inf" in f["phenotype_prediction_rerun_psi"]:
        inf_all = np.asarray(f["phenotype_prediction_rerun_psi/ann_inf"])[1, :].astype(float)
    else:
        inf_all = np.asarray(f["ann_inf"])[1, :].astype(float)

mask = np.isin(row_cell, route_ids)
idxs = np.flatnonzero(mask)
order = np.lexsort((time_all[idxs], row_cell[idxs]))
idxs = idxs[order]
row_cell_sel = row_cell[idxs]

route_rows = []
start = 0
while start < len(idxs):
    cid = row_cell_sel[start]
    end = start + 1
    while end < len(idxs) and row_cell_sel[end] == cid:
        end += 1
    pos = idxs[start:end]
    # already sorted by time via lexsort
    x, start_idx = export_features(signal_all[pos], inf_all[pos])
    meta_row = routes.loc[routes["unique_cell_label_all"] == cid].iloc[0]
    route_rows.append({
        "unique_cell_label_all": int(cid),
        "k7_route": int(meta_row["speed_route_number"]),
        "route_archetype_name": meta_row.get("k7_route", np.nan),
        "route_label": ROUTE_LABELS.get(int(meta_row["speed_route_number"]), str(int(meta_row["speed_route_number"]))),
        "condition_label": meta_row.get("condition_label", np.nan),
        "unique_plate_index": meta_row.get("unique_plate_index", np.nan),
        "feature_start_idx": int(start_idx),
        **{name: val for name, val in zip(feature_names, x)},
    })
    start = end
route_df = pd.DataFrame(route_rows)
X_route = np.nan_to_num(route_df[feature_names].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
route_df["model_export_pred"] = model.predict(X_route).astype(int)
route_df["model_export_prob"] = proba_positive(model, X_route)

# ---------------- Summaries ----------------
route_training_summary = train_df.groupby(["manual_export_label", "model_error_type", "mapped_speed_route_number"], dropna=False).size().reset_index(name="n_cells")
route_prob_summary = route_df.groupby(["k7_route", "route_label"]).agg(
    n_cells=("unique_cell_label_all", "size"),
    mean_export_prob=("model_export_prob", "mean"),
    median_export_prob=("model_export_prob", "median"),
    frac_pred_positive=("model_export_pred", "mean"),
    q10_export_prob=("model_export_prob", lambda x: np.quantile(x, 0.10)),
    q90_export_prob=("model_export_prob", lambda x: np.quantile(x, 0.90)),
).reset_index().sort_values("k7_route")

# Feature centroids for training false positives vs route cells.
fp = train_df[train_df["model_error_type"] == "false_positive"].copy()
feature_summary = []
for group_name, df in [("training_false_positive", fp), ("training_true_positive", train_df[train_df["model_error_type"] == "true_positive"]), ("training_true_negative", train_df[train_df["model_error_type"] == "true_negative"]), ("route1", route_df[route_df["k7_route"] == 1]), ("routes2to7", route_df[route_df["k7_route"] != 1])]:
    row = {"group": group_name, "n_cells": len(df)}
    for name in feature_names:
        row[f"{name}_median"] = float(np.nanmedian(df[name])) if len(df) else np.nan
        row[f"{name}_mean"] = float(np.nanmean(df[name])) if len(df) else np.nan
    row["model_export_prob_median"] = float(np.nanmedian(df["model_export_prob"])) if len(df) and "model_export_prob" in df else np.nan
    row["model_export_prob_mean"] = float(np.nanmean(df["model_export_prob"])) if len(df) and "model_export_prob" in df else np.nan
    feature_summary.append(row)
feature_summary = pd.DataFrame(feature_summary)

# Distances in standardized classifier-feature space to training FP centroid.
ref_pool = pd.concat([train_df[feature_names], route_df[feature_names]], ignore_index=True).astype(float)
mu = ref_pool.mean(axis=0)
sd = ref_pool.std(axis=0).replace(0, 1)
fp_centroid = ((fp[feature_names].astype(float) - mu) / sd).mean(axis=0) if len(fp) else pd.Series(np.nan, index=feature_names)
def dist_to_fp(df):
    z = (df[feature_names].astype(float) - mu) / sd
    return np.sqrt(((z - fp_centroid) ** 2).sum(axis=1))
if len(fp):
    train_df["distance_to_training_fp_centroid"] = dist_to_fp(train_df)
    route_df["distance_to_training_fp_centroid"] = dist_to_fp(route_df)
    dist_summary = route_df.groupby(["k7_route", "route_label"]).agg(
        n_cells=("unique_cell_label_all", "size"),
        median_dist_to_training_fp=("distance_to_training_fp_centroid", "median"),
        mean_dist_to_training_fp=("distance_to_training_fp_centroid", "mean"),
    ).reset_index().sort_values("k7_route")
else:
    dist_summary = pd.DataFrame()

# Save tables.
train_df.to_csv(OUT_DIR / "export_training_cells_with_model_calls_and_routes.csv", index=False)
route_df.to_csv(OUT_DIR / "successful_route_cells_export_model_features_probabilities.csv", index=False)
route_training_summary.to_csv(OUT_DIR / "training_error_type_by_route_summary.csv", index=False)
route_prob_summary.to_csv(OUT_DIR / "successful_route_export_probability_by_route_summary.csv", index=False)
feature_summary.to_csv(OUT_DIR / "training_fp_vs_route1_feature_summary.csv", index=False)
dist_summary.to_csv(OUT_DIR / "route_distance_to_training_false_positive_centroid.csv", index=False)

# JSON concise summary.
summary = {
    "n_training_cells": int(len(train_df)),
    "training_error_counts": train_df["model_error_type"].value_counts().to_dict(),
    "training_route_counts": train_df["mapped_speed_route_number"].value_counts(dropna=False).to_dict(),
    "route1_training_cells": int((train_df["mapped_speed_route_number"] == 1).sum()),
    "route_prob_summary": route_prob_summary.to_dict(orient="records"),
    "feature_summary": feature_summary.to_dict(orient="records"),
}
(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Plots.
sns.set_theme(style="whitegrid", font_scale=0.9)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
route_order = sorted(route_df["k7_route"].unique())
palette = [ROUTE_COLORS.get(r, "#999999") for r in route_order]
sns.boxplot(data=route_df, x="k7_route", y="model_export_prob", order=route_order, ax=axes[0], palette=palette, showfliers=False)
sns.stripplot(data=route_df.sample(min(len(route_df), 1500), random_state=1), x="k7_route", y="model_export_prob", order=route_order, ax=axes[0], color="#111827", size=1.3, alpha=0.22, jitter=0.25)
axes[0].set_title("Successful route cells: export-model probability")
axes[0].set_xlabel("Speed-ordered route")
axes[0].set_ylabel("Export classifier P(export)")
axes[0].set_ylim(-0.02, 1.02)
if len(fp):
    sns.boxplot(data=route_df, x="k7_route", y="distance_to_training_fp_centroid", order=route_order, ax=axes[1], palette=palette, showfliers=False)
    axes[1].set_ylabel("Distance to training false-positive centroid")
else:
    axes[1].text(0.5, 0.5, "No training false positives", ha="center", va="center")
axes[1].set_title("Classifier-feature resemblance to training FPs")
axes[1].set_xlabel("Speed-ordered route")
fig.savefig(FIG_DIR / "route1_export_probability_and_fp_resemblance.png", dpi=300)
fig.savefig(FIG_DIR / "route1_export_probability_and_fp_resemblance.svg")
plt.close(fig)

# Training error route coverage.
fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
if "mapped_speed_route_number" in train_df.columns:
    tmp = train_df.copy()
    tmp["route_display"] = tmp["mapped_speed_route_number"].fillna(0).astype(int).map(lambda x: "not successful-route" if x == 0 else f"R{x}")
    ct = pd.crosstab(tmp["model_error_type"], tmp["route_display"])
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="tab20")
    ax.set_ylabel("Training cells")
    ax.set_title("Manual export-training cells: model error type by mapped route")
    ax.legend(title="Mapped route", bbox_to_anchor=(1.02, 1), loc="upper left")
else:
    ax.text(0.5, 0.5, "No route mapping columns", ha="center", va="center")
fig.savefig(FIG_DIR / "export_training_error_types_by_mapped_route.png", dpi=300)
fig.savefig(FIG_DIR / "export_training_error_types_by_mapped_route.svg")
plt.close(fig)

print("DONE")
print("Outputs:", OUT_DIR)
print("Figures:", FIG_DIR)
print(json.dumps(summary, indent=2)[:4000])
