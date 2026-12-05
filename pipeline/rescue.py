"""Optional binned rescue rules final from the final replication fitter."""
import numpy as np
from trace_math import movmean_matlab
INTENSITY_SHAPE_POINTS = 60
RESCUE_TN_PULL_CAP_PER_BIN = 2
RESCUE_BINS = [{"name": f"{low}-{low+1}", "low": low, "high": low+1} for low in [5, 7, 9, 11, 13]]

def _window_scores(trace, pre, post):
    x = np.asarray(trace, dtype=float)
    if x.size < pre + post + 1:
        return np.asarray([0.0], dtype=float)
    scores = []
    for center in range(pre, len(x) - post):
        scores.append(float(np.nanmean(x[center + 1:center + 1 + post]) - np.nanmean(x[center - pre:center])))
    return np.asarray(scores, dtype=float)


def _bottom_mean(values, k=3):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0
    return float(np.nanmean(np.sort(values)[:min(k, values.size)]))


def _spot_drop_features(trace):
    features = {}
    for pre in [2, 3, 5, 7]:
        for post in [2, 3, 5, 7]:
            scores = _window_scores(trace, pre, post)
            prefix = f"event_pre{pre}_post{post}"
            features[f"raw_{prefix}_min_drop"] = float(np.nanmin(scores))
            features[f"raw_{prefix}_mean_top3_drop_abs"] = abs(_bottom_mean(scores, 3))

    x = np.asarray(trace, dtype=float)
    max_value = float(np.nanmax(x)) if x.size else 0.0
    x_norm = x / max_value if max_value > 0 else np.zeros_like(x, dtype=float)
    for pre in [2, 3, 5, 7]:
        for post in [2, 3, 5, 7]:
            scores = _window_scores(x_norm, pre, post)
            prefix = f"event_pre{pre}_post{post}"
            features[f"maxnorm_{prefix}_min_drop"] = float(np.nanmin(scores))
            features[f"maxnorm_{prefix}_mean_top3_drop_abs"] = abs(_bottom_mean(scores, 3))
    return features


def _max_normalized_spot_survival(trace, relative_threshold=0.30):
    x = np.asarray(trace, dtype=float)
    max_value = float(np.nanmax(x)) if x.size else 0.0
    if max_value <= 0:
        return 0.0
    return float(np.mean((x / max_value) >= relative_threshold))


def _resample_trace(trace, n_points=INTENSITY_SHAPE_POINTS):
    x = np.asarray(trace, dtype=float)
    if x.size <= 1:
        return np.full(n_points, x[0] if x.size else 0.0, dtype=float)
    return np.interp(np.linspace(0, 1, n_points), np.linspace(0, 1, x.size), x)


def _minmax_intensity_shape(trace):
    x = movmean_matlab(np.asarray(trace, dtype=float), 5)
    min_value = float(np.nanmin(x)) if x.size else 0.0
    max_value = float(np.nanmax(x)) if x.size else 0.0
    denom = max_value - min_value
    if abs(denom) <= 1e-6:
        normalized = np.zeros_like(x, dtype=float)
    else:
        normalized = (x - min_value) / denom
    return _resample_trace(normalized, INTENSITY_SHAPE_POINTS)


def _best_threshold_for_cap(values, y, cap):
    best = None
    values = np.asarray(values, dtype=float)
    y = np.asarray(y, dtype=int)
    for direction in ["<=", ">="]:
        for threshold in np.unique(values):
            selected = values <= threshold if direction == "<=" else values >= threshold
            rescued_fn = int(np.sum(selected & (y == 1)))
            pulled_tn = int(np.sum(selected & (y == 0)))
            if pulled_tn > cap:
                continue
            row = {
                "direction": direction,
                "threshold": float(threshold),
                "rescued_fn": rescued_fn,
                "total_fn": int(np.sum(y == 1)),
                "pulled_tn": pulled_tn,
                "total_tn": int(np.sum(y == 0)),
            }
            if best is None or (rescued_fn, -pulled_tn) > (best["rescued_fn"], -best["pulled_tn"]):
                best = row
    return best


def _best_threshold_keep_all_fn(values, y, direction):
    values = np.asarray(values, dtype=float)
    y = np.asarray(y, dtype=int)
    best = None
    for threshold in np.unique(values):
        selected = values <= threshold if direction == "<=" else values >= threshold
        if int(np.sum(selected & (y == 1))) < int(np.sum(y == 1)):
            continue
        pulled_tn = int(np.sum(selected & (y == 0)))
        row = {
            "direction": direction,
            "threshold": float(threshold),
            "rescued_fn": int(np.sum(selected & (y == 1))),
            "total_fn": int(np.sum(y == 1)),
            "pulled_tn": pulled_tn,
            "total_tn": int(np.sum(y == 0)),
        }
        if best is None or pulled_tn < best["pulled_tn"]:
            best = row
    return best


def fit_rescue_rules(rows, intensity_max_feature):
    frame = rows
    rescue_rules = []
    for bin_spec in RESCUE_BINS:
        candidates = [
            row for row in frame
            if row["cv_prediction"] == 0
            and bin_spec["low"] <= np.floor(row["early_spot_max"]) <= bin_spec["high"]
        ]
        if not candidates:
            continue
        yy = np.asarray([row["label"] for row in candidates], dtype=int)
        if np.sum(yy == 1) == 0 or np.sum(yy == 0) == 0:
            continue
        feature_names = [
            name for name in candidates[0].keys()
            if (
                name.startswith("raw_event_")
                or name.startswith("maxnorm_event_")
            )
            and ("min_drop" in name or "mean_top3_drop_abs" in name)
        ]
        best = None
        for feature_name in feature_names:
            values = np.asarray([row[feature_name] for row in candidates], dtype=float)
            threshold = _best_threshold_for_cap(values, yy, RESCUE_TN_PULL_CAP_PER_BIN)
            if threshold is None:
                continue
            candidate = {
                **threshold,
                "bin_name": bin_spec["name"],
                "bin_low": bin_spec["low"],
                "bin_high": bin_spec["high"],
                "feature_name": feature_name,
            }
            if best is None or (candidate["rescued_fn"], -candidate["pulled_tn"]) > (best["rescued_fn"], -best["pulled_tn"]):
                best = candidate
        if best is not None:
            rescue_rules.append(best)

    bin_0_4_candidates = [
        row for row in frame
        if row["cv_prediction"] == 0 and 0 <= np.floor(row["early_spot_max"]) <= 4
    ]
    zero_four_rule = None
    if bin_0_4_candidates:
        yy = np.asarray([row["label"] for row in bin_0_4_candidates], dtype=int)
        if np.sum(yy == 1) > 0 and np.sum(yy == 0) > 0:
            survival_values = np.asarray([row["spot_survival_ge_030"] for row in bin_0_4_candidates], dtype=float)
            gate = _best_threshold_keep_all_fn(survival_values, yy, "<=")
            if gate is not None:
                gated = [
                    row for row, value in zip(bin_0_4_candidates, survival_values)
                    if value <= gate["threshold"]
                ]
                gated_y = np.asarray([row["label"] for row in gated], dtype=int)
                if np.sum(gated_y == 1) > 0 and np.sum(gated_y == 0) > 0:
                    fn_shapes = np.vstack([row["intensity_max_minmax_shape"] for row in gated if row["label"] == 1])
                    prototype = np.nanmean(fn_shapes, axis=0)
                    distances = np.asarray([
                        float(np.linalg.norm(row["intensity_max_minmax_shape"] - prototype))
                        for row in gated
                    ])
                    pullback = _best_threshold_keep_all_fn(distances, gated_y, "<=")
                    if pullback is not None:
                        zero_four_rule = {
                            "bin_name": "0-4",
                            "bin_low": 0,
                            "bin_high": 4,
                            "spot_gate_feature": "spot_survival_ge_030",
                            "spot_gate_direction": gate["direction"],
                            "spot_gate_threshold": gate["threshold"],
                            "spot_gate_rescued_fn": gate["rescued_fn"],
                            "spot_gate_pulled_tn": gate["pulled_tn"],
                            "intensity_feature": intensity_max_feature,
                            "intensity_shape_method": "minmax_smoothed_resampled_distance_to_fn_prototype",
                            "intensity_shape_points": INTENSITY_SHAPE_POINTS,
                            "intensity_fn_prototype": prototype.tolist(),
                            "intensity_distance_direction": pullback["direction"],
                            "intensity_distance_threshold": pullback["threshold"],
                            "rescued_fn": pullback["rescued_fn"],
                            "total_fn": pullback["total_fn"],
                            "pulled_tn": pullback["pulled_tn"],
                            "total_tn": pullback["total_tn"],
                        }

    return {
        "enabled": True,
        "version": "replication_rescue_early_spot_bins_v1",
        "description": "Optional post-hoc rescue for base-negative replication calls.",
        "threshold_estimation": "out-of-fold base-model predictions; thresholds tuned on base-negative training cells, not independent rescue validation",
        "tn_pull_cap_per_bin_5_to_14": RESCUE_TN_PULL_CAP_PER_BIN,
        "drop_rescue_rules": rescue_rules,
        "zero_four_rescue_rule": zero_four_rule,
        "n_training_rows_for_rescue": len(frame),
        "intensity_max_feature": intensity_max_feature,
    }
