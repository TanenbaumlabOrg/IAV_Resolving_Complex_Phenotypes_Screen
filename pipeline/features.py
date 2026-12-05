"""Shared per-track features used by standalone training and prediction."""
from __future__ import annotations
import numpy as np
from trace_math import lag1_autocorr_windows, longest_nonzero_stretch, movmean_matlab, topk_with_padding
from replication_timing import TIMING_OFFSET_FEATURES, build_timing_offset_feature_vector, find_drop_run
from export_timing import EXPORT_TIMING_OFFSET_FEATURES, baseline_mean3, build_export_timing_offset_feature_vector, compute_export_timing_base_idx
from rescue import _minmax_intensity_shape, _spot_drop_features, _max_normalized_spot_survival

FEATURE_NAMES = {
    "infection": ["max_T00", "min_T00", "mean_T00", "non_zero_min_T00", "longest_non_zero_T00", "mean_longest_non_zero_T00"],
    "replication": ["max_fourier_rank2_spot_T00", "max_fourier_rank3_w2", "min_fourier_rank2_spot_T01", "max_spot_T02", "max_autocorr_w1", "max_autocorr_w3", "spot_strongest_single_frame_drop"],
    "export": ["mean_signal_T00_div_mean3", "mean_signal_T03_div_mean3", "max_window_rank1_w4_div_mean3"],
}
TIMING_NAMES = {"replication": TIMING_OFFSET_FEATURES, "export": EXPORT_TIMING_OFFSET_FEATURES}
DEFAULT_COLUMNS = {"spots": "spots", "export_signal": "intensity_mean-1_nucleus", "rescue_intensity": "intensity_max-1_nucleus"}

def trim_start(infection_markers, length):
    hits = np.flatnonzero(np.asarray(infection_markers) == 1)
    return min(int(hits[0]) + 2, length - 1) if hits.size else 0

def differences(x):
    result = np.full((len(x), 4), np.nan)
    result[:, 0] = x
    for lag in (1, 2, 3):
        result[lag:, lag] = x[lag:] - x[:-lag]
    return result

def windows(x):
    slow = movmean_matlab(x, 20)
    result = np.column_stack([movmean_matlab(x, width) - slow for width in range(1, 6)])
    return np.column_stack([result, np.nanmean(result, axis=1)])

def infection_features(spots):
    nonzero = spots[spots > 0]
    length, mean, _ = longest_nonzero_stretch(spots)
    return np.nan_to_num([np.max(spots), np.min(spots), np.mean(spots), np.min(nonzero) if len(nonzero) else spots[0], length, mean], nan=0.0, posinf=0.0, neginf=0.0)

def replication_features(full_spots, start):
    # Classifier differences precede cropping, as in the selected original model.
    data = differences(full_spots)[start:]
    spots = data[:, 0]
    slow = movmean_matlab(spots, 20)
    w2 = movmean_matlab(spots, 2) - slow
    raw_fft = topk_with_padding(np.real(np.fft.fft(spots))[:, None], 3)
    w2_fft = topk_with_padding(np.real(np.fft.fft(w2))[:, None], 3)
    delta_fft = topk_with_padding(np.real(np.fft.fft(np.nan_to_num(data[:, 1], nan=0.0)))[:, None], 3, largest=False)
    contrast = np.column_stack([movmean_matlab(spots, width) - slow for width in (1, 3)])
    rho = lag1_autocorr_windows(contrast, 5)
    dx = np.diff(spots)
    result = [raw_fft[1, 0], w2_fft[2, 0], delta_fft[1, 0], np.nanmax(data[:, 2]), np.nanmax(rho[:, 0]), np.nanmax(rho[:, 1]), abs(np.nanmin(dx)) if len(dx) else 0.0]
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)

def export_features(signal, start):
    x = signal[start:]
    x = x / baseline_mean3(x)
    delta = differences(x)[:, 3]
    # Undefined short-track summaries are handled by the fitted imputer.
    return np.asarray([np.nanmean(x), np.nanmean(delta), np.nanmax(movmean_matlab(x, 4) - movmean_matlab(x, 20))])

def timing_features(task, signal, start, legacy_prediction=False):
    x = signal[start:]
    if task == "export":
        x = x / baseline_mean3(x)
    data = differences(signal)[start:] if legacy_prediction and task == "replication" else differences(x)
    diff_windows = windows(x)
    rho = movmean_matlab(lag1_autocorr_windows(data, 5)[:, 0], 5)
    if task == "replication":
        base = find_drop_run(rho)
        base = max(1, 8 if base is None else base)
        vector = build_timing_offset_feature_vector(x, data[:, 1], data[:, 2], data[:, 3], diff_windows, rho, base)
    else:
        base = compute_export_timing_base_idx(data[:, 3])
        vector = build_export_timing_offset_feature_vector(x, data[:, 1], data[:, 2], data[:, 3], diff_windows, rho, base)
    return base, vector[0]

def rescue_features(spots, times, start, intensity, historical_replication_tp=None):
    cutoff = 8
    if historical_replication_tp is not None and historical_replication_tp <= 8:
        cutoff = historical_replication_tp - 2
    valid = times <= cutoff
    x = spots[start:]
    return {"early_spot_max": float(np.max(spots[valid])) if np.any(valid) else np.nan,
            "spot_survival_ge_030": _max_normalized_spot_survival(x, 0.30),
            "intensity_max_minmax_shape": _minmax_intensity_shape(intensity[start:]), **_spot_drop_features(x)}

def apply_rescue(row, layer):
    early = row["early_spot_max"]
    if not layer or not layer.get("enabled") or not np.isfinite(early):
        return ""
    early = int(np.floor(early))
    def passes(value, direction, threshold):
        return value <= threshold if direction == "<=" else value >= threshold
    for rule in layer.get("drop_rescue_rules", []):
        if rule["bin_low"] <= early <= rule["bin_high"] and passes(row[rule["feature_name"]], rule["direction"], rule["threshold"]):
            return f"drop_rule_{rule['bin_name']}:{rule['feature_name']}"
    rule = layer.get("zero_four_rescue_rule")
    if rule and 0 <= early <= 4 and passes(row["spot_survival_ge_030"], rule["spot_gate_direction"], rule["spot_gate_threshold"]):
        distance = np.linalg.norm(row["intensity_max_minmax_shape"] - np.asarray(rule["intensity_fn_prototype"]))
        if passes(distance, rule["intensity_distance_direction"], rule["intensity_distance_threshold"]):
            return "zero_four_spot_gate_plus_intensity_shape_pullback"
    return ""
