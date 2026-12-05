"""Final timing landmarks and offset features, with short/constant-trace guards."""
from __future__ import annotations
import numpy as np

def safe_argmax(x):
    return int(np.nanargmax(x)) if np.any(np.isfinite(x)) else 0

def safe_argmin(x):
    return int(np.nanargmin(x)) if np.any(np.isfinite(x)) else 0

TIMING_OFFSET_FEATURES = [
    "delta_w5_heuristic",
    "delta_wmean_heuristic",
    "delta_t00_heuristic",
    "rho_at_heuristic",
    "rho_window_mean_heuristic",
    "rho_min",
    "rho_drop_amplitude",
    "peak_idx_t01",
]

def find_drop_run(x: np.ndarray, min_run: int = 3, min_drop: float = 0.15) -> int | None:
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size < 2:
        return None

    dx = np.diff(x)
    is_neg = dx < 0
    d = np.diff(np.concatenate(([False], is_neg, [False])).astype(int))

    run_starts = np.where(d == 1)[0]
    run_ends = np.where(d == -1)[0] - 1
    run_lengths = run_ends - run_starts + 1
    keep = run_lengths >= min_run

    run_starts = run_starts[keep]
    run_ends = run_ends[keep]
    if run_starts.size == 0:
        return None

    x_start = run_starts
    x_end = run_ends + 1
    total_delta = x[x_end] - x[x_start]
    keep_delta = total_delta < -min_drop

    if np.any(keep_delta):
        chosen = int(np.flatnonzero(keep_delta)[0])
    else:
        chosen = int(np.argmin(total_delta))

    return int(x_end[chosen] - 3)


def _safe_at(x: np.ndarray, idx: int | None) -> float:
    if idx is None:
        return np.nan
    if idx < 0 or idx >= len(x):
        return np.nan
    return float(x[idx])


def _window_mean_around(x: np.ndarray, idx: int | None, radius: int = 1) -> float:
    if idx is None or len(x) == 0:
        return np.nan
    start = max(0, idx - radius)
    end = min(len(x), idx + radius + 1)
    return float(np.nanmean(x[start:end]))


def build_timing_offset_feature_dict(
    spot_t00: np.ndarray,
    spot_t01: np.ndarray,
    spot_t02: np.ndarray,
    spot_t03: np.ndarray,
    diff_windows: np.ndarray,
    rho_spot0_smooth5: np.ndarray,
    heuristic_idx: int,
) -> dict[str, float]:
    argmax_wmean = int(safe_argmax(diff_windows[:, 5])) if len(diff_windows) else 0
    argmax_w5 = int(safe_argmax(diff_windows[:, 4])) if len(diff_windows) else 0
    argmax_t00 = int(safe_argmax(spot_t00)) if len(spot_t00) else 0
    argmax_t01 = int(safe_argmax(spot_t01)) if len(spot_t01) else 0

    return {
        "delta_w5_heuristic": float(argmax_w5 - heuristic_idx),
        "delta_wmean_heuristic": float(argmax_wmean - heuristic_idx),
        "delta_t00_heuristic": float(argmax_t00 - heuristic_idx),
        "rho_at_heuristic": _safe_at(rho_spot0_smooth5, heuristic_idx),
        "rho_window_mean_heuristic": _window_mean_around(rho_spot0_smooth5, heuristic_idx, radius=1),
        "rho_min": float(np.nanmin(rho_spot0_smooth5)),
        "rho_drop_amplitude": float(np.nanmax(rho_spot0_smooth5) - np.nanmin(rho_spot0_smooth5)),
        "peak_idx_t01": float(argmax_t01),
    }


def build_timing_offset_feature_vector(
    spot_t00: np.ndarray,
    spot_t01: np.ndarray,
    spot_t02: np.ndarray,
    spot_t03: np.ndarray,
    diff_windows: np.ndarray,
    rho_spot0_smooth5: np.ndarray,
    heuristic_idx: int,
    feature_names: list[str] | None = None,
) -> np.ndarray:
    feature_names = feature_names or TIMING_OFFSET_FEATURES
    feature_dict = build_timing_offset_feature_dict(
        spot_t00=spot_t00,
        spot_t01=spot_t01,
        spot_t02=spot_t02,
        spot_t03=spot_t03,
        diff_windows=diff_windows,
        rho_spot0_smooth5=rho_spot0_smooth5,
        heuristic_idx=heuristic_idx,
    )
    return np.array([[feature_dict.get(name, np.nan) for name in feature_names]], dtype=float)
