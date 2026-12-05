"""Final timing landmarks and offset features, with short/constant-trace guards."""
from __future__ import annotations
import numpy as np

def safe_argmax(x):
    return int(np.nanargmax(x)) if np.any(np.isfinite(x)) else 0

def safe_argmin(x):
    return int(np.nanargmin(x)) if np.any(np.isfinite(x)) else 0

EXPORT_TIMING_OFFSET_FEATURES = [
    "delta_w5peak_base",
    "delta_wmeanpeak_base",
    "first_strong_drop_run_len2",
    "delta_w4peak_base",
    "delta_w4min_base",
    "min_idx_t02",
    "d2_at_base",
    "delta_rhomin_base",
]

def baseline_mean3(x: np.ndarray) -> float:
    if x.size == 0:
        return 1.0
    baseline = float(np.nanmean(x[: min(3, x.size)]))
    return 1.0 if abs(baseline) < 1e-6 else baseline


def _safe_at(x: np.ndarray, idx: int | None) -> float:
    if idx is None:
        return np.nan
    if idx < 0 or idx >= len(x):
        return np.nan
    return float(x[idx])


def _first_true_run(mask: np.ndarray, min_len: int = 2) -> int | None:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not np.any(mask):
        return None
    padded = np.r_[False, mask, False]
    changes = np.diff(padded.astype(int))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    lengths = ends - starts
    keep = lengths >= min_len
    if not np.any(keep):
        return None
    return int(starts[int(np.flatnonzero(keep)[0])])


def compute_export_timing_base_idx(signal_t03: np.ndarray) -> int:
    signal_t03 = np.asarray(signal_t03, dtype=float)
    if signal_t03.size == 0 or np.all(np.isnan(signal_t03)):
        return 1
    return max(1, int(safe_argmin(signal_t03)))


def build_export_timing_offset_feature_dict(
    signal_t00: np.ndarray,
    signal_t01: np.ndarray,
    signal_t02: np.ndarray,
    signal_t03: np.ndarray,
    diff_windows: np.ndarray,
    rho_signal_smooth5: np.ndarray,
    base_idx: int,
) -> dict[str, float]:
    argmax_w4 = int(safe_argmax(diff_windows[:, 3])) if len(diff_windows) else 0
    argmax_w5 = int(safe_argmax(diff_windows[:, 4])) if len(diff_windows) else 0
    argmax_wmean = int(safe_argmax(diff_windows[:, 5])) if len(diff_windows) else 0
    argmin_w4 = int(safe_argmin(diff_windows[:, 3])) if len(diff_windows) else 0
    argmin_rho = int(safe_argmin(rho_signal_smooth5)) if len(rho_signal_smooth5) else 0
    argmin_t02 = int(safe_argmin(signal_t02)) if len(signal_t02) else 0

    first_strong_drop2 = _first_true_run(np.nan_to_num(signal_t01, nan=0.0) <= -0.1, min_len=2)

    return {
        "delta_w5peak_base": float(argmax_w5 - base_idx),
        "delta_wmeanpeak_base": float(argmax_wmean - base_idx),
        "first_strong_drop_run_len2": float(first_strong_drop2) if first_strong_drop2 is not None else np.nan,
        "delta_w4peak_base": float(argmax_w4 - base_idx),
        "delta_w4min_base": float(argmin_w4 - base_idx),
        "min_idx_t02": float(argmin_t02),
        "d2_at_base": _safe_at(signal_t02, base_idx),
        "delta_rhomin_base": float(argmin_rho - base_idx),
    }


def build_export_timing_offset_feature_vector(
    signal_t00: np.ndarray,
    signal_t01: np.ndarray,
    signal_t02: np.ndarray,
    signal_t03: np.ndarray,
    diff_windows: np.ndarray,
    rho_signal_smooth5: np.ndarray,
    base_idx: int,
    feature_names: list[str] | None = None,
) -> np.ndarray:
    feature_names = feature_names or EXPORT_TIMING_OFFSET_FEATURES
    feature_dict = build_export_timing_offset_feature_dict(
        signal_t00=signal_t00,
        signal_t01=signal_t01,
        signal_t02=signal_t02,
        signal_t03=signal_t03,
        diff_windows=diff_windows,
        rho_signal_smooth5=rho_signal_smooth5,
        base_idx=base_idx,
    )
    return np.array([[feature_dict.get(name, np.nan) for name in feature_names]], dtype=float)
