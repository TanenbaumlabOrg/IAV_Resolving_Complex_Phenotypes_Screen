"""Trace primitives final from the final fitting scripts."""
import numpy as np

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


def lag1_autocorr_windows(data, win_len=5):
    data = np.asarray(data, dtype=float)
    length_data, n_cols = data.shape

    n_correlation = max(1, length_data - win_len + 1)
    rho = np.zeros((n_correlation, n_cols), dtype=float)

    centered = data - np.nanmean(data, axis=0)

    for col in range(n_cols):
        for slide in range(n_correlation):
            end = min(slide + win_len, length_data)
            temp_data = centered[slide:end, col]
            length_temp = len(temp_data)

            if length_temp <= 1:
                rho[slide, col] = np.nan
                continue

            num = np.nansum(temp_data[:-1] * temp_data[1:])
            den = np.nansum(temp_data ** 2)
            rho[slide, col] = np.nan if den == 0 else num / den

    return rho


def topk_with_padding(x, k=3, largest=True):
    x = np.asarray(x, dtype=float)

    if x.shape[0] == 0:
        return np.zeros((k, x.shape[1]), dtype=float)

    if largest:
        sorted_x = np.sort(x, axis=0)[::-1, :]
    else:
        sorted_x = np.sort(x, axis=0)

    out = sorted_x[:k, :]

    while out.shape[0] < k:
        out = np.vstack([out, out[0:1, :]])

    return out


def longest_nonzero_stretch(x):
    x = np.asarray(x, dtype=float)
    mask = (x != 0) & ~np.isnan(x)

    if not np.any(mask):
        return 0, np.nan, np.array([])

    padded = np.r_[False, mask, False]
    changes = np.diff(padded.astype(int))

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    lengths = ends - starts
    best_idx = np.argmax(lengths)

    best_start = starts[best_idx]
    best_end = ends[best_idx]

    stretch = x[best_start:best_end]
    return len(stretch), np.mean(stretch), stretch
