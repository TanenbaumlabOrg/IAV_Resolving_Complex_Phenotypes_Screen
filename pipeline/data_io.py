"""CSV-directory and existing HDF5-bundle inputs, without Skynet dependencies."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np
import pandas as pd


def read_table(source, name, columns=None):
    source = Path(source)
    if source.is_dir():
        return pd.read_csv(source / f"{name}.csv", usecols=columns)
    with h5py.File(source, "r") as handle:
        table = handle["tables"][name]
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in table["columns"][()]]
        if columns is not None:
            missing = set(columns) - set(names)
            if missing:
                raise ValueError(f"{name}: missing columns {sorted(missing)}")
            indices = sorted(names.index(x) for x in columns)
            values = table["values"][:, indices]
            names = [names[i] for i in indices]
        else:
            values = table["values"][()]
    if values.dtype.kind in "OS":
        values = np.vectorize(lambda x: x.decode() if isinstance(x, bytes) else x)(values)
    return pd.DataFrame(values, columns=names)


@dataclass
class Dataset:
    features: pd.DataFrame
    meta: pd.DataFrame
    time: np.ndarray
    condition: np.ndarray
    tracks: list
    annotation: np.ndarray | None
    infection: np.ndarray | None
    manifest: dict


def load_data(source, columns, training=False, infection_context="supplied", time_origin=1):
    required = [columns["spots"]]
    for key in ("export_signal", "rescue_intensity"):
        if columns.get(key):
            required.append(columns[key])
    features = read_table(source, "feature_data", list(dict.fromkeys(required)))
    meta = read_table(source, "meta_data", ["unique_identifier"])
    time = read_table(source, "time_index").iloc[:, 0].to_numpy(dtype=float)
    condition = read_table(source, "condition_index").iloc[:, 0].to_numpy()
    annotation = read_table(source, "annotation_manual").to_numpy(dtype=float) if training else None
    infection = None
    if training and infection_context == "supplied":
        infection = read_table(source, "infection_annotation").to_numpy(dtype=float)
    elif training and infection_context == "manual":
        infection = annotation[:, :2].copy()
    n = len(features)
    arrays = {"meta_data": meta, "time_index": time, "condition_index": condition}
    if annotation is not None:
        arrays["annotation_manual"] = annotation
    if infection is not None:
        arrays["infection_annotation"] = infection
    for name, values in arrays.items():
        if len(values) != n:
            raise ValueError(f"Row alignment error: {name} has {len(values)} rows; feature_data has {n}.")
    if n == 0 or meta["unique_identifier"].isna().any() or not np.isfinite(time).all() or pd.isna(condition).any():
        raise ValueError("Inputs must be nonempty and have finite times and nonmissing track/condition IDs.")
    if not np.all(time == np.floor(time)) or np.any(time < time_origin):
        raise ValueError("time_index must contain integer acquisition time points at or after --time-origin.")
    if annotation is not None and annotation.shape[1] < 6:
        raise ValueError("annotation_manual must have six columns: infection class/time, replication class/time, export class/time.")
    if infection is not None and infection.shape[1] != 2:
        raise ValueError("infection_annotation must contain class and event-marker columns.")
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Required raw signals contain NaN/Inf. Resolve missing observations explicitly before fitting or prediction.")
    if np.any(features[columns["spots"]].to_numpy() < 0):
        raise ValueError("Spot counts cannot be negative.")
    tracks = []
    gaps = 0
    for track_id, positions in meta.groupby("unique_identifier", sort=True).indices.items():
        positions = positions[np.argsort(time[positions], kind="stable")]
        dt = np.diff(time[positions])
        if np.any(dt == 0) or len(np.unique(condition[positions])) != 1:
            raise ValueError(f"Track {track_id} has duplicate time points or spans multiple conditions; IDs must be globally unique.")
        gaps += int(np.any(dt != 1))
        if infection is not None and np.count_nonzero(infection[positions, 1] == 1) > 1:
            raise ValueError(f"Track {track_id} has more than one infection timing marker.")
        tracks.append((track_id, positions))
    manifest = {"source": str(Path(source).resolve()), "n_rows": n, "n_tracks": len(tracks),
                "columns": columns, "time_origin": time_origin, "tracks_with_time_gaps": gaps,
                "infection_training_context": infection_context if training else "predicted"}
    return Dataset(features, meta, time, condition, tracks, annotation, infection, manifest)


def track_label(annotation, positions, column):
    values = annotation[positions, column]
    if np.any(values == 1):
        return 1
    if np.any(values == 0):
        return 0
    return None
