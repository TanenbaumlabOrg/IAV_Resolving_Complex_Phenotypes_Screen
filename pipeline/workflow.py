"""Reproducible training, evaluation and sequential phenotype prediction."""
from __future__ import annotations
import json
import platform
import warnings
from pathlib import Path
import h5py
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from data_io import load_data, track_label
from features import (FEATURE_NAMES, TIMING_NAMES, infection_features, replication_features,
                      export_features, timing_features, trim_start, rescue_features, apply_rescue)
from rescue import fit_rescue_rules

FILENAMES = {"infection": "mdl_rf_infection_levelonly_psi.joblib", "replication": "mdl_rf_replication_spotcount_7feature_psi.joblib", "export": "mdl_rf_export_selfnorm_3feature_psi.joblib"}
LABEL_COLUMN = {"infection": 0, "replication": 2, "export": 4}


def versions():
    return {"python": platform.python_version(), **{m.__name__: m.__version__ for m in (np, pd, sklearn, joblib, h5py)}}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def classifier(jobs=-1, trees=400):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("clf", RandomForestClassifier(n_estimators=trees, min_samples_leaf=2,
                        max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=jobs))])


def regressor(jobs=-1):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("reg", RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=jobs))])


def metrics(y, predicted, probability=None):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    def divide(a, b):
        return float(a / b) if b else None
    return {"n": len(y), "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "matrix_rows": ["actual_negative", "actual_positive"], "matrix_columns": ["predicted_negative", "predicted_positive"],
            "accuracy": float(accuracy_score(y, predicted)), "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "sensitivity": divide(tp, tp + fn), "specificity": divide(tn, tn + fp),
            "false_negative_rate": divide(fn, fn + tp), "false_positive_rate": divide(fp, fp + tn),
            "precision": divide(tp, tp + fp),
            "roc_auc": float(roc_auc_score(y, probability)) if probability is not None and len(np.unique(y)) == 2 else None}


def cross_validate(X, y, folds, jobs, trees=400):
    if min(np.bincount(y, minlength=2)) < folds:
        raise ValueError(f"Each class needs at least {folds} annotated cells for the requested CV.")
    prediction = np.zeros(len(y), dtype=int)
    probability = np.zeros(len(y))
    fold_ids = np.zeros(len(y), dtype=int)
    summaries = []
    for fold, (train, test) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=42).split(X, y), 1):
        estimator = classifier(jobs, trees).fit(X[train], y[train])
        prediction[test] = estimator.predict(X[test])
        probability[test] = estimator.predict_proba(X[test])[:, 1]
        fold_ids[test] = fold
        summaries.append(metrics(y[test], prediction[test], probability[test]))
    return prediction, probability, fold_ids, summaries


def track_signal(data, pos, columns, task):
    column = columns["export_signal"] if task == "export" else columns["spots"]
    return data.features[column].to_numpy(dtype=float)[pos]


def feature_vector(task, signal, start):
    if task == "infection":
        return infection_features(signal)
    if task == "replication":
        return replication_features(signal, start)
    return export_features(signal, start)


def assemble_training(data, task, columns, rescue=False, historical=False):
    class_rows, timing_rows, rescue_rows = [], [], []
    for track_id, pos in data.tracks:
        label = track_label(data.annotation, pos, LABEL_COLUMN[task])
        if label is None:
            continue
        signal = track_signal(data, pos, columns, task)
        start = 0 if task == "infection" else trim_start(data.infection[pos, 1], len(pos))
        info = {"unique_identifier": track_id, "condition_index": data.condition[pos[0]], "label": label, "n_observations": len(pos)}
        minimum = 1 if task == "infection" else 40
        if len(pos) >= minimum:
            vector = feature_vector(task, signal, start)
            class_rows.append({**info, **dict(zip(FEATURE_NAMES[task], vector))})
            if task == "replication" and rescue:
                manual = np.flatnonzero(data.annotation[pos, 3] == 1)
                manual_tp = data.time[pos[manual[0]]] - data.manifest["time_origin"] + 1 if label == 1 and len(manual) and historical else None
                intensity = data.features[columns["rescue_intensity"]].to_numpy(dtype=float)[pos]
                rescue_rows.append({"track_id": track_id, "label": label,
                    **rescue_features(signal, data.time[pos] - data.manifest["time_origin"] + 1, start, intensity, manual_tp)})
        hits = np.flatnonzero(data.annotation[pos, LABEL_COLUMN[task] + 1] == 1)
        if label != 1 or len(hits) != 1:
            continue
        manual = int(hits[0])
        if task == "infection":
            predicted = infection_event(signal)
            if predicted is not None:
                timing_rows.append({**info, "annotated_time_point": data.time[pos[manual]], "predicted_time_point": data.time[pos[predicted]], "evaluation": "fixed_heuristic"})
        elif len(pos) >= (40 if task == "replication" else 20) and manual >= start:
            base, timing = timing_features(task, signal, start)
            timing_rows.append({**info, "annotated_time_point": data.time[pos[manual]], "annotated_index": manual,
                "start_index": start, "base_index": base, "target_offset": manual - start - base,
                "_positions": pos, **dict(zip(TIMING_NAMES[task], timing))})
    return pd.DataFrame(class_rows), timing_rows, rescue_rows


def infection_event(spots):
    hits = np.flatnonzero(spots >= 2)
    if not len(hits):
        hits = np.flatnonzero(spots >= 1)
    return int(hits[0]) if len(hits) else None


def fit_timing(data, task, rows, output, folds, jobs):
    if task == "infection":
        frame = pd.DataFrame(rows)
        model = None
    else:
        if len(rows) < folds:
            raise ValueError(f"{task}: need at least {folds} positive tracks with valid single timing annotations.")
        frame = pd.DataFrame(rows)
        X = frame[TIMING_NAMES[task]].to_numpy(dtype=float)
        y = frame["target_offset"].to_numpy(dtype=float)
        offset = np.zeros(len(y))
        fold_ids = np.zeros(len(y), dtype=int)
        for fold, (train, test) in enumerate(KFold(folds, shuffle=True, random_state=42).split(X), 1):
            offset[test] = regressor(jobs).fit(X[train], y[train]).predict(X[test])
            fold_ids[test] = fold
        indices = frame["start_index"].to_numpy(int) + np.maximum(1, np.rint(frame["base_index"].to_numpy() + offset).astype(int))
        frame["predicted_time_point"] = [float(data.time[pos[idx]]) if idx < len(pos) else np.nan for pos, idx in zip(frame["_positions"], indices)]
        frame["fold"] = fold_ids
        frame["predicted_offset"] = offset
        frame["evaluation"] = "timing_model_out_of_fold_on_annotated_positives"
        frame = frame.drop(columns="_positions")
        model = regressor(jobs).fit(X, y)
    if frame.empty:
        return model, {"n_annotated": 0, "n_predicted": 0}
    frame["error_tp"] = frame["predicted_time_point"] - frame["annotated_time_point"]
    frame.to_csv(output / f"{task}_timing_predictions.csv", index=False)
    errors = frame["error_tp"].dropna().to_numpy()
    summary = {"n_annotated": len(frame), "n_predicted": len(errors), "coverage": len(errors) / len(frame)}
    if len(errors):
        summary.update({"mean_absolute_error_tp": float(np.abs(errors).mean()), "bias_tp": float(errors.mean()),
                        "within_1_tp": float((np.abs(errors) <= 1).mean()), "within_2_tp": float((np.abs(errors) <= 2).mean())})
    return model, summary


def fit(args):
    output = prepare_output(args.output, args.overwrite)
    columns = configured_columns(args)
    data = load_data(args.data, columns, training=True, infection_context=args.infection_context, time_origin=args.time_origin)
    for task in args.tasks:
        print(f"Building {task} training features...", flush=True)
        frame, timing_rows, rescue_rows = assemble_training(data, task, columns, args.replication_rescue, args.mode == "historical")
        if frame.empty:
            raise ValueError(f"No eligible annotated cells for {task}.")
        X = frame[FEATURE_NAMES[task]].to_numpy(dtype=float)
        y = frame["label"].to_numpy(dtype=int)
        frame.to_csv(output / f"{task}_training_features.csv", index=False)
        print(f"Fitting {task}: {len(y)} cells, {X.shape[1]} features, {args.folds}-fold CV...", flush=True)
        pred, prob, fold_ids, fold_metrics = cross_validate(X, y, args.folds, args.jobs)
        report = frame[["unique_identifier", "condition_index", "label"]].copy()
        report["fold"] = fold_ids
        report["base_prediction"] = pred
        report["base_probability"] = prob
        summary = {"task": task, "feature_names": FEATURE_NAMES[task], "base_classifier_cv": metrics(y, pred, prob), "fold_metrics": fold_metrics,
                   "validation_note": "Fixed previously selected features; cell-level CV, not independent validation of feature/model selection or plate generalization."}
        estimator = classifier(args.jobs).fit(X, y)
        summary["training_resubstitution"] = metrics(y, estimator.predict(X), estimator.predict_proba(X)[:, 1])
        timing_model, timing_summary = fit_timing(data, task, timing_rows, output, args.folds, args.jobs)
        summary["timing"] = timing_summary
        layer = None
        if rescue_rows:
            print("Estimating optional replication rescue rules...", flush=True)
            # The selected historical correction layer used 100-tree OOF forests.
            rescue_pred, _, _, _ = cross_validate(X, y, args.folds, args.jobs, trees=100)
            for row, predicted in zip(rescue_rows, rescue_pred):
                row["cv_prediction"] = int(predicted)
            layer = fit_rescue_rules(rescue_rows, columns["rescue_intensity"])
            layer["binning_mode"] = "annotation_adjusted_training_only" if args.mode == "historical" else "observed_early_max_tp_le_8"
            corrected = pred.copy()
            for i, row in enumerate(rescue_rows):
                if corrected[i] == 0 and apply_rescue(row, layer):
                    corrected[i] = 1
            report["posthoc_rescue_prediction_apparent"] = corrected
            summary["rescue_apparent_on_base_oof"] = metrics(y, corrected)
            summary["rescue_evaluation_note"] = "Rules/prototype fitted on these labels. This is descriptive apparent performance, NOT held-out rescue performance."
        if task == "infection":
            gated = pred.copy()
            gated[X[:, 4] < 3] = 0
            report["prediction_after_stretch_gate"] = gated
            summary["cv_after_stretch_gate"] = metrics(y, gated)
        report.to_csv(output / f"{task}_cv_predictions.csv", index=False)
        bundle = {"model": estimator, "task": task, "model_type": "random_forest", "feature_names": FEATURE_NAMES[task],
                  "n_features": X.shape[1], "n_training_tracks": len(y), "timing_offset_model": timing_model,
                  "timing_offset_feature_names": TIMING_NAMES.get(task, []), "replication_rescue_layer": layer,
                  "standalone_schema_version": 1, "signal_columns": columns, "time_origin": args.time_origin,
                  "prediction_mode": args.mode, "versions": versions(), "input_manifest": data.manifest,
                  "summary": summary}
        if task == "infection":
            bundle["feature_indices_0based"] = [0, 3, 6, 9, 12, 13]
        if task == "replication":
            bundle["base_feature_indices_0based"] = [51, 37, 78, 2, 108, 110]
            bundle["new_feature_name"] = "spot_strongest_single_frame_drop"
        if task == "export":
            bundle["signal_column_name"] = columns["export_signal"]
        joblib.dump(bundle, output / FILENAMES[task], compress=3)
        write_json(output / f"{task}_training_summary.json", summary)
        print(f"Saved {task}: CV {summary['base_classifier_cv']['confusion_matrix']}", flush=True)


def configured_columns(args):
    return {"spots": args.spots_column,
            "export_signal": args.export_signal_column if "export" in args.tasks else None,
            "rescue_intensity": args.rescue_intensity_column if args.replication_rescue and "replication" in args.tasks else None}


def prepare_output(path, overwrite=False):
    output = Path(path)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise ValueError(f"Output directory {output} is not empty. Use a fresh folder or --overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    return output


def predict(args):
    output = prepare_output(args.output, args.overwrite)
    bundles = {task: joblib.load(Path(args.models) / FILENAMES[task]) for task in args.tasks}
    columns = configured_columns(args)
    for task, bundle in bundles.items():
        if bundle.get("task") != task or bundle.get("feature_names") != FEATURE_NAMES[task]:
            raise ValueError(f"{task}: model task or feature order is incompatible.")
        if bundle.get("time_origin", args.time_origin) != args.time_origin:
            raise ValueError("Model and input --time-origin differ.")
        for role, name in bundle.get("signal_columns", {}).items():
            if columns.get(role) is not None and name is not None and columns[role] != name:
                raise ValueError(f"Column {role} differs from fitted model: {columns[role]} vs {name}.")
    if args.replication_rescue and not (bundles["replication"].get("replication_rescue_layer") or {}).get("enabled"):
        raise ValueError("Replication rescue requested but no enabled fitted layer is present.")
    data = load_data(args.data, columns, time_origin=args.time_origin)
    infection = np.full((len(data.features), 2), np.nan)
    replication = np.full_like(infection, np.nan)
    for task in args.tasks:
        print(f"Predicting {task} for {len(data.tracks)} tracks...", flush=True)
        bundle = bundles[task]
        historical = (args.mode or bundle.get("prediction_mode", "historical")) == "historical"
        X, starts = [], []
        for _, pos in data.tracks:
            start = 0 if task == "infection" else trim_start(infection[pos, 1], len(pos))
            starts.append(start)
            vector = feature_vector(task, track_signal(data, pos, columns, task), start)
            X.append(np.nan_to_num(vector, nan=0.0) if historical and task == "export" else vector)
        X = np.asarray(X)
        base = bundle["model"].predict(X).astype(int)
        probabilities = bundle["model"].predict_proba(X)[:, 1]
        annotation = np.full_like(infection, np.nan)
        rows = []
        for i, ((track_id, pos), start) in enumerate(zip(data.tracks, starts)):
            signal = track_signal(data, pos, columns, task)
            predicted = int(base[i])
            reason = ""
            early = np.nan
            if task == "infection" and X[i, 4] < 3:
                predicted = 0
            if task == "replication" and args.replication_rescue:
                intensity = data.features[columns["rescue_intensity"]].to_numpy(dtype=float)[pos]
                rescue_row = rescue_features(signal, data.time[pos] - args.time_origin + 1, start, intensity)
                early = rescue_row["early_spot_max"]
                if predicted == 0:
                    reason = apply_rescue(rescue_row, bundle["replication_rescue_layer"])
                    predicted = int(bool(reason))
            before_gate = predicted
            if task != "infection" and infection[pos[0], 0] != 1:
                predicted = 0
            if task == "export" and replication[pos[0], 0] != 1:
                predicted = 0
            annotation[pos, 0] = predicted
            event = None
            timing_status = "class_negative"
            if predicted:
                if task == "infection":
                    event = infection_event(signal)
                else:
                    base_time, timing = timing_features(task, signal, start, legacy_prediction=historical)
                    timing_model = bundle.get("timing_offset_model")
                    correction = timing_model.predict(timing[None, :])[0] if timing_model is not None else 0
                    event = start + max(1, int(np.rint(base_time + correction)))
                timing_status = "predicted" if event is not None and event < len(pos) else "outside_observed_track_or_no_event"
                if timing_status == "predicted":
                    annotation[pos[event], 1] = 1
                else:
                    event = None
            rows.append({"unique_identifier": track_id, "condition_index": data.condition[pos[0]],
                         "n_observations": len(pos), "base_probability": probabilities[i], "base_class": int(base[i]),
                         "class_before_upstream_gate": before_gate, "final_class": predicted,
                         "event_time_point": data.time[pos[event]] if event is not None else np.nan,
                         "event_input_row_0based": int(pos[event]) if event is not None else np.nan,
                         "timing_status": timing_status, "rescue_candidate": bool(reason),
                         "rescue_retained_after_gate": bool(reason) and predicted == 1, "rescue_reason": reason, "early_spot_max": early})
        if task == "infection":
            infection = annotation
        if task == "replication":
            replication = annotation
        pd.DataFrame(annotation, columns=[f"{task}_class", f"{task}_time_point"]).to_csv(output / f"{task}_annotation.csv", index=False)
        pd.DataFrame(rows).to_csv(output / f"{task}_track_predictions.csv", index=False)
        print(f"Saved {task}: {sum(r['final_class'] for r in rows)} positive tracks.", flush=True)
