"""Portable command-line interfaces; no interactive prompts or absolute paths."""
import argparse
import warnings
from features import DEFAULT_COLUMNS
from workflow import fit, predict


def parser(training):
    result = argparse.ArgumentParser(description="Fit classifiers and timing models." if training else "Predict phenotype classes and event times sequentially.")
    result.add_argument("--data", required=True, help="Measurement CSV directory or training_input_bundle.h5")
    result.add_argument("--output", required=True, help="A new output directory")
    result.add_argument("--tasks", nargs="+", choices=["infection", "replication", "export"], default=["infection", "replication", "export"])
    result.add_argument("--replication-rescue", action="store_true", help="Fit/apply the optional binned replication correction")
    result.add_argument("--time-origin", type=int, choices=[0, 1], default=1, help="Index of first acquisition time point (supplied data: 1)")
    result.add_argument("--spots-column", default=DEFAULT_COLUMNS["spots"])
    result.add_argument("--export-signal-column", default=DEFAULT_COLUMNS["export_signal"])
    result.add_argument("--rescue-intensity-column", default=DEFAULT_COLUMNS["rescue_intensity"])
    result.add_argument("--overwrite", action="store_true", help="Allow writing into an existing output directory")
    result.add_argument("--mode", choices=["consistent", "historical"], default="historical" if training else None,
                        help="Reproduce selected historical models (default), or use consistent fit/predict preprocessing")
    if training:
        result.add_argument("--folds", type=int, default=5)
        result.add_argument("--jobs", type=int, default=-1)
        result.add_argument("--infection-context", choices=["supplied", "manual"], default="supplied",
                            help="Training crop markers: supplied infection_annotation (original fits) or annotation_manual columns 1/2")
    else:
        result.add_argument("--models", required=True, help="Directory containing the three model bundles")
    return result


def main(training):
    command = parser(training)
    args = command.parse_args()
    args.tasks = [task for task in ["infection", "replication", "export"] if task in args.tasks]
    if args.replication_rescue and "replication" not in args.tasks:
        command.error("--replication-rescue requires the replication task")
    if training and args.folds < 2:
        command.error("--folds must be at least 2")
    if not training and args.tasks != ["infection", "replication", "export"][:len(args.tasks)]:
        command.error("Prediction must include upstream tasks: infection; infection replication; or all three")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        (fit if training else predict)(args)


def fit_main():
    main(True)


def predict_main():
    main(False)
