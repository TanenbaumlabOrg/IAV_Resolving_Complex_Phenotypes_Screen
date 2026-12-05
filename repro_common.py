"""Shared runtime for the screen figure reproduction scripts.

The final pipeline modules are copied into an isolated output workspace. All
measurement and frozen-design inputs are resolved from one user-supplied data
folder, and the two HDF5 files are always opened read-only.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import runpy
import shutil
import sys
import time

# Keep native numerical libraries single-threaded by default. This avoids
# platform-specific worker-pipe failures in restricted validation hosts and
# prevents hidden oversubscription. Explicit ``--jobs`` still controls model
# classes that expose an n_jobs parameter.
for _variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_variable] = "1"


PACKAGE_DIR = Path(__file__).resolve().parent
PIPELINE_SOURCE = PACKAGE_DIR / "pipeline"
SUMMARY = "summary_with_condition_label_phenotype_prediction_rerun_psi"
def parser(figure):
    default_data_dir = os.environ.get("SCREEN_DATA_DIR")
    parser_ = argparse.ArgumentParser(
        description=f"Reproduce Figure {figure} from the supplied screen-data folder."
    )
    parser_.add_argument(
        "--data-dir",
        type=Path,
        default=Path(default_data_dir) if default_data_dir else None,
        required=default_data_dir is None,
        help="Folder containing HDF5/, frozen_design/, and reported_tables/.",
    )
    parser_.add_argument("--output", type=Path, required=True)
    parser_.add_argument("--jobs", type=int, default=1)
    parser_.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted run using intermediates in the same output folder.",
    )
    return parser_


class Run:
    def __init__(self, args, figure):
        self.args = args
        self.figure = figure
        self.package_dir = PACKAGE_DIR
        self.source = PACKAGE_DIR
        self.pipeline_source = PIPELINE_SOURCE
        self.data_dir = args.data_dir.resolve()
        self.design_dir = self.data_dir / "frozen_design"
        self.screen = self.data_dir / "HDF5/screen_analysis_export_final.h5"
        self.training = self.data_dir / "HDF5/training_input_bundle.h5"
        self.out = args.output.resolve()
        self.work = self.out / "workspace"
        self.required_outputs = []

        if sys.version_info[:2] != (3, 11):
            raise RuntimeError(
                f"This package requires Python 3.11; found {sys.version.split()[0]}."
            )
        for path in (self.data_dir, self.screen, self.training, self.design_dir):
            if not path.is_file():
                if path == self.data_dir or path == self.design_dir:
                    if path.is_dir():
                        continue
                raise FileNotFoundError(path)
        if not self.pipeline_source.is_dir():
            raise FileNotFoundError(self.pipeline_source)
        if self.out.exists() and any(self.out.iterdir()) and not args.resume:
            raise ValueError(f"Output folder is not empty: {self.out}")
        self.work.mkdir(parents=True, exist_ok=True)

    def prepare(self):
        os.environ["SCREEN_ANALYSIS_SUMMARY_GROUP"] = SUMMARY
        os.environ["MPLBACKEND"] = "Agg"
        os.environ["MPLCONFIGDIR"] = str(self.out / "matplotlib_config")
        os.environ["JOBLIB_TEMP_FOLDER"] = str(self.out / "joblib_temp")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = str(self.args.jobs)

        import tempfile

        tempfile.tempdir = str(self.out / "temp")
        Path(tempfile.tempdir).mkdir(exist_ok=True)

        import numpy as np

        if not hasattr(np, "trapz"):
            np.trapz = np.trapezoid

        shutil.copytree(
            self.pipeline_source,
            self.work / "pipeline",
            dirs_exist_ok=True,
        )

        designs = [
            (
                "downstream_condition_exclusions.csv",
                "data/downstream_condition_exclusions.csv",
            ),
            (
                "entry_reference_pool/locked_infection_correction_model.json",
                "artifacts/figure_2/tables/Locked_Infection_Correction_Model/locked_infection_correction_model.json",
            ),
            (
                "entry_reference_pool/selected_auxiliary_wells_hybrid_preferred.csv",
                "artifacts/figure_2/tables/Initial_Reference_Seed_Pool/selected_auxiliary_wells_hybrid_preferred.csv",
            ),
            (
                "entry_pool_validation/fold_manifest_repeat0.csv",
                "intermediate/reproducibility/design/entry_pool_validation/fold_manifest_repeat0.csv",
            ),
            (
                "entry_pool_validation/fold_manifest_repeat1.csv",
                "intermediate/reproducibility/design/entry_pool_validation/fold_manifest_repeat1.csv",
            ),
            (
                "entry_pool_validation/fold_manifest_repeat2.csv",
                "intermediate/reproducibility/design/entry_pool_validation/fold_manifest_repeat2.csv",
            ),
            (
                "entry_single_well_technical_exception_candidates.csv",
                "design/entry_single_well_technical_exception_candidates.csv",
            ),
        ]
        for source_name, destination_name in designs:
            source = self.design_dir / source_name
            if not source.is_file():
                raise FileNotFoundError(source)
            destination = self.work / destination_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

        (self.work / "data").mkdir(exist_ok=True)
        (self.work / "input_data").mkdir(exist_ok=True)
        (self.work / "plots").mkdir(exist_ok=True)
        sys.path.insert(0, str(self.work / "pipeline"))
        sys.path.insert(0, str(self.work))
        sys.dont_write_bytecode = True
        self._map_hdf5_inputs()
        self._guard_writes()
        os.chdir(self.work)

        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        original_classifier_fit = RandomForestClassifier.fit
        original_regressor_fit = RandomForestRegressor.fit
        jobs = self.args.jobs

        def limited_classifier_fit(model, *args, **kwargs):
            model.n_jobs = jobs
            return original_classifier_fit(model, *args, **kwargs)

        def limited_regressor_fit(model, *args, **kwargs):
            model.n_jobs = jobs
            return original_regressor_fit(model, *args, **kwargs)

        RandomForestClassifier.fit = limited_classifier_fit
        RandomForestRegressor.fit = limited_regressor_fit

    def _map_hdf5_inputs(self):
        import h5py

        original = h5py.File
        mapping = {
            str((self.work / "data/screen_analysis_export_final.h5").resolve()).lower(): self.screen,
            str((self.work / "input_data/training_input_bundle.h5").resolve()).lower(): self.training,
        }

        def mapped(name, mode="r", *args, **kwargs):
            if isinstance(name, (str, os.PathLike)):
                key = str(Path(name).resolve()).lower()
                if key in mapping:
                    if mode != "r":
                        raise PermissionError("Input HDF5 files are read-only.")
                    name = mapping[key]
                elif mode != "r" and not Path(name).resolve().is_relative_to(self.out):
                    raise PermissionError(f"HDF5 write outside output folder: {name}")
            return original(name, mode, *args, **kwargs)

        h5py.File = mapped

    def _guard_writes(self):
        allowed = self.out

        def check(path):
            if isinstance(path, (str, bytes, os.PathLike)):
                resolved = Path(os.fsdecode(path)).resolve()
                if not resolved.is_relative_to(allowed):
                    raise PermissionError(f"Write outside output folder: {resolved}")

        def audit(event, args):
            if event == "open":
                path, mode, flags = args
                writing = (
                    isinstance(mode, str) and any(character in mode for character in "wax+")
                ) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                if writing:
                    check(path)
            elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime"}:
                check(args[0])
            elif event in {"os.rename", "os.replace"}:
                check(args[0])
                check(args[1])
            elif event in {"subprocess.Popen", "os.system"}:
                raise PermissionError("External processes are disabled during reproduction.")

        sys.addaudithook(audit)

    def load(self, relative, name=None):
        path = self.work / "pipeline" / Path(relative).name
        module_name = name or path.stem
        if module_name in sys.modules:
            return sys.modules[module_name]
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    def execute(self, relative):
        path = self.work / "pipeline" / Path(relative).name
        return runpy.run_path(str(path), run_name="__main__")

    def step(self, title, intent, function):
        print(f"\n{title}: {intent}", flush=True)
        started = time.monotonic()
        value = function()
        print(f"Completed in {time.monotonic() - started:.1f} s", flush=True)
        return value

    def attempt(self, title, intent, function):
        """All manuscript stages are required; failures stop the run."""
        return self.step(title, intent, function)

    def save_table(self, frame, relative):
        path = self.work / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        return path

    def warn(self, text):
        print(f"Note: {text}", flush=True)

    def require_outputs(self, *relative_paths):
        self.required_outputs.extend(str(Path(path)) for path in relative_paths)

    def finish(self):
        """Confirm that every output declared by the figure script exists."""
        missing = [
            relative
            for relative in dict.fromkeys(self.required_outputs)
            if not (self.work / relative).exists()
        ]
        if missing:
            formatted = "\n".join(f"- {path}" for path in missing)
            raise FileNotFoundError("Required outputs were not generated:\n" + formatted)
        print(
            f"\nFigure {self.figure} reproduction completed: {self.out}",
            flush=True,
        )


def launch(figure, run_function):
    args = parser(figure).parse_args()
    run = Run(args, figure)
    run.prepare()
    run_function(run)
    run.finish()
