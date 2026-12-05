"""Run the final screen reproduction from a separately downloaded data folder."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


REQUIRED_DATA_FILES = (
    "HDF5/screen_analysis_export_final.h5",
    "HDF5/training_input_bundle.h5",
    "frozen_design/downstream_condition_exclusions.csv",
    "frozen_design/entry_reference_pool/locked_infection_correction_model.json",
    "frozen_design/entry_reference_pool/selected_auxiliary_wells_hybrid_preferred.csv",
    "frozen_design/entry_pool_validation/fold_manifest_repeat0.csv",
    "frozen_design/entry_pool_validation/fold_manifest_repeat1.csv",
    "frozen_design/entry_pool_validation/fold_manifest_repeat2.csv",
    "frozen_design/entry_single_well_technical_exception_candidates.csv",
)


def validate_data_dir(data_dir: Path) -> None:
    missing = [relative for relative in REQUIRED_DATA_FILES if not (data_dir / relative).is_file()]
    if missing:
        formatted = "\n".join(f"- {relative}" for relative in missing)
        raise FileNotFoundError(
            f"The screen-data folder is incomplete: {data_dir}\n{formatted}"
        )


def parse_args() -> argparse.Namespace:
    default_data_dir = os.environ.get("SCREEN_DATA_DIR")
    parser = argparse.ArgumentParser(
        description="Reproduce the final quantitative manuscript figures."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(default_data_dir) if default_data_dir else None,
        required=default_data_dir is None,
        help="Path to the separately downloaded Screen_Data folder.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--figures",
        type=int,
        nargs="+",
        choices=range(1, 6),
        default=[1, 2, 3, 4, 5],
        help="Figures to reproduce; defaults to all five.",
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Validate the data-folder layout and exit without running analyses.",
    )
    args = parser.parse_args()
    if not args.check_data and args.output_dir is None:
        parser.error("--output-dir is required unless --check-data is used")
    return args


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    validate_data_dir(data_dir)
    print(f"Validated screen data: {data_dir}", flush=True)
    if args.check_data:
        return

    repository = Path(__file__).resolve().parent
    output_root = args.output_dir.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    failures: list[int] = []
    for figure in args.figures:
        output = output_root / f"figure_{figure}"
        command = [
            sys.executable,
            str(repository / f"reproduce_figure_{figure}.py"),
            "--data-dir",
            str(data_dir),
            "--output",
            str(output),
            "--jobs",
            str(args.jobs),
        ]
        if args.resume:
            command.append("--resume")
        print(f"\n=== Figure {figure} ===", flush=True)
        result = subprocess.run(command, check=False)
        if result.returncode:
            failures.append(figure)
    if failures:
        raise SystemExit(f"Failed figure scripts: {failures}")
    print(f"\nCompleted figures: {', '.join(map(str, args.figures))}", flush=True)


if __name__ == "__main__":
    main()
