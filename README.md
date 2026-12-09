# Screen analysis reproduction code

This repository contains only the final executable analysis and figure
reproduction code. Measurement data, frozen numerical specifications and
reported supplementary tables are distributed separately in the
`Screen_Data` folder. Manuscript documents, assembled figure PDFs, microscopy
images, exploratory analyses and superseded analysis versions are not included.

The corresponding data deposit is available from
[BioStudies BioImages (S-BIAD4542)](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD4542?key=e0fa9f5b-25fc-49ab-8d34-5b2c3c698096).

## 1. Download the data

Download the data from
[BioStudies BioImages (S-BIAD4542)](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD4542?key=e0fa9f5b-25fc-49ab-8d34-5b2c3c698096)
and unpack it. Its top-level layout must be:

```text
Screen_Data/
  HDF5/
    screen_analysis_export_final.h5
    training_input_bundle.h5
  frozen_design/
  reported_tables/
  documentation/
```

The folder may be placed anywhere. Supply its location with `--data-dir`; no
source file needs to be edited.

## 2. Create the environment

The reviewed runtime is CPython 3.11.15. Using Conda:

```powershell
conda env create -f environment.yml
conda activate screen-reproduction
```

Alternatively, create a Python 3.11 environment and install
`requirements.txt`.

## 3. Validate the data path

```powershell
python reproduce.py --data-dir "C:\path\to\Screen_Data" --check-data
```

The path can instead be stored in the `SCREEN_DATA_DIR` environment variable.

## 4. Reproduce the analysis

Run all five figures:

```powershell
python reproduce.py `
  --data-dir "C:\path\to\Screen_Data" `
  --output-dir "C:\path\to\screen_outputs"
```

Run selected figures:

```powershell
python reproduce.py `
  --data-dir "C:\path\to\Screen_Data" `
  --output-dir "C:\path\to\screen_outputs" `
  --figures 2 5
```

Use `--resume` only to continue an interrupted run in the same output folder.
`--jobs 1` is the portable default; a larger value may be supplied on an
unrestricted workstation.

Monte Carlo calculations use declared deterministic streams. The predefined
single-replicate entry exceptions use condition-keyed streams so their
empirical p-values are identical whether entry is reproduced alone or together
with the later phenotypes.

## Outputs

Each requested figure receives its own output folder. Generated numerical data
are organized below `workspace/artifacts`, `workspace/intermediate` and
`workspace/analysis`; rendered panels are below the corresponding `figures`
directories and panel source tables below `tables`. A successful run writes
only after each figure script confirms that its declared outputs were created.

The code reproduces quantitative plots and tables derived from the supplied
HDF5 files. Microscopy panels, schematics, experimental validation panels and
final Illustrator assembly are outside this repository's scope.
