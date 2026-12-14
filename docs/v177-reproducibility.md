# Reproducing the frozen V177 notebook

[Back to EchoGuard](../README.md)

The private archive contains the final notebook and the historical build inputs. The notebook previously executed from official raw data and produced the exact frozen V177 CSV. The commands below apply to the private archive. This GitHub checkout contains the portfolio documentation. The executable notebook, source dependencies and data remain in the authorized archive.

## Environments

The archived run used macOS Apple Silicon and Python 3.12.16. Use the existing environments if you have them. To recreate the two environments in a checkout with the lock files, use an Apple Silicon Python 3.12.16 interpreter:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-main.lock.txt
.venv/bin/python -m ipykernel install --user --name echoguard

python3.12 -m venv "$HOME/.venvs/echoguard-rocket"
"$HOME/.venvs/echoguard-rocket/bin/python" -m pip install -r configs/requirements-xgboost.lock.txt
```

The archived main lockfile covers raw extraction and notebook execution, including CatBoost 1.2.10, LightGBM 4.7.0, NumPy 2.5.5 and SciPy 1.18.1. The archived Rocket plus XGBoost lockfile covers aeon 1.6.0 (MiniRocket), XGBoost 3.4.1, NumPy 2.3.5 and SciPy 1.17.1. Key versions in the existing Rocket environment were verified. The main versions are from the checked-in lock and historical run report. Fresh installation and cross-platform parity remain unverified.

## Authorized data

Obtain permission and the original files through the [official Deep.Lab Track 3 challenge](https://deeplab.ai-univ-paris8.fr/competitions/rehact-track-3-radar-sans-contact-activites-quotidiennes-et-chutes-mx9i6v6h). Retain the supplied metadata and submission template byte for byte. The pipeline expects this layout under `ECHOGUARD_DATA_DIR`:

```text
data/
  radar_params.json
  sample_submission.csv
  train/
    metadata.csv
    radar/<sample_id>.npy
  test/
    metadata.csv
    radar/<sample_id>.npy
```

## Run the archived notebook

From the archive checkout root, set the data directory and the two executable paths. Adjust the paths if your environments or data are elsewhere.

```sh
export ECHOGUARD_DATA_DIR="$PWD/data"
export ECHOGUARD_MAIN_PYTHON="$PWD/.venv/bin/python"
export ECHOGUARD_ROCKET_PYTHON="$HOME/.venvs/echoguard-rocket/bin/python"
run_dir="$(mktemp -d "$PWD/outputs/notebooks/v177-rerun.XXXXXX")"
export ECHOGUARD_NOTEBOOK_OUTPUT="$run_dir/v177_final_reproduced.csv"

"$ECHOGUARD_MAIN_PYTHON" -m nbconvert --to notebook --execute \
  outputs/notebooks/EchoGuard_V177_FINAL.ipynb \
  --output EchoGuard_V177_rerun.ipynb --output-dir "$run_dir" \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=echoguard

shasum -a 256 "$ECHOGUARD_NOTEBOOK_OUTPUT"
```

Expected SHA-256 of the local frozen and reproduced V177 CSV:

```text
21fcb78218e6857b01c4818f8d153bd88e1a48168919e9279321dcede2deeaec
```

The notebook reconstructs features and parent predictions in an isolated temporary workspace before running V177 inference, the 27-fold internal analysis and attribution checks. The output directory above keeps re-execution separate from the frozen artifacts. The checksum verifies local prediction parity; platform-side bytes were not independently downloaded for hashing.

## Rebuild the notebook source

The archived builder (`scripts/build_v177_final.py`) requires the following inputs in the private archive:

- `outputs/notebooks/EchoGuard_V100_FINAL.ipynb` and `outputs/notebooks/EchoGuard_V100_FINAL_verified.ipynb`
- `outputs/submission_v100_separate/submission.csv` and `outputs/submission_v177_tempered_evidence/submission.csv`
- Local transitive source dependencies referenced by the V100 notebook and V177 modules

With those files available, `.venv/bin/python scripts/build_v177_final.py` builds `outputs/notebooks/EchoGuard_V177_FINAL.ipynb`. Use a separate private checkout if a notebook already exists at that path. The builder protects the existing draft. Rebuilding V100 itself additionally requires its prior notebooks, training metadata and the private validation-assignment manifest. Those historical dependencies mean a fresh clone alone cannot rebuild V177.

Keep recordings, metadata, fold assignments, trained weights, features, predictions and rendered case studies in the authorized private environment.
