"""Centralized, environment-variable-driven data path configuration.

Set `ECG_DATA_DIR` (or individual overrides below) in your environment or `.env` file
before running training (`main.py`) or evaluation (`evaluate.py`).
"""

import os


def _env_dir(var_name: str, default: str) -> str:
    value = os.environ.get(var_name, default)
    if value and not value.endswith("/"):
        value += "/"
    return value


# Root directory containing de-identified CSVs and ECG waveform arrays
DATA_DIR = _env_dir("ECG_DATA_DIR", "./data/")
HEADPATH = _env_dir("ECG_HEADPATH", DATA_DIR)
DEIDPATH = _env_dir("ECG_DEIDPATH", DATA_DIR)
DEIDPATH_NFS = _env_dir("ECG_DEIDPATH_NFS", DEIDPATH)
FILEPATH = _env_dir("ECG_FILEPATH", os.path.join(DATA_DIR, "interim"))
SOURCEPATH = _env_dir("ECG_SOURCEPATH", DATA_DIR)

# Canonical CSV filenames (override via env vars if your filenames differ)
METADATA_DEFAULT_CSV = os.environ.get("ECG_METADATA_CSV", "ecg_metadata.csv")
METADATA_SURROGATE_CSV = os.environ.get("ECG_METADATA_SURROGATE_CSV", "ecg_metadata_surrogates.csv")
FOLLOW_UP_CSV = os.environ.get("ECG_FOLLOW_UP_CSV", "follow_up.csv")
TABULAR_FULL_CSV = os.environ.get("ECG_TABULAR_CSV", "tabular_features.csv")
ICI_DAYS_SINCE_CSV = os.environ.get("ECG_ICI_DAYS_SINCE_CSV", "ici_days_since.csv")
NO_DATE_PAT_CSV = os.environ.get("ECG_NO_DATE_PAT_CSV", "no_date_patients.csv")
TRASTUZUMAB_PTS_CSV = os.environ.get("ECG_TRASTUZUMAB_PTS_CSV", "trastuzumab_patients.csv")

LABELS_DEFAULT_CSV = os.environ.get("ECG_LABELS_CSV", "labels.csv")
LABELS_SURROGATE_CSV = os.environ.get("ECG_LABELS_SURROGATE_CSV", "labels_surrogates.csv")
LABELS_MORTALITY_CSV = os.environ.get("ECG_LABELS_MORTALITY_CSV", "labels_mortality.csv")
LABELS_FIRST_CANCER_CSV = os.environ.get("ECG_LABELS_FIRST_CANCER_CSV", "labels_first_cancer.csv")

# Subdirectories relative to HEADPATH
ECG_NPY_SUBDIR = os.environ.get("ECG_NPY_SUBDIR", "ecg_waveforms")
PRECOMPUTED_LABELS_SUBDIR = os.environ.get("ECG_PRECOMPUTED_LABELS_SUBDIR", "precomputed_labels")
PRECOMPUTED_SPLITS_SUBDIR = os.environ.get("ECG_PRECOMPUTED_SPLITS_SUBDIR", "precomputed_splits")
CALIBRATION_PLOTS_SUBDIR = os.environ.get("ECG_CALIBRATION_PLOTS_SUBDIR", "calibration_plots")
