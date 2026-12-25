"""Paths and settings. Every number that affects results is defined here."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _directory(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable) or default)


RAW_DIR = _directory("SOC_COPILOT_RAW_DIR", ROOT / "data" / "raw")
PROCESSED_DIR = _directory("SOC_COPILOT_PROCESSED_DIR", ROOT / "data" / "processed")
OUTPUT_DIR = _directory("SOC_COPILOT_OUTPUT_DIR", ROOT / "outputs")
RESULTS_DIR = _directory("SOC_COPILOT_RESULTS_DIR", ROOT / "results")

HDFS_LOG = RAW_DIR / "HDFS.log"
LABELS = RAW_DIR / "anomaly_label.csv"
DRAIN3_CONFIG = Path(__file__).resolve().parent / "drain3.ini"

PARSED_LOGS = PROCESSED_DIR / "parsed_logs.csv"
TEMPLATES = PROCESSED_DIR / "templates.json"
FEATURES = PROCESSED_DIR / "features.csv"
TIMELINE = PROCESSED_DIR / "timeline.csv"
SPLIT = PROCESSED_DIR / "split.csv"

SCALER = OUTPUT_DIR / "scaler.joblib"
IFOREST = OUTPUT_DIR / "isolation_forest.joblib"
AUTOENCODER = OUTPUT_DIR / "autoencoder.keras"
AUTOENCODER_META = OUTPUT_DIR / "autoencoder.joblib"
FUSION = OUTPUT_DIR / "fusion.joblib"
PREDICTIONS = OUTPUT_DIR / "predictions.csv"

METRICS = RESULTS_DIR / "metrics.json"

SEED = 42

# Split: 80% of normal blocks train the models. The other normal blocks and all
# anomalies are divided into calibration / selection / test. Anomalies move in
# whole 10-minute groups so that one burst cannot sit in two splits.
TRAIN_RATIO = 0.8
HOLDOUT_SHARES = {"calibration": 0.4, "selection": 0.3, "test": 0.3}
ANOMALY_GROUP_MINUTES = 10

ISOLATION_FOREST = {
    "n_estimators": 200,
    "max_samples": 0.5,
    "max_features": 1.0,
    "bootstrap": False,
    "random_state": SEED,
    "n_jobs": -1,
}

AUTOENCODER_LAYERS = [32, 16, 8]
AUTOENCODER_EPOCHS = 50
AUTOENCODER_BATCH = 256
AUTOENCODER_PATIENCE = 5
AUTOENCODER_TRAIN_ANOMALY_RATE = 0.03  # threshold = 97th percentile of training error

# Fusion search, run on the selection split only.
RECALL_FLOOR = 0.95
FPR_CEILINGS = (0.005, 0.01, 0.02)
FALLBACK_RECALL_FLOOR = 0.90
DATASET_PREVALENCE = 16_838 / 575_061

# Severity: share of alerts, highest score first. The rest are LOW.
SEVERITY_SHARES = {"CRITICAL": 0.01, "HIGH": 0.04, "MEDIUM": 0.15}
