"""Score every method on the same test blocks and write results/metrics.json."""

import json
import logging

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

from soc_copilot import config
from soc_copilot.features import feature_columns, load_features
from soc_copilot.severity import assign_severity

log = logging.getLogger(__name__)


def unseen_vector_rule(features: pd.DataFrame, is_train: np.ndarray) -> np.ndarray:
    """Baseline without machine learning: flag a block whose mix of event
    templates never occurred among the normal training blocks."""
    columns = [c for c in feature_columns(features) if c.startswith("tmpl_")]
    key = pd.util.hash_pandas_object(features[columns].astype(int), index=False)
    return (~key.isin(set(key[is_train]))).to_numpy()


def metrics(truth: np.ndarray, predicted: np.ndarray, score: np.ndarray | None = None) -> dict:
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(truth, predicted, labels=[False, True]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prior = config.DATASET_PREVALENCE
    denominator = recall * prior + fpr * (1 - prior)
    result = {
        "accuracy": (tp + tn) / len(truth),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_rate": fpr,
        "precision_at_dataset_prevalence": recall * prior / denominator if denominator else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
    if score is not None:
        result["roc_auc"] = float(roc_auc_score(truth, score))
        result["pr_auc"] = float(average_precision_score(truth, score))
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()}


def evaluate(scores: pd.DataFrame) -> dict:
    features = load_features()
    test = (scores["split"] == "test").to_numpy()
    truth = (scores.loc[test, "Label"] == "Anomaly").to_numpy()

    models = {
        name: metrics(truth, (scores.loc[test, f"{key}_prediction"] == "Anomaly").to_numpy(),
                      scores.loc[test, f"{key}_score"].to_numpy())
        for name, key in (("isolation_forest", "if"), ("autoencoder", "ae"), ("fusion", "fusion"))
    }
    rule = unseen_vector_rule(features, (scores["split"] == "train").to_numpy())
    models["rule_without_ml"] = metrics(truth, rule[test])

    alerts = scores[test & (scores["fusion_prediction"] == "Anomaly").to_numpy()]
    bands = assign_severity(alerts["fusion_score"], alerts["BlockId"])
    severity = {
        band: {
            "alerts": int((bands == band).sum()),
            "true_anomaly_share": round(float((alerts.loc[bands == band, "Label"] == "Anomaly").mean()), 6),
        }
        for band in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
        if (bands == band).any()
    }

    counts = scores.groupby(["split", "Label"]).size().unstack(fill_value=0)
    fusion = load(config.FUSION)
    with open(config.TEMPLATES, encoding="utf-8") as handle:
        parsing = json.load(handle)
    report = {
        "data": {
            "log_lines": parsing["lines_read"],
            "templates": len(parsing["templates"]),
            "blocks": int(len(scores)),
            "features": len(feature_columns(features)),
            "split": {name: {k: int(v) for k, v in row.items()} for name, row in counts.iterrows()},
        },
        "fusion": {"if_weight": fusion["if_weight"], "threshold": fusion["threshold"]},
        "test": models,
        "severity_on_test": severity,
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.METRICS, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    for name, values in models.items():
        log.info("%-18s P %.4f  R %.4f  F1 %.4f", name, values["precision"], values["recall"], values["f1"])
    return report
