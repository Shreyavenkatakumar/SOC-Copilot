"""Combine the two scores. The weight and threshold never see the test split."""

import logging

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.isotonic import IsotonicRegression

from soc_copilot import config

log = logging.getLogger(__name__)


def _candidates(if_score: np.ndarray, ae_score: np.ndarray, truth: np.ndarray) -> pd.DataFrame:
    """Metrics for every weight (step 0.05) and threshold (step 0.001)."""
    thresholds = np.round(np.arange(0, 1.0005, 0.001), 4)
    positives = int(truth.sum())
    negatives = len(truth) - positives
    frames = []
    for weight in np.round(np.arange(0, 1.025, 0.05), 4):
        score = weight * if_score + (1 - weight) * ae_score
        order = np.argsort(score, kind="mergesort")
        found = np.concatenate([[0], np.cumsum(truth[order])])
        start = np.searchsorted(score[order], thresholds, side="left")
        predicted = len(truth) - start
        tp = positives - found[start]
        fp = predicted - tp

        recall = tp / positives
        fpr = fp / negatives
        precision = np.divide(tp, predicted, out=np.zeros(len(tp)), where=predicted > 0)
        prior = config.DATASET_PREVALENCE
        denominator = recall * prior + fpr * (1 - prior)
        adjusted = np.divide(recall * prior, denominator, out=np.zeros(len(tp)), where=denominator > 0)

        def f_beta(p, beta):
            d = beta**2 * p + recall
            return np.divide((1 + beta**2) * p * recall, d, out=np.zeros(len(tp)), where=d > 0)

        frames.append(
            pd.DataFrame(
                {
                    "if_weight": weight,
                    "threshold": thresholds,
                    "recall": recall.round(6),
                    "fpr": fpr.round(6),
                    "f1": f_beta(precision, 1).round(6),
                    "f2": f_beta(precision, 2).round(6),
                    "f1_adjusted": f_beta(adjusted, 1).round(6),
                    "f2_adjusted": f_beta(adjusted, 2).round(6),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def choose(candidates: pd.DataFrame) -> dict:
    """Best adjusted F2 with recall >= 0.95 and a low false positive rate."""
    for ceiling in config.FPR_CEILINGS:
        eligible = candidates[(candidates["recall"] >= config.RECALL_FLOOR) & (candidates["fpr"] <= ceiling)]
        if not eligible.empty:
            order = ["f2_adjusted", "f2", "recall", "threshold"]
            break
    else:
        eligible = candidates[candidates["recall"] >= config.FALLBACK_RECALL_FLOOR]
        order = ["f1_adjusted", "f1", "recall", "threshold"]
    if eligible.empty:
        raise ValueError("No weight and threshold reach the minimum recall")
    return eligible.sort_values(order, ascending=[False, False, False, True]).iloc[0].to_dict()


def fuse(scores: pd.DataFrame) -> pd.DataFrame:
    """Calibrate on one split, choose on another, then apply to every block."""
    calibration = scores[scores["split"] == "calibration"]
    selection = scores[scores["split"] == "selection"]
    truth = (calibration["Label"] == "Anomaly").astype(int)
    calibrators = {
        name: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(calibration[name], truth)
        for name in ("if_score", "ae_score")
    }
    best = choose(
        _candidates(
            calibrators["if_score"].predict(selection["if_score"]),
            calibrators["ae_score"].predict(selection["ae_score"]),
            (selection["Label"] == "Anomaly").astype(int).to_numpy(),
        )
    )
    weight, threshold = float(best["if_weight"]), float(best["threshold"])
    score = weight * calibrators["if_score"].predict(scores["if_score"]) + (1 - weight) * calibrators[
        "ae_score"
    ].predict(scores["ae_score"])
    config.FUSION.parent.mkdir(parents=True, exist_ok=True)
    dump({"if_weight": weight, "threshold": threshold, "calibrators": calibrators}, config.FUSION)
    log.info("Fusion: IF weight %.2f, AE weight %.2f, threshold %.3f", weight, 1 - weight, threshold)
    return scores.assign(fusion_score=score, fusion_prediction=np.where(score >= threshold, "Anomaly", "Normal"))
