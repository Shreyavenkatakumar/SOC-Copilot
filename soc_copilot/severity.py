"""Triage priority: a rank among alerts, not a probability of attack."""

import numpy as np

from soc_copilot import config


def assign_severity(scores, block_ids) -> np.ndarray:
    """Top 1% CRITICAL, next 4% HIGH, next 15% MEDIUM, rest LOW.

    Pass alerts only. Equal scores are ordered by BlockId.
    """
    scores = np.asarray(scores, dtype=float)
    total = scores.size
    labels = np.full(total, "LOW", dtype=object)
    if total == 0:
        return labels
    rank = np.empty(total, dtype=int)
    rank[np.lexsort((np.asarray(block_ids).astype(str), -scores))] = np.arange(total)
    share = 0.0
    previous_end = 0
    for name, size in config.SEVERITY_SHARES.items():
        share += size
        end = max(previous_end + 1, int(np.ceil(share * total)))
        labels[(rank >= previous_end) & (rank < end)] = name
        previous_end = end
    return labels
