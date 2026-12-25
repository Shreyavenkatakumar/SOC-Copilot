import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from soc_copilot import config
from soc_copilot.evaluate import metrics, unseen_vector_rule
from soc_copilot.features import block_features
from soc_copilot.fusion import choose, fuse
from soc_copilot.severity import assign_severity
from soc_copilot.split import build_split


def blocks(normal=1000, anomaly=200):
    total = normal + anomaly
    start = pd.Timestamp("2008-11-09")
    return pd.DataFrame(
        {
            "BlockId": [f"blk_{i}" for i in range(total)],
            "Label": ["Normal"] * normal + ["Anomaly"] * anomaly,
            "first_seen": [start + pd.Timedelta(minutes=i) for i in range(total)],
        }
    )


class SplitTests(unittest.TestCase):
    def test_training_blocks_are_all_normal(self):
        result = build_split(blocks())
        self.assertEqual(set(result.loc[result["split"] == "train", "Label"]), {"Normal"})
        self.assertEqual((result["split"] == "train").sum(), 800)

    def test_anomalies_from_one_time_group_stay_together(self):
        result = build_split(blocks())
        anomalies = result[result["Label"] == "Anomaly"]
        groups = anomalies.groupby(anomalies["first_seen"].dt.floor("10min"))["split"].nunique()
        self.assertEqual(groups.max(), 1)

    def test_same_input_gives_same_split(self):
        self.assertEqual(build_split(blocks())["split"].tolist(), build_split(blocks())["split"].tolist())

    def test_needs_both_classes(self):
        with self.assertRaises(ValueError):
            build_split(blocks(anomaly=0))


class FeatureTests(unittest.TestCase):
    def test_counts_per_block(self):
        logs = pd.DataFrame(
            {
                "BlockId": ["a", "a", "b", None],
                "Timestamp": ["081109203500", "081109203510", "081109203600", "081109203600"],
                "Level": ["INFO", "WARN", "FATAL", "INFO"],
                "Component": ["x", "y", "x", "x"],
                "EventId": ["E1", "E2", "E1", "E1"],
            }
        )
        features, timeline = block_features(logs)
        a, b = features.set_index("BlockId").loc["a"], features.set_index("BlockId").loc["b"]
        self.assertEqual((a["total_log_events"], a["time_duration_seconds"], a["warn_count"]), (2, 10, 1))
        self.assertEqual((b["other_count"], b["tmpl_E1_count"], b["tmpl_E2_count"]), (1, 1, 0))
        self.assertEqual(len(timeline), 2)


class FusionTests(unittest.TestCase):
    def scores(self):
        frame = build_split(blocks())
        anomaly = (frame["Label"] == "Anomaly").to_numpy()
        noise = np.random.default_rng(0).random(len(frame))
        return frame.assign(if_score=anomaly * 0.6 + noise * 0.3, ae_score=anomaly * 0.6 + noise * 0.3)

    def test_test_blocks_do_not_change_the_choice(self):
        base = self.scores()
        changed = base.copy()
        changed.loc[changed["split"] == "test", ["if_score", "ae_score"]] = 0.0
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(config, "FUSION", Path(folder) / "f.joblib"):
            first, second = fuse(base), fuse(changed)
        keep = base["split"] != "test"
        np.testing.assert_array_equal(first.loc[keep, "fusion_score"], second.loc[keep, "fusion_score"])
        np.testing.assert_array_equal(first.loc[keep, "fusion_prediction"], second.loc[keep, "fusion_prediction"])

    def test_fails_when_recall_is_unreachable(self):
        empty = pd.DataFrame({"recall": [0.1], "fpr": [0.0], "f1": [0], "f2": [0],
                              "f1_adjusted": [0], "f2_adjusted": [0], "threshold": [0.5]})
        with self.assertRaises(ValueError):
            choose(empty)


class SeverityTests(unittest.TestCase):
    def test_band_sizes(self):
        labels = assign_severity(np.arange(1000), np.arange(1000))
        counts = pd.Series(labels).value_counts().to_dict()
        self.assertEqual(counts, {"LOW": 800, "MEDIUM": 150, "HIGH": 40, "CRITICAL": 10})
        self.assertEqual(labels[999], "CRITICAL")

    def test_no_alerts(self):
        self.assertEqual(len(assign_severity([], [])), 0)


class EvaluationTests(unittest.TestCase):
    def test_metrics_from_known_counts(self):
        truth = np.array([True, True, False, False])
        result = metrics(truth, np.array([True, False, True, False]))
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["f1"], 0.5)

    def test_baseline_flags_only_unseen_template_mixes(self):
        features = pd.DataFrame({"BlockId": list("abc"), "tmpl_E1_count": [1, 1, 2]})
        rule = unseen_vector_rule(features, np.array([True, False, False]))
        self.assertEqual(rule.tolist(), [False, False, True])


if __name__ == "__main__":
    unittest.main()
