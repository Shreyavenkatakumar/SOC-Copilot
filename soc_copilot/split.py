"""The one train / calibration / selection / test split used everywhere."""

import hashlib
import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from soc_copilot import config

log = logging.getLogger(__name__)


def _assign_groups(sizes: pd.Series) -> dict:
    """Give each time group to the split furthest below its target share."""
    total = float(sizes.sum())
    targets = {name: total * share for name, share in config.HOLDOUT_SHARES.items()}
    filled = dict.fromkeys(targets, 0.0)
    assigned = {}
    for bucket, size in sizes.items():
        name = min(
            targets,
            key=lambda n: (-(targets[n] - filled[n]), hashlib.sha256(f"{n}{bucket}".encode()).hexdigest()),
        )
        assigned[bucket] = name
        filled[name] += float(size)
    return assigned


def build_split(blocks: pd.DataFrame) -> pd.DataFrame:
    """Add a ``split`` column to blocks having BlockId, Label and first_seen."""
    normal = blocks[blocks["Label"] == "Normal"]
    anomaly = blocks[blocks["Label"] == "Anomaly"]
    if normal.empty or anomaly.empty:
        raise ValueError("Both Normal and Anomaly blocks are required")

    train, rest = train_test_split(normal, train_size=config.TRAIN_RATIO, random_state=config.SEED)
    calibration, rest = train_test_split(
        rest, train_size=config.HOLDOUT_SHARES["calibration"], random_state=config.SEED
    )
    selection, test = train_test_split(rest, train_size=0.5, random_state=config.SEED)

    split = pd.Series(index=blocks.index, dtype=object)
    for name, part in (("train", train), ("calibration", calibration), ("selection", selection), ("test", test)):
        split[part.index] = name

    buckets = anomaly["first_seen"].dt.floor(f"{config.ANOMALY_GROUP_MINUTES}min")
    assigned = _assign_groups(buckets.value_counts().sort_index())
    split[anomaly.index] = buckets.map(assigned)

    if split.isna().any():
        raise ValueError("Some blocks were not assigned to a split")
    return blocks.assign(split=split)


def make_split() -> None:
    """Write split.csv from the features, timeline and labels."""
    blocks = pd.read_csv(config.FEATURES, usecols=["BlockId"])
    labels = pd.read_csv(config.LABELS)
    timeline = pd.read_csv(config.TIMELINE, parse_dates=["first_seen"])
    blocks = blocks.merge(labels, on="BlockId", how="left", validate="one_to_one")
    blocks = blocks.merge(timeline, on="BlockId", how="left", validate="one_to_one")
    if blocks["Label"].isna().any():
        raise ValueError("Some blocks have no label in anomaly_label.csv")
    result = build_split(blocks)
    result.to_csv(config.SPLIT, index=False)
    log.info("Split sizes: %s", result["split"].value_counts().to_dict())


def load_split() -> pd.DataFrame:
    """BlockId, Label, first_seen, split — in the same row order as the features."""
    if not config.SPLIT.exists():
        raise FileNotFoundError(f"{config.SPLIT} is missing. Run: python main.py --from features")
    return pd.read_csv(config.SPLIT)
