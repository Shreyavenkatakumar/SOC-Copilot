"""One row of numeric features per HDFS block."""

import logging

import pandas as pd

from soc_copilot import config

log = logging.getLogger(__name__)


def block_features(logs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features, timeline) for parsed log rows that have a BlockId."""
    logs = logs[logs["BlockId"].notna() & (logs["BlockId"] != "")].copy()
    logs["time"] = pd.to_datetime(logs["Timestamp"], format="%y%m%d%H%M%S", errors="coerce")
    blocks = logs.groupby("BlockId", observed=True)

    duration = (blocks["time"].max() - blocks["time"].min()).dt.total_seconds().fillna(0).clip(lower=0)
    base = pd.DataFrame(
        {
            "total_log_events": blocks.size(),
            "unique_template_count": blocks["EventId"].nunique(),
            "unique_component_count": blocks["Component"].nunique(),
            "time_duration_seconds": duration,
        }
    )
    base["event_density"] = base["total_log_events"] / (base["time_duration_seconds"] + 1e-6)

    level = logs["Level"].astype(str).str.upper()
    level = level.where(level.isin(["INFO", "WARN", "ERROR"]), "OTHER")
    levels = pd.crosstab(logs["BlockId"], level)
    levels = levels.reindex(columns=["INFO", "WARN", "ERROR", "OTHER"], fill_value=0)
    levels.columns = [f"{name.lower()}_count" for name in levels.columns]

    templates = pd.crosstab(logs["BlockId"], logs["EventId"].astype(str))
    templates.columns = [f"tmpl_{name}_count" for name in templates.columns]

    features = base.join(levels).join(templates).fillna(0)
    features.index.name = "BlockId"
    timeline = pd.DataFrame({"first_seen": blocks["time"].min()})
    timeline.index.name = "BlockId"
    return features.reset_index(), timeline.reset_index()


def extract_features() -> None:
    logs = pd.read_csv(
        config.PARSED_LOGS,
        usecols=["BlockId", "Timestamp", "Level", "Component", "EventId"],
        dtype={"BlockId": str, "Timestamp": str, "Level": "category", "Component": "category", "EventId": "category"},
    )
    features, timeline = block_features(logs)
    features.to_csv(config.FEATURES, index=False)
    timeline.to_csv(config.TIMELINE, index=False)
    log.info("%d blocks, %d features", len(features), features.shape[1] - 1)


def load_features() -> pd.DataFrame:
    return pd.read_csv(config.FEATURES)


def feature_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if c != "BlockId"]
