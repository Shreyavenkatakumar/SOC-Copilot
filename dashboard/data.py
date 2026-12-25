"""Read-only access to the pipeline's files. The dashboard never trains anything."""

import json
import sqlite3
from typing import Optional

import pandas as pd
import streamlit as st
from joblib import load

from soc_copilot import config

LOG_INDEX = config.PROCESSED_DIR / "log_index.db"

FRIENDLY_LABELS = {
    "total_log_events": "Total log events",
    "unique_template_count": "Unique template count",
    "unique_component_count": "Unique component count",
    "time_duration_seconds": "Block duration (s)",
    "event_density": "Event density",
    "info_count": "INFO-level count",
    "warn_count": "WARN-level count",
    "error_count": "ERROR-level count",
    "other_count": "Other-level count",
}


def feature_label(column: str, templates: dict) -> str:
    if column.startswith("tmpl_"):
        event = column[len("tmpl_"):-len("_count")]
        text = templates.get(event, "(unknown template)")
        return f"{event}: {text if len(text) <= 70 else text[:67] + '...'}"
    return FRIENDLY_LABELS.get(column, column)


@st.cache_data(show_spinner="Loading alerts...")
def master_table() -> Optional[pd.DataFrame]:
    """Predictions joined with each block's features."""
    if not (config.PREDICTIONS.exists() and config.FEATURES.exists()):
        return None
    predictions = pd.read_csv(config.PREDICTIONS, parse_dates=["first_seen"])
    return predictions.merge(pd.read_csv(config.FEATURES), on="BlockId", how="left")


@st.cache_data(show_spinner=False)
def features() -> pd.DataFrame:
    return pd.read_csv(config.FEATURES)


def _json(path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def results() -> dict:
    return _json(config.METRICS)


@st.cache_data(show_spinner=False)
def template_map() -> dict:
    return _json(config.TEMPLATES).get("templates", {})


@st.cache_resource(show_spinner=False)
def model_file(path: str):
    """A saved joblib object, or None when the pipeline has not been run."""
    try:
        return load(path)
    except FileNotFoundError:
        return None


def _build_log_index() -> None:
    """Index parsed_logs.csv by BlockId once, so one block loads instantly."""
    building = LOG_INDEX.with_suffix(".building")
    building.unlink(missing_ok=True)
    connection = sqlite3.connect(building)
    columns = ["BlockId", "Timestamp", "Component", "EventId", "Content"]
    with st.spinner("Building the log search index (first use only)..."):
        for chunk in pd.read_csv(config.PARSED_LOGS, usecols=columns, dtype=str, chunksize=500_000):
            chunk[columns].to_sql("logs", connection, if_exists="append", index=False)
        connection.execute("CREATE INDEX by_block ON logs (BlockId)")
        connection.commit()
    connection.close()
    building.replace(LOG_INDEX)


@st.cache_data(show_spinner="Loading this block's log lines...")
def block_logs(block_id: str) -> Optional[pd.DataFrame]:
    """Every log line of one block, in time order."""
    if not config.PARSED_LOGS.exists():
        return None
    stale = LOG_INDEX.exists() and LOG_INDEX.stat().st_mtime < config.PARSED_LOGS.stat().st_mtime
    if stale or not LOG_INDEX.exists():
        _build_log_index()
    connection = sqlite3.connect(LOG_INDEX)
    lines = pd.read_sql_query("SELECT * FROM logs WHERE BlockId = ?", connection, params=(block_id,))
    connection.close()
    lines["EventTemplate"] = lines["EventId"].map(template_map())
    lines["_ts"] = pd.to_datetime(lines["Timestamp"], format="%y%m%d%H%M%S", errors="coerce")
    lines = lines.sort_values("_ts", kind="stable").reset_index(drop=True)
    lines["_step"] = range(1, len(lines) + 1)
    return lines
