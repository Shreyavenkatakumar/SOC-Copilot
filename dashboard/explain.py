"""SHAP: which features pushed one block's anomaly score up or down."""

from typing import Optional

import numpy as np
import streamlit as st

import data
from soc_copilot import config

BACKGROUND_ROWS = 60


def _explain(score, rows: np.ndarray, instance: np.ndarray, columns: list, samples) -> dict:
    import shap

    explainer = shap.KernelExplainer(score, rows)
    values = np.asarray(explainer.shap_values(instance, nsamples=samples, silent=True)).reshape(-1)
    return {
        "feature_names": columns,
        "shap_values": values,
        "feature_values": instance.reshape(-1),
        "base_value": float(np.asarray(explainer.expected_value).reshape(-1)[0]),
        "predicted_value": float(score(instance)[0]),
    }


def _inputs(block_id: str, bundle: dict):
    """Scaled (background sample, this block) for a model's columns."""
    table, columns, scaler = data.features(), bundle["columns"], bundle["scaler"]
    row = table[table["BlockId"] == block_id]
    if row.empty:
        return None
    sample = table.sample(n=min(BACKGROUND_ROWS, len(table)), random_state=config.SEED)
    return (scaler.transform(sample[columns].to_numpy(dtype=float)),
            scaler.transform(row[columns].to_numpy(dtype=float)))


@st.cache_data(show_spinner="Explaining the Autoencoder score...")
def autoencoder(block_id: str) -> Optional[dict]:
    bundle = data.model_file(str(config.SCALER))
    if bundle is None or not config.AUTOENCODER.exists():
        return None
    inputs = _inputs(block_id, bundle)
    if inputs is None:
        return None
    from tensorflow import keras

    model = keras.models.load_model(config.AUTOENCODER)

    def error(x):
        return np.mean(np.square(x - model.predict(x.astype(np.float32), verbose=0)), axis=1)

    return _explain(error, *inputs, bundle["columns"], 120)


@st.cache_data(show_spinner="Explaining the Isolation Forest score...")
def isolation_forest(block_id: str) -> Optional[dict]:
    bundle = data.model_file(str(config.IFOREST))
    if bundle is None:
        return None
    inputs = _inputs(block_id, bundle)
    if inputs is None:
        return None
    return _explain(lambda x: -bundle["model"].decision_function(x), *inputs, bundle["columns"], "auto")


def top_contributor(explanation: Optional[dict], templates: dict) -> Optional[str]:
    """The feature that raised the score most, or None."""
    if not explanation or explanation["shap_values"].max() <= 0:
        return None
    index = int(np.argmax(explanation["shap_values"]))
    return data.feature_label(explanation["feature_names"][index], templates)
