"""Isolation Forest and Autoencoder. Both learn from normal training blocks only."""

import logging

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import MinMaxScaler

from soc_copilot import config
from soc_copilot.features import feature_columns, load_features
from soc_copilot.split import load_split

log = logging.getLogger(__name__)


def _scale_by(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map to 0-1 using only the range seen in training."""
    low, high = float(reference.min()), float(reference.max())
    if high <= low:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _uncorrelated(train: pd.DataFrame) -> list[str]:
    """Drop near-constant columns and the second of each pair correlated above 0.95."""
    corr = train.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop = set(upper.columns[(upper > 0.95).any()]) | set(train.columns[train.var() < 1e-6])
    return [c for c in train.columns if c not in drop]


def _best_f1_threshold(truth: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(truth, score)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total != 0)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def train_isolation_forest(features: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    is_train = (split["split"] == "train").to_numpy()
    columns = _uncorrelated(features.loc[is_train, feature_columns(features)])
    values = features[columns].to_numpy(dtype=np.float64)
    scaler = MinMaxScaler().fit(values[is_train])
    scaled = scaler.transform(values)

    model = IsolationForest(**config.ISOLATION_FOREST).fit(scaled[is_train])
    raw = -model.decision_function(scaled)
    score = _scale_by(raw, raw[is_train])

    selection = (split["split"] == "selection").to_numpy()
    threshold = _best_f1_threshold((split.loc[selection, "Label"] == "Anomaly").to_numpy(), score[selection])

    dump(
        {"model": model, "scaler": scaler, "columns": columns, "threshold": threshold},
        config.IFOREST,
    )
    log.info("Isolation Forest: %d features, threshold %.6f", len(columns), threshold)
    return pd.DataFrame({"if_score": score, "if_prediction": np.where(score >= threshold, "Anomaly", "Normal")})


def build_autoencoder(width: int):
    from tensorflow import keras

    inputs = keras.Input(shape=(width,))
    x = inputs
    for units in config.AUTOENCODER_LAYERS + config.AUTOENCODER_LAYERS[-2::-1]:
        x = keras.layers.Dense(units, activation="relu")(x)
    model = keras.Model(inputs, keras.layers.Dense(width, activation="sigmoid")(x))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def fit_autoencoder(x: np.ndarray, epochs: int = config.AUTOENCODER_EPOCHS):
    """Train repeatably: the same input gives the same weights."""
    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(config.SEED)
    tf.config.experimental.enable_op_determinism()
    model = build_autoencoder(x.shape[1])
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=config.AUTOENCODER_PATIENCE, restore_best_weights=True
    )
    model.fit(
        x, x, batch_size=config.AUTOENCODER_BATCH, epochs=epochs,
        validation_split=0.1, shuffle=True, callbacks=[stop], verbose=2,
    )
    return model


def train_autoencoder(features: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    is_train = (split["split"] == "train").to_numpy()
    columns = feature_columns(features)
    values = features[columns].to_numpy(dtype=np.float64)
    scaler = MinMaxScaler(clip=True).fit(values[is_train])
    x = scaler.transform(values).astype(np.float32)

    model = fit_autoencoder(x[is_train])
    error = np.mean(np.square(x - model.predict(x, batch_size=4096, verbose=0)), axis=1)
    threshold = float(np.percentile(error[is_train], 100 * (1 - config.AUTOENCODER_TRAIN_ANOMALY_RATE)))

    model.save(config.AUTOENCODER)
    dump({"scaler": scaler, "columns": columns}, config.SCALER)
    dump({"threshold": threshold}, config.AUTOENCODER_META)
    log.info("Autoencoder: %d features, threshold %.8f", len(columns), threshold)
    return pd.DataFrame(
        {
            "ae_error": error,
            "ae_score": _scale_by(error, error[is_train]),
            "ae_prediction": np.where(error > threshold, "Anomaly", "Normal"),
        }
    )


def train_detectors() -> pd.DataFrame:
    """Train both models and score every block."""
    features, split = load_features(), load_split()
    if not (features["BlockId"].to_numpy() == split["BlockId"].to_numpy()).all():
        raise ValueError("split.csv does not match features.csv. Run: python main.py --from features")
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return pd.concat(
        [split, train_isolation_forest(features, split), train_autoencoder(features, split)], axis=1
    )
