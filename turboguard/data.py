"""Load NASA C-MAPSS FD001 and turn it into model-ready windows.

FD001: 100 training engines run until failure, 100 test engines cut off at a
random point, and the true remaining useful life (RUL) of each test engine.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
COLUMNS = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]
# Sensors that actually change in FD001 (the other 7 are constant)
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
WINDOW = 30  # cycles of history the model sees
RUL_CAP = 125  # early in life the exact RUL is unknowable, so cap the target


def read_split(name: str, source: str | Path = BASE_URL) -> pd.DataFrame:
    """Read train_FD001 / test_FD001 from a folder or URL."""
    path = f"{source}/{name}_FD001.txt"
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def read_test_rul(source: str | Path = BASE_URL) -> np.ndarray:
    return pd.read_csv(f"{source}/RUL_FD001.txt", header=None).iloc[:, 0].to_numpy(dtype="float32")


def add_train_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Training engines run to failure, so RUL = last cycle - current cycle (capped)."""
    last = df.groupby("unit")["cycle"].transform("max")
    return df.assign(rul=np.minimum(last - df["cycle"], cap).astype("float32"))


class Scaler:
    """Per-sensor standardisation with statistics from the training engines only."""

    def __init__(self, mean: dict[str, float] | None = None, std: dict[str, float] | None = None):
        self.mean = mean or {}
        self.std = std or {}

    def fit(self, df: pd.DataFrame) -> Scaler:
        self.mean = {s: float(df[s].mean()) for s in SENSORS}
        self.std = {s: float(df[s].std() or 1.0) for s in SENSORS}
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        mean = np.array([self.mean[s] for s in SENSORS], dtype="float32")
        std = np.array([self.std[s] for s in SENSORS], dtype="float32")
        return ((np.asarray(values, dtype="float32") - mean) / std).astype("float32")


def pad_history(values: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Use the last `window` rows; if there are fewer, repeat the first row in front."""
    values = np.asarray(values, dtype="float32")
    if len(values) >= window:
        return values[-window:]
    pad = np.repeat(values[:1], window - len(values), axis=0)
    return np.concatenate([pad, values])


def train_windows(df: pd.DataFrame, scaler: Scaler, window: int = WINDOW):
    """Every window of every engine, with the RUL at its last cycle as the target.

    Returns X (n, window, sensors), y (n,), and the engine id of each window.
    """
    X, y, units = [], [], []
    for unit, g in df.groupby("unit"):
        v = scaler.transform(g[SENSORS].to_numpy())
        r = g["rul"].to_numpy()
        v = np.concatenate([np.repeat(v[:1], window - 1, axis=0), v])  # allow early cycles too
        for end in range(window, len(v) + 1):
            X.append(v[end - window : end])
            y.append(r[end - window])
            units.append(unit)
    return np.stack(X), np.asarray(y, dtype="float32"), np.asarray(units)


def last_windows(df: pd.DataFrame, scaler: Scaler, window: int = WINDOW):
    """The final window of each engine (what we know "now"), with engine ids."""
    X, units = [], []
    for unit, g in df.groupby("unit"):
        X.append(pad_history(scaler.transform(g[SENSORS].to_numpy()), window))
        units.append(unit)
    return np.stack(X), np.asarray(units)


def window_features(X: np.ndarray) -> np.ndarray:
    """Hand-made features for the baselines: last value, mean and trend of each sensor."""
    t = np.arange(X.shape[1], dtype="float32")
    t = (t - t.mean()) / (t.std() + 1e-9)
    slope = np.einsum("t,nts->ns", t, X - X.mean(axis=1, keepdims=True)) / len(t)
    return np.concatenate([X[:, -1, :], X.mean(axis=1), slope], axis=1)


def nasa_score(true: np.ndarray, pred: np.ndarray) -> float:
    """PHM08 score: late predictions (pred > true) are punished harder than early ones."""
    d = np.asarray(pred, dtype="float64") - np.asarray(true, dtype="float64")
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def rmse(true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(true) - np.asarray(pred)) ** 2)))
