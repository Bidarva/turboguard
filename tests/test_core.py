import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from turboguard.data import (
    SENSORS,
    WINDOW,
    Scaler,
    add_train_rul,
    last_windows,
    nasa_score,
    pad_history,
    rmse,
    train_windows,
    window_features,
)
from turboguard.drift import DriftMonitor, psi, reference_edges
from turboguard.serving import Predictor, status_for

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests" / "fixtures" / "engines.json").read_text())


def fake_fleet(n_units=3, cycles=40):
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, n_units + 1):
        for c in range(1, cycles + 1):
            rows.append({"unit": u, "cycle": c, **{s: rng.normal(10, 1) for s in SENSORS}})
    return pd.DataFrame(rows)


def test_train_rul_is_capped_and_counts_down():
    df = add_train_rul(fake_fleet(cycles=200), cap=125)
    one = df[df.unit == 1]
    assert one.rul.iloc[-1] == 0 and one.rul.iloc[-2] == 1
    assert one.rul.max() == 125


def test_windows_shapes():
    df = add_train_rul(fake_fleet())
    sc = Scaler().fit(df)
    X, y, units = train_windows(df, sc)
    assert X.shape == (3 * 40, WINDOW, len(SENSORS)) and len(y) == len(units) == 120
    Xl, ul = last_windows(df, sc)
    assert Xl.shape == (3, WINDOW, len(SENSORS)) and list(ul) == [1, 2, 3]


def test_pad_history_repeats_first_row():
    h = np.arange(10, dtype="float32").reshape(5, 2)
    p = pad_history(h, window=8)
    assert p.shape == (8, 2) and np.all(p[:4] == h[0]) and np.all(p[-5:] == h)


def test_window_features_slope_sign():
    X = np.zeros((1, WINDOW, len(SENSORS)), dtype="float32")
    X[0, :, 0] = np.arange(WINDOW)  # rising sensor
    F = window_features(X)
    assert F.shape == (1, 3 * len(SENSORS))
    assert F[0, 2 * len(SENSORS)] > 0  # slope of sensor 0


def test_nasa_score_punishes_late_more_than_early():
    assert nasa_score([50], [60]) > nasa_score([50], [40]) > 0
    assert rmse([1, 1], [1, 1]) == 0


def test_psi_zero_for_same_and_large_for_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, (5000, 2))
    edges = reference_edges(ref)
    mon = DriftMonitor(["a", "b"], edges, window=1000, min_rows=100)
    mon.add(rng.normal(0, 1, (1000, 2)))
    assert mon.report()["status"] == "stable"
    mon.add(np.column_stack([rng.normal(1.5, 1, 1000), rng.normal(0, 1, 1000)]))
    rep = mon.report()
    assert rep["status"] == "drift" and rep["worst_sensor"] == "a"
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0


def test_drift_waits_for_enough_rows():
    mon = DriftMonitor(["a"], [{"edges": [0.0], "expected": [0.5, 0.5]}], min_rows=10)
    mon.add(np.zeros((3, 1)))
    assert mon.report()["status"] == "collecting"


def test_status_uses_lower_bound():
    assert status_for(5) == "urgent"
    assert status_for(30) == "plan maintenance"
    assert status_for(80) == "healthy"


def test_onnx_model_matches_pytorch():
    """The exported ONNX file gives the same answers as the PyTorch model in the MLflow registry."""
    p = Predictor(ROOT / "models")
    got = [r["rul_cycles"] for r in p.predict_many([np.array(h) for h in FIXTURE["histories"]])]
    assert got == pytest.approx(FIXTURE["expected_rul"], abs=0.1)
