"""Load the champion model exported by src/train.py and predict from raw sensor rows."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from turboguard.data import Scaler, pad_history, window_features

MODELS = Path(os.getenv("TURBOGUARD_MODELS", Path(__file__).resolve().parents[1] / "models"))

# Maintenance advice uses the LOWER end of the range, so we act early rather than late
URGENT_BELOW, PLAN_BELOW = 20, 50


def status_for(lower: float) -> str:
    if lower < URGENT_BELOW:
        return "urgent"
    if lower < PLAN_BELOW:
        return "plan maintenance"
    return "healthy"


class Predictor:
    def __init__(self, models_dir: Path | str = MODELS):
        models_dir = Path(models_dir)
        self.meta = json.loads((models_dir / "meta.json").read_text())
        self.sensors: list[str] = self.meta["sensors"]
        self.window: int = self.meta["window"]
        self.q: float = self.meta["conformal_radius"]
        self.scaler = Scaler(self.meta["scaler"]["mean"], self.meta["scaler"]["std"])
        if self.meta["format"] == "onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self.session = ort.InferenceSession(str(models_dir / self.meta["file"]), opts,
                                                providers=["CPUExecutionProvider"])
        else:
            import joblib

            self.model = joblib.load(models_dir / self.meta["file"])

    def _predict(self, X: np.ndarray) -> np.ndarray:
        F = window_features(X).astype("float32")
        if self.meta["format"] == "onnx":
            return self.session.run(None, {"window": X.astype("float32"), "features": F})[0].ravel()
        return self.model.predict(F)

    def predict_many(self, histories: list[np.ndarray]) -> list[dict]:
        """Each history: raw sensor rows (cycles x sensors, oldest first). At least 1 row."""
        X = np.stack([pad_history(self.scaler.transform(h), self.window) for h in histories])
        rul = np.clip(self._predict(X), 0, None)
        out = []
        for r in rul:
            lower, upper = max(0.0, float(r) - self.q), float(r) + self.q
            out.append({"rul_cycles": round(float(r), 1), "lower": round(lower, 1), "upper": round(upper, 1),
                        "status": status_for(lower)})
        return out

    def info(self) -> dict:
        keys = ["champion", "registered_model", "version", "mlflow_run_id", "window", "coverage",
                "conformal_radius", "sensors"]
        return {k: self.meta[k] for k in keys}
