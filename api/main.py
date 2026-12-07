"""TurboGuard API: remaining useful life of jet engines, with monitoring built in.

Endpoints
  POST /predict        one engine's recent sensor history -> RUL, 90% range, maintenance status
  POST /predict/fleet  many engines at once, sorted with the most urgent first
  GET  /drift          is incoming sensor data still like the training data?
  GET  /model          which model version is serving
  GET  /health, /ready probes for Kubernetes
  GET  /metrics        Prometheus metrics
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from turboguard.drift import DriftMonitor
from turboguard.serving import Predictor


@asynccontextmanager
async def lifespan(_: FastAPI):
    p = predictor()  # load the model once, before the pod reports ready
    MODEL_INFO.labels(p.meta["champion"], str(p.meta["version"])).set(1)
    yield


app = FastAPI(title="TurboGuard API", version="1.0.0", lifespan=lifespan,
              description="Predictive maintenance for turbofan engines: remaining useful life with a 90% range.")
app.mount("/metrics", make_asgi_app())

PREDICTIONS = Counter("turboguard_predictions_total", "Engines scored", ["status"])
LATENCY = Histogram("turboguard_request_seconds", "Time to score a request", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
RUL = Histogram("turboguard_predicted_rul_cycles", "Predicted remaining useful life",
                buckets=(10, 20, 30, 50, 75, 100, 125, 150))
DRIFT = Gauge("turboguard_drift_psi", "Population Stability Index of recent data vs training", ["sensor"])
DRIFT_MAX = Gauge("turboguard_drift_psi_max", "Largest PSI across sensors (> 0.25 means drift)")
MODEL_INFO = Gauge("turboguard_model_info", "Serving model", ["model", "version"])


class Engine(BaseModel):
    engine_id: str = Field("engine-1", description="Your name for this engine")
    readings: list[dict[str, float]] = Field(
        ..., min_length=1, description="Recent cycles, oldest first; each row maps sensor name to value")


class Fleet(BaseModel):
    engines: list[Engine] = Field(..., min_length=1, max_length=500)


@lru_cache
def predictor() -> Predictor:
    return Predictor()


@lru_cache
def monitor() -> DriftMonitor:
    p = predictor()
    return DriftMonitor(p.sensors, p.meta["drift_edges"], window=int(os.getenv("DRIFT_WINDOW", "1000")),
                        min_rows=int(os.getenv("DRIFT_MIN_ROWS", "400")))


def to_array(engine: Engine, sensors: list[str]) -> np.ndarray:
    missing = [s for s in sensors if s not in engine.readings[0]]
    if missing:
        raise HTTPException(422, f"{engine.engine_id}: missing sensors {missing}")
    try:
        return np.array([[row[s] for s in sensors] for row in engine.readings], dtype="float32")
    except KeyError as e:
        raise HTTPException(422, f"{engine.engine_id}: a row is missing sensor {e}") from e


def score(engines: list[Engine]) -> list[dict]:
    p, m = predictor(), monitor()
    arrays = [to_array(e, p.sensors) for e in engines]
    results = p.predict_many(arrays)
    m.add(np.concatenate([a[-1:] for a in arrays]))  # newest cycle of each engine feeds the drift check
    report = m.report()
    if "psi" in report:
        for s, v in report["psi"].items():
            DRIFT.labels(s).set(v)
        DRIFT_MAX.set(report["max_psi"])
    for r in results:
        PREDICTIONS.labels(r["status"]).inc()
        RUL.observe(r["rul_cycles"])
    return [{"engine_id": e.engine_id, **r} for e, r in zip(engines, results, strict=True)]


@app.get("/")
def root():
    return {"name": "TurboGuard API", "docs": "/docs", "metrics": "/metrics"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    predictor()
    return {"status": "ready"}


@app.get("/model")
def model_info():
    return predictor().info()


@app.post("/predict")
def predict(engine: Engine):
    t0 = time.perf_counter()
    out = score([engine])[0]
    LATENCY.labels("predict").observe(time.perf_counter() - t0)
    return out


@app.post("/predict/fleet")
def predict_fleet(fleet: Fleet):
    t0 = time.perf_counter()
    out = sorted(score(fleet.engines), key=lambda r: r["lower"])
    LATENCY.labels("fleet").observe(time.perf_counter() - t0)
    return {"engines": out, "summary": {s: sum(r["status"] == s for r in out)
                                        for s in ("urgent", "plan maintenance", "healthy")}}


@app.get("/drift")
def drift():
    return monitor().report()
