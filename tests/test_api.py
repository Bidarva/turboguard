import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main

FIXTURE = json.loads((Path(__file__).resolve().parent / "fixtures" / "engines.json").read_text())


@pytest.fixture()
def client():
    main.monitor.cache_clear()
    with TestClient(main.app) as c:
        yield c


def engine(i: int, name: str | None = None) -> dict:
    sensors = main.predictor().sensors
    rows = [dict(zip(sensors, r, strict=True)) for r in FIXTURE["histories"][i]]
    return {"engine_id": name or f"engine-{FIXTURE['units'][i]}", "readings": rows}


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready"}


def test_model_info(client):
    info = client.get("/model").json()
    assert info["registered_model"] == "turboguard-rul" and info["window"] == 30


def test_predict_one_engine(client):
    r = client.post("/predict", json=engine(0))
    assert r.status_code == 200
    body = r.json()
    assert body["lower"] <= body["rul_cycles"] <= body["upper"]
    assert body["status"] in {"urgent", "plan maintenance", "healthy"}
    assert body["rul_cycles"] == pytest.approx(FIXTURE["expected_rul"][0], abs=0.1)


def test_fleet_is_sorted_most_urgent_first(client):
    r = client.post("/predict/fleet", json={"engines": [engine(i) for i in range(len(FIXTURE["units"]))]})
    body = r.json()
    lowers = [e["lower"] for e in body["engines"]]
    assert lowers == sorted(lowers)
    assert sum(body["summary"].values()) == len(FIXTURE["units"])


def test_missing_sensor_is_rejected(client):
    bad = engine(0)
    for row in bad["readings"]:
        row.pop("s11")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422 and "s11" in r.text


def test_metrics_are_exposed(client):
    client.post("/predict", json=engine(1))
    text = client.get("/metrics/").text
    assert "turboguard_predictions_total" in text
    assert "turboguard_model_info" in text


def test_drift_endpoint_reports_collecting_at_start(client):
    assert client.get("/drift").json()["status"] == "collecting"
