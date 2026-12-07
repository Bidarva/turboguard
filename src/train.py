"""Train and compare RUL models, track everything in MLflow, export the winner to ONNX.

    python src/train.py                      # data from GitHub, tracking in ./mlflow.db
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from turboguard.data import (
    BASE_URL,
    RUL_CAP,
    SENSORS,
    WINDOW,
    Scaler,
    add_train_rul,
    last_windows,
    nasa_score,
    read_split,
    read_test_rul,
    rmse,
    train_windows,
    window_features,
)
from turboguard.drift import reference_edges
from turboguard.model import RULNet

SEED = 7
COVERAGE = 0.90
MODELS = Path("models")
DATA = os.getenv("CMAPSS_DATA", BASE_URL)
PARAMS = {"window": WINDOW, "rul_cap": RUL_CAP, "epochs": 150, "batch_size": 256, "lr": 1e-3,
          "weight_decay": 1e-3, "dropout": 0.2, "channels": 64, "patience": 25}


def split_engines(units: np.ndarray, seed: int = SEED):
    """70% of engines to train, 15% to stop early, 15% to calibrate the range."""
    rng = np.random.default_rng(seed)
    u = rng.permutation(np.unique(units))
    a, b = int(len(u) * 0.70), int(len(u) * 0.85)
    return set(u[:a]), set(u[a:b]), set(u[b:])


def conformal_radius(residuals: np.ndarray, coverage: float = COVERAGE) -> float:
    r = np.sort(np.abs(residuals))
    k = min(len(r), int(np.ceil((len(r) + 1) * coverage)))
    return float(r[k - 1])


def evaluate(name: str, true: np.ndarray, pred: np.ndarray) -> dict:
    pred = np.clip(pred, 0, None)  # a negative life makes no sense
    return {f"{name}_rmse": rmse(true, pred), f"{name}_mae": float(np.mean(np.abs(true - pred))),
            f"{name}_nasa_score": nasa_score(true, pred)}


def train_cnn(Xtr, Ftr, ytr, Xva, Fva, yva):
    torch.manual_seed(SEED)
    model = RULNet(len(SENSORS), Ftr.shape[1], PARAMS["channels"], PARAMS["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=PARAMS["lr"], weight_decay=PARAMS["weight_decay"])
    loss_fn = nn.MSELoss()
    Xt, Ft, yt = torch.from_numpy(Xtr), torch.from_numpy(Ftr), torch.from_numpy(ytr)
    Xv, Fv = torch.from_numpy(Xva), torch.from_numpy(Fva)
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(PARAMS["epochs"]):
        model.train()
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(perm), PARAMS["batch_size"]):
            idx = perm[i : i + PARAMS["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx], Ft[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = rmse(yva, model(Xv, Fv).numpy())
        mlflow.log_metrics({"train_rmse": (total / len(perm)) ** 0.5, "val_rmse": val}, step=epoch)
        if val < best - 1e-3:
            best, best_state, wait = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PARAMS["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    mlflow.log_metric("epochs_run", epoch + 1)
    return model


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("turboguard-rul")

    train = add_train_rul(read_split("train", DATA))
    test = read_split("test", DATA)
    test_rul = read_test_rul(DATA)
    tr_u, va_u, ca_u = split_engines(train["unit"].to_numpy())

    scaler = Scaler().fit(train[train["unit"].isin(tr_u)])
    X, y, units = train_windows(train, scaler)
    m_tr, m_va, m_ca = (np.isin(units, list(s)) for s in (tr_u, va_u, ca_u))
    Xte, te_units = last_windows(test, scaler)
    yte = np.minimum(test_rul, RUL_CAP)  # same cap as training, as is standard for FD001
    print(f"Windows: train={m_tr.sum()} val={m_va.sum()} calib={m_ca.sum()} test engines={len(Xte)}")

    F = window_features(X).astype("float32")
    Fte = window_features(Xte).astype("float32")
    results, models = {}, {}

    # --- Candidates: all learn from the same training engines and are judged on validation engines
    for name, est in [("ridge", Ridge(alpha=1.0)),
                      ("gradient_boosting", HistGradientBoostingRegressor(max_iter=300, random_state=SEED))]:
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"model": name, "features": "last + mean + slope per sensor"})
            est.fit(F[m_tr], y[m_tr])
            m = {"val_rmse": rmse(y[m_va], est.predict(F[m_va])), **evaluate("test", yte, est.predict(Fte))}
            mlflow.log_metrics(m)
            results[name], models[name] = m, (est, run.info.run_id)

    with mlflow.start_run(run_name="cnn") as run:
        mlflow.log_params({"model": "hybrid 1d-cnn", **PARAMS, "sensors": ",".join(SENSORS)})
        t0 = time.time()
        cnn = train_cnn(X[m_tr], F[m_tr], y[m_tr], X[m_va], F[m_va], y[m_va])
        mlflow.log_metric("train_seconds", time.time() - t0)
        with torch.no_grad():
            val_pred = cnn(torch.from_numpy(X[m_va]), torch.from_numpy(F[m_va])).numpy()
            te_pred = cnn(torch.from_numpy(Xte), torch.from_numpy(Fte)).numpy()
        m = {"val_rmse": rmse(y[m_va], val_pred), **evaluate("test", yte, te_pred)}
        mlflow.log_metrics(m)
        results["cnn"], models["cnn"] = m, (cnn, run.info.run_id)

    for name, m in results.items():
        print(f"{name:18s} val RMSE={m['val_rmse']:.2f}  test RMSE={m['test_rmse']:.2f}  "
              f"test score={m['test_nasa_score']:.0f}")

    # --- Champion = best on validation (never on test)
    champion = min(results, key=lambda k: results[k]["val_rmse"])
    model, run_id = models[champion]
    if champion == "cnn":
        def predict(Xa, Fa):
            with torch.no_grad():
                return model(torch.from_numpy(Xa), torch.from_numpy(Fa)).numpy()
    else:
        def predict(Xa, Fa):
            return model.predict(Fa)

    # Conformal range from engines the champion has never seen
    q = conformal_radius(y[m_ca] - predict(X[m_ca], F[m_ca]))
    te_pred = np.clip(predict(Xte, Fte), 0, None)
    coverage = float(np.mean(np.abs(yte - te_pred) <= q))
    print(f"Champion: {champion}  range=+/-{q:.1f} cycles  test coverage={coverage:.2f}")

    MODELS.mkdir(exist_ok=True)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({"conformal_radius": q, "test_coverage": coverage})
        mlflow.set_tag("champion", "true")
        if champion == "cnn":
            ex = (torch.from_numpy(Xte[:2]), torch.from_numpy(Fte[:2]))
            info = mlflow.pytorch.log_model(model, name="model", serialization_format="pickle",
                                            registered_model_name="turboguard-rul")
            torch.onnx.export(model, ex, MODELS / "model.onnx", input_names=["window", "features"],
                              output_names=["rul"], opset_version=17, dynamo=False,
                              dynamic_axes={"window": {0: "batch"}, "features": {0: "batch"}, "rul": {0: "batch"}})
            serving = {"format": "onnx", "file": "model.onnx"}
        else:
            info = mlflow.sklearn.log_model(model, name="model", input_example=Fte[:2],
                                            registered_model_name="turboguard-rul")
            joblib.dump(model, MODELS / "model.joblib")
            serving = {"format": "sklearn", "file": "model.joblib"}
        version = int(info.registered_model_version)
        mlflow.MlflowClient().set_registered_model_alias("turboguard-rul", "champion", version)
        mlflow.log_artifact(str(MODELS / serving["file"]))

    raw_train = train[train["unit"].isin(tr_u)][SENSORS].to_numpy()
    meta = {
        "champion": champion, **serving, "registered_model": "turboguard-rul", "version": version,
        "mlflow_run_id": run_id, "sensors": SENSORS, "window": WINDOW, "rul_cap": RUL_CAP,
        "scaler": {"mean": scaler.mean, "std": scaler.std},
        "conformal_radius": q, "coverage": COVERAGE,
        "drift_edges": reference_edges(raw_train),
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2))
    np.savez(MODELS / "test_predictions.npz", units=te_units, true=yte, true_uncapped=test_rul,
             pred=te_pred, radius=q)
    (MODELS / "metrics.json").write_text(json.dumps(
        {"data": "NASA C-MAPSS FD001", "test_engines": len(Xte), "rul_cap": RUL_CAP,
         "split_engines": {"train": len(tr_u), "validation": len(va_u), "calibration": len(ca_u)},
         "results": results, "champion": champion, "conformal_radius": q, "test_coverage": coverage,
         "registered_model_version": version}, indent=2))
    print(f"Registered turboguard-rul v{version} as 'champion' and exported models/{serving['file']}")

if __name__ == "__main__":
    main()
