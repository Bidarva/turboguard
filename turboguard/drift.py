"""Data drift: is the sensor data the model sees now still like the training data?

Uses the Population Stability Index (PSI) per sensor against decile bins of the
training data. Common rule of thumb: PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 significant shift (drift).
"""

from __future__ import annotations

from collections import deque

import numpy as np

PSI_WARN, PSI_DRIFT = 0.1, 0.25


def reference_edges(values: np.ndarray, bins: int = 10) -> list[dict]:
    """Per column: inner decile edges of the training data and the share of training data in each bin.

    Shares are counted, not assumed to be 10%, because some sensors take only a few discrete values.
    """
    qs = np.linspace(0, 1, bins + 1)[1:-1]
    out = []
    for j in range(values.shape[1]):
        edges = np.unique(np.quantile(values[:, j], qs))
        counts = np.bincount(np.searchsorted(edges, values[:, j], side="right"), minlength=len(edges) + 1)
        out.append({"edges": edges.tolist(), "expected": (counts / counts.sum()).tolist()})
    return out


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, dtype="float64"), eps, None)
    a = np.clip(np.asarray(actual, dtype="float64"), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


class DriftMonitor:
    """Keeps the most recent sensor rows and scores them against the reference."""

    def __init__(self, sensors: list[str], reference: list[dict], window: int = 600, min_rows: int = 200):
        self.sensors = sensors
        self.edges = [np.asarray(r["edges"]) for r in reference]
        self.expected = [np.asarray(r["expected"]) for r in reference]
        self.rows: deque[np.ndarray] = deque(maxlen=window)
        self.min_rows = min_rows

    def add(self, rows: np.ndarray) -> None:
        for r in np.asarray(rows, dtype="float64"):
            self.rows.append(r)

    def scores(self) -> dict[str, float] | None:
        if len(self.rows) < self.min_rows:
            return None
        data = np.stack(self.rows)
        out = {}
        for j, s in enumerate(self.sensors):
            counts = np.bincount(np.searchsorted(self.edges[j], data[:, j], side="right"),
                                 minlength=len(self.expected[j]))
            out[s] = psi(self.expected[j], counts / counts.sum())
        return out

    def report(self) -> dict:
        sc = self.scores()
        if sc is None:
            return {"status": "collecting", "rows": len(self.rows), "needed": self.min_rows}
        worst = max(sc, key=sc.get)
        top = sc[worst]
        status = "drift" if top > PSI_DRIFT else "watch" if top > PSI_WARN else "stable"
        return {"status": status, "rows": len(self.rows), "max_psi": round(top, 4), "worst_sensor": worst,
                "psi": {k: round(v, 4) for k, v in sc.items()}}
