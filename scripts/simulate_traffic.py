"""Send realistic traffic to the API, then simulate a faulty sensor to trigger the drift alarm.

    python scripts/simulate_traffic.py --url http://localhost:8000          # a running API
    python scripts/simulate_traffic.py --local --plot docs/drift_demo.png   # in-process, draws a figure

Each round sends the latest history of every test engine (one cycle further each round).
From --fault-round onward, sensor s11 reads +0.6 too high, like a sensor that lost calibration.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from turboguard.data import BASE_URL, SENSORS, read_split

FAULT_SENSOR, FAULT_OFFSET = "s11", 0.6


def fleet_payload(test, cut: int, fault: bool) -> dict:
    engines = []
    for unit, g in test.groupby("unit"):
        rows = g[SENSORS].iloc[: max(1, len(g) - cut)].tail(30).copy()
        if fault:
            rows.loc[rows.index[-1], FAULT_SENSOR] += FAULT_OFFSET
        engines.append({"engine_id": f"engine-{unit}", "readings": rows.round(4).to_dict("records")})
    return {"engines": engines}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--local", action="store_true", help="run the API in-process instead of over HTTP")
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--fault-round", type=int, default=12)
    ap.add_argument("--plot", default="")
    args = ap.parse_args()

    test = read_split("test", os.getenv("CMAPSS_DATA", BASE_URL))
    if args.local:
        from fastapi.testclient import TestClient

        from api.main import app

        client = TestClient(app)
        client.__enter__()
        post, get = client.post, client.get
    else:
        import requests

        def post(path, json):
            return requests.post(args.url + path, json=json, timeout=30)

        def get(path):
            return requests.get(args.url + path, timeout=30)

    history = []
    for rnd in range(args.rounds):
        fault = rnd >= args.fault_round
        r = post("/predict/fleet", json=fleet_payload(test, args.rounds - rnd, fault)).json()
        d = get("/drift").json()
        history.append((rnd, fault, d.get("max_psi"), d.get("psi", {}).get(FAULT_SENSOR), r["summary"]))
        print(f"round {rnd:2d} {'FAULT' if fault else 'ok   '} drift={d['status']:10s} "
              f"max_psi={d.get('max_psi', '-')}  {r['summary']}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rounds = [h[0] for h in history if h[2] is not None]
        s11 = [h[3] for h in history if h[2] is not None]
        fig, ax = plt.subplots(figsize=(10, 3.4), dpi=150)
        ax.plot(rounds, s11, color="#257de0", linewidth=2, marker="o", markersize=4,
                label=f"PSI of {FAULT_SENSOR}")
        ax.axhline(0.25, color="#ec4647", linewidth=1.2, linestyle="--", label="Drift alarm (PSI 0.25)")
        ax.axvspan(args.fault_round - 0.5, args.rounds - 0.5, color="#f2a600", alpha=0.12, linewidth=0,
                   label="Sensor fault injected")
        ax.set_title("Drift monitor: a miscalibrated sensor is caught within a few rounds", loc="left",
                     fontweight="bold")
        ax.set_xlabel("Round of fleet traffic (100 engines each)")
        ax.set_ylabel("PSI")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6")
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        Path(args.plot).parent.mkdir(exist_ok=True)
        fig.savefig(args.plot)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
