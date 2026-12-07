"""Draw the README figure from models/test_predictions.npz (written by src/train.py)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

d = np.load("models/test_predictions.npz")
true, pred, q = d["true"], d["pred"], float(d["radius"])
order = np.argsort(true)
x = np.arange(len(true))

fig, ax = plt.subplots(figsize=(10, 3.8), dpi=150)
ax.fill_between(x, np.maximum(pred[order] - q, 0), pred[order] + q, color=ORANGE, alpha=0.18, linewidth=0,
                label="90% range")
ax.plot(x, pred[order], color=ORANGE, linewidth=0, marker="o", markersize=3.5, label="Predicted")
ax.plot(x, true[order], color=BLUE, linewidth=2, label="Actual")
ax.set_title("Remaining useful life of the 100 test engines (sorted by actual life)", loc="left",
             fontweight="bold", color=TEXT)
ax.set_xlabel("Test engines", color=MUTED)
ax.set_ylabel("Cycles left (capped at 125)", color=MUTED)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(axis="y", color=GRID)
ax.tick_params(colors=MUTED)
ax.legend(loc="upper left", frameon=False, ncol=3)
fig.tight_layout()
Path("docs").mkdir(exist_ok=True)
fig.savefig("docs/rul_predictions.png")
print("Saved docs/rul_predictions.png")
