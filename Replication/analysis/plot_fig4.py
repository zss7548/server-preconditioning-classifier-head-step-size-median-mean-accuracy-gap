from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "figures" / "reproduced"


def lookup(df, **kwargs):
    m = df
    for key, value in kwargs.items():
        if key in {"server_lr", "head_multiplier"}:
            m = m[np.isclose(m[key].astype(float), float(value))]
        else:
            m = m[m[key] == value]
    if len(m) != 1:
        raise ValueError(kwargs)
    return float(m.accuracy_pct_410_500.iloc[0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s1 = pd.read_csv(DATA / "Data_Table_S1.csv")
    sweep = s1[(s1.cohort == "development_sweep") & (s1.evaluation == "validation")]
    step = s1[(s1.cohort == "step_test") & (s1.model == "SmallCNN") & (s1.evaluation == "test")]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))

    ax = axes[0]
    for operator, color in [("L", "#2364A2"), ("H", "#BA4A16")]:
        xs = []
        ys = []
        for gamma in sorted(sweep.head_multiplier.unique()):
            vals = []
            for seed in sorted(sweep.seed.unique()):
                d = lookup(sweep, seed=seed, operator=operator, aggregator="cwmed", head_multiplier=gamma, server_lr=0.0025 if operator == "L" else 0.0025) - lookup(
                    sweep, seed=seed, operator=operator, aggregator="umean", head_multiplier=gamma, server_lr=0.00125 if operator == "L" else 0.00125
                )
                vals.append(d)
            xs.append(gamma)
            ys.append(float(np.mean(vals)))
        ax.plot(xs, ys, marker="o", color=color, label=operator)
    ax.axhline(0.0, color="#526474", linewidth=0.8)
    ax.set_xlabel("Head multiplier")
    ax.set_ylabel("Median minus mean gap (pp)")
    ax.set_title("Development sweep")
    ax.legend(frameon=False)

    ax = axes[1]
    labels = []
    series = {"E(1)": [], "E(1/64)": [], "K": []}
    for seed in sorted(step.seed.unique()):
        def gap(op, gamma):
            return lookup(step, seed=seed, operator=op, aggregator="cwmed", server_lr=0.0025, head_multiplier=gamma) - lookup(
                step, seed=seed, operator=op, aggregator="umean", server_lr=0.00125, head_multiplier=gamma
            )
        e1 = gap("H", 1.0) - gap("L", 1.0)
        et = gap("H", 0.015625) - gap("L", 0.015625)
        labels.append(str(seed))
        series["E(1)"].append(e1)
        series["E(1/64)"].append(et)
        series["K"].append(e1 - et)
    x = np.arange(len(labels))
    width = 0.25
    ax.bar(x - width, series["E(1)"], width, label="E(1)", color="#2364A2")
    ax.bar(x, series["E(1/64)"], width, label="E(1/64)", color="#087D72")
    ax.bar(x + width, series["K"], width, label="K", color="#BA4A16")
    ax.axhline(0.0, color="#526474", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45)
    ax.set_ylabel("Paired difference (pp)")
    ax.set_title("Confirmation seeds")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUT / "Figure_4_from_source.pdf")
    fig.savefig(OUT / "Figure_4_from_source.png", dpi=200)
    pd.DataFrame({"seed": labels, **series}).to_csv(OUT / "Figure_4_panel_b.csv", index=False)
    print(OUT / "Figure_4_from_source.pdf")


if __name__ == "__main__":
    main()
