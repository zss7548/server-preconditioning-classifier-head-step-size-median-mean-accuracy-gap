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


def mean_ci(values):
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    tcrit = 2.3646242515927844 if len(x) == 8 else 2.2621571627409915 if len(x) == 10 else 2.131449545559323 if len(x) == 16 else 1.96
    return mean, mean - tcrit * se, mean + tcrit * se


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def plot_fig1():
    mech = pd.read_csv(DATA / "mechA" / "per_seed_effects.csv")
    res = pd.read_csv(DATA / "B" / "per_seed_effects.csv")
    fig1b = pd.read_csv(DATA / "figures" / "fig1b_lr_ranking.csv")
    fig1c = pd.read_csv(DATA / "figures" / "fig1c_aggregator_ranking.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    labels = ["SmallCNN", "ResNet-8-GN"]
    d0 = [mech.D_S0.mean(), res.D_S0.mean()]
    d3 = [mech.D_S3.mean(), res.D_S3.mean()]
    x = np.arange(2)
    axes[0].bar(x - 0.18, d0, 0.36, label="S0")
    axes[0].bar(x + 0.18, d3, 0.36, label="S3")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("D (pp)")
    axes[0].legend(frameon=False)
    for gamma, marker in [(1.0, "o"), (0.015625, "s")]:
        sub = fig1b[np.isclose(fig1b.head_multiplier, gamma)]
        axes[1].plot([0.00125, 0.0025], [sub["acc_eta_0.00125"].mean(), sub["acc_eta_0.0025"].mean()], marker=marker, label=str(gamma))
    axes[1].set_xlabel("Server learning rate")
    axes[1].set_ylabel("Mean accuracy (%)")
    axes[1].legend(frameon=False)
    axes[2].plot([1, 2], [fig1c.umean_gamma_1.mean(), fig1c.umean_gamma_1_64.mean()], marker="o", label="umean")
    axes[2].plot([1, 2], [fig1c.cwmed_gamma_1.mean(), fig1c.cwmed_gamma_1_64.mean()], marker="s", label="cwmed")
    axes[2].set_xticks([1, 2])
    axes[2].set_xticklabels(["1", "1/64"])
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].legend(frameon=False)
    save(fig, "Figure_1_from_source")


def plot_fig2():
    mech = pd.read_csv(DATA / "mechA" / "per_seed_effects.csv")
    res = pd.read_csv(DATA / "B" / "per_seed_effects.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, df, title, ops in [
        (axes[0], mech, "SmallCNN", ["S1", "S3", "G", "L", "C"]),
        (axes[1], res, "ResNet-8-GN", ["S1", "S3", "L", "C"]),
    ]:
        xs = []
        ys = []
        for op in ops:
            dx = (df[f"A_{op}_umean"] - df["A_S0_umean"]).mean()
            dy = (df[f"A_{op}_cwmed"] - df["A_S0_cwmed"]).mean()
            xs.append(dx)
            ys.append(dy)
            ax.scatter(dx, dy)
            ax.text(dx, dy, op)
        lims = [min(xs + ys) - 0.5, max(xs + ys) + 0.5]
        ax.plot(lims, lims, color="#A9B6C3", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Mean change vs S0 (pp)")
        ax.set_ylabel("Median change vs S0 (pp)")
    save(fig, "Figure_2_from_source")


def plot_fig3():
    hr = pd.read_csv(DATA / "head_r" / "summary_by_seed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ops = ["L", "H_fc2", "R", "C", "N"]
    labels = ["L", "H", "R", "C", "N"]
    means = [hr[f"D_{op}"].mean() for op in ops]
    axes[0].bar(labels, means, color="#2364A2")
    axes[0].set_ylabel("D (pp)")
    axes[1].scatter(range(1, 9), hr.D_H_fc2 - hr.D_L, label="H-L")
    axes[1].scatter(range(1, 9), hr.D_C - hr.D_R, label="C-R")
    axes[1].set_xlabel("Seed index")
    axes[1].set_ylabel("Paired difference (pp)")
    axes[1].legend(frameon=False)
    save(fig, "Figure_3_from_source")


def plot_figc1():
    z = pd.read_csv(DATA / "figC1" / "historical_z_windows.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for window, marker in [("110_500", "o"), ("410_500", "s")]:
        sub = z[z.window == window]
        ax.plot(sub.setting, sub["mean"], marker=marker, linestyle="none", label=window)
    ax.set_ylabel("Q5-Q1 of J (pp)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False)
    save(fig, "Figure_C1_from_source")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_figc1()
    print(OUT)


if __name__ == "__main__":
    main()
