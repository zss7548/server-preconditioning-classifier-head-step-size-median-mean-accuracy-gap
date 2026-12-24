import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "head_r"
CLS = PROJECT / "out" / "cls" / "confirm"
NEXT = PROJECT / "out" / "head_next" / "main"
F_OUT = PROJECT / "out" / "head_f" / "main"
TZ = timezone(timedelta(hours=8))
WINDOW = list(range(410, 501, 10))
SEEDS = list(range(7501, 7509))

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def locate(method, agg, seed):
    step = "0.00125" if agg == "umean" else "0.0025"
    if method == "R":
        return OUT / "main" / f"R_nonhead_coord_{agg}_{step}_s{seed}" / "metrics.parquet"
    if method == "N":
        return NEXT / f"N_head_tensornorm_{agg}_{step}_s{seed}" / "metrics.parquet"
    if method == "F":
        return F_OUT / f"F_head_centerednorm_{agg}_{step}_s{seed}" / "metrics.parquet"
    return CLS / f"{method}_{agg}_{step}_s{seed}" / "metrics.parquet"

def window_pp(path):
    frame = pd.read_parquet(path, columns=["round", "test_acc"])
    part = frame[frame["round"].isin(WINDOW)].sort_values("round")
    if list(part["round"]) != WINDOW:
        raise RuntimeError(f"window incomplete: {path}")
    values = part["test_acc"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or values.max() > 1.5:
        raise RuntimeError(f"bad test scale: {path}")
    return float(values.mean() * 100.0)

def paired(values):
    sample = np.asarray(values, dtype=float)
    n = int(sample.size)
    mean = float(sample.mean())
    sd = float(sample.std(ddof=1))
    df = n - 1
    crit = float(stats.t.ppf(0.975, df))
    se = sd / np.sqrt(n)
    test = stats.ttest_1samp(sample, 0.0)
    nonzero = sample[sample != 0]
    sign = stats.binomtest(int((nonzero > 0).sum()), int(nonzero.size), 0.5, alternative="two-sided")
    return {
        "n": n, "mean": mean, "sd": sd, "df": df, "t_crit": crit,
        "ci_low": float(mean - crit * se), "ci_high": float(mean + crit * se),
        "t": float(test.statistic), "p": float(test.pvalue),
        "n_pos": int((sample > 0).sum()), "n_neg": int((sample < 0).sum()),
        "sign_p": float(sign.pvalue),
    }

def holm(pairs):
    order = sorted(pairs, key=lambda item: item[1])
    out = {}
    running = 0.0
    size = len(order)
    for rank, (name, raw) in enumerate(order):
        value = min(1.0, (size - rank) * raw)
        value = max(running, value)
        running = value
        out[name] = value
    return out

def main():
    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
    mains = list((OUT / "main").glob("*/DONE"))
    if len(mains) < 16:
        raise SystemExit(f"main runs incomplete: {len(mains)}")
    exposure = OUT / "EXPOSURE_LOG.md"
    exposure.write_text(
        exposure.read_text(encoding="utf-8").rstrip()
        + f"\n\n{now()}：主队列和验证选择已经结束。从这时开始读取 R 与复用基线的测试准确率。\n",
        encoding="utf-8",
    )
    methods = ["L", "H_fc2", "R", "C", "N", "F"]
    rows = []
    curves = []
    windows = []
    for seed in SEEDS:
        record = {"seed": seed}
        for method in methods:
            for agg in ("umean", "cwmed"):
                path = locate(method, agg, seed)
                record[f"{method}_{agg}"] = window_pp(path)
                frame = pd.read_parquet(path, columns=["round", "test_acc"])
                for _, item in frame.iterrows():
                    if int(item["round"]) in WINDOW:
                        windows.append({
                            "method": method, "agg": agg, "seed": seed, "round": int(item["round"]),
                            "test_acc": float(item["test_acc"]), "source": str(path),
                        })
                if method in ("L", "H_fc2", "R", "C"):
                    part = frame[(frame["round"] > 0) & (frame["round"] % 10 == 0)]
                    for _, item in part.iterrows():
                        curves.append({
                            "method": method, "agg": agg, "seed": seed, "round": int(item["round"]),
                            "acc_pp": float(item["test_acc"]) * 100.0,
                        })
        for method in methods:
            record[f"D_{method}"] = record[f"{method}_cwmed"] - record[f"{method}_umean"]
        record["A"] = record["D_C"] - record["D_R"]
        record["H_minus_L"] = record["D_H_fc2"] - record["D_L"]
        record["B"] = record["A"] - record["H_minus_L"]
        record["R_minus_L"] = record["D_R"] - record["D_L"]
        record["C_minus_H"] = record["D_C"] - record["D_H_fc2"]
        record["identity_interaction"] = record["B"] - (record["A"] - record["H_minus_L"])
        record["identity_path"] = (record["D_C"] - record["D_L"]) - (record["A"] + record["R_minus_L"])
        rows.append(record)
    by_seed = pd.DataFrame(rows)
    effects = {
        "A": paired(by_seed["A"]),
        "B": paired(by_seed["B"]),
        "H_minus_L": paired(by_seed["H_minus_L"]),
        "R_minus_L": paired(by_seed["R_minus_L"]),
        "C_minus_H": paired(by_seed["C_minus_H"]),
    }
    for agg in ("umean", "cwmed"):
        effects[f"C_minus_R_{agg}"] = paired(by_seed[f"C_{agg}"] - by_seed[f"R_{agg}"])
        effects[f"H_minus_L_{agg}"] = paired(by_seed[f"H_fc2_{agg}"] - by_seed[f"L_{agg}"])
        effects[f"R_minus_L_{agg}"] = paired(by_seed[f"R_{agg}"] - by_seed[f"L_{agg}"])
        effects[f"C_minus_H_{agg}"] = paired(by_seed[f"C_{agg}"] - by_seed[f"H_fc2_{agg}"])
    adjusted = holm([("A", effects["A"]["p"]), ("B", effects["B"]["p"])])
    for name in ("A", "B"):
        effects[name]["holm_p"] = adjusted[name]
    by_seed.to_csv(OUT / "summary_by_seed.csv", index=False)
    by_seed.melt(id_vars=["seed"], value_vars=["A", "B", "H_minus_L", "R_minus_L", "C_minus_H"], var_name="effect", value_name="diff_pp").to_csv(
        OUT / "paired_effects.csv", index=False,
    )
    pd.DataFrame([{"effect": name, **value} for name, value in effects.items()]).to_csv(OUT / "paired_effects_summary.csv", index=False)
    pd.DataFrame(windows).to_csv(OUT / "baseline_window_rows.csv", index=False)
    curve = pd.DataFrame(curves)
    curve_mean = curve.groupby(["method", "agg", "round"], as_index=False)["acc_pp"].agg(mean="mean", sd="std")
    curve_mean.to_csv(OUT / "accuracy_curves.csv", index=False)
    absolute = []
    for method in methods:
        for agg in ("umean", "cwmed"):
            values = by_seed[f"{method}_{agg}"].to_numpy(dtype=float)
            absolute.append({"method": method, "agg": agg, "n": 8, "mean_pp": float(values.mean()), "sd_pp": float(values.std(ddof=1))})
    pd.DataFrame(absolute).to_csv(OUT / "absolute_accuracy.csv", index=False)
    diag_rows = []
    for path in sorted((OUT / "main").glob("*/diag_head.csv")):
        frame = pd.read_csv(path)
        frame = frame[frame["record_kind"] == "R"]
        for (layer, is_head), group in frame.groupby(["layer", "is_head"]):
            diag_rows.append({
                "run": path.parent.name,
                "agg": "cwmed" if "_cwmed_" in path.parent.name else "umean",
                "layer": layer,
                "is_head": bool(is_head),
                "mean_dist_uC": float(group["dist_u_uC"].mean()),
                "max_dist_uC": float(group["dist_u_uC"].max()),
                "mean_dist_uL": float(group["dist_u_uL"].mean()),
                "max_dist_uL": float(group["dist_u_uL"].max()),
                "mean_cos_uC": float(group["cos_u_uC"].dropna().mean()) if group["cos_u_uC"].notna().any() else None,
                "mean_cos_uL": float(group["cos_u_uL"].dropna().mean()) if group["cos_u_uL"].notna().any() else None,
                "mean_offset_sqfrac_dim0": float(group["offset_sqfrac_dim0"].mean()) if group["offset_sqfrac_dim0"].notna().any() else None,
                "mean_energy_head": float(group["energy_head"].mean()),
                "mean_energy_nonhead": float(group["energy_nonhead"].mean()),
            })
    pd.DataFrame(diag_rows).to_csv(OUT / "head_diag_summary.csv", index=False)
    plot(effects, curve_mean)
    payload = {
        "written_at": now(),
        "effects": effects,
        "absolute": absolute,
        "max_abs_identity_interaction": float(by_seed["identity_interaction"].abs().max()),
        "max_abs_identity_path": float(by_seed["identity_path"].abs().max()),
    }
    (OUT / "stats.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY_OK", flush=True)

def plot(effects, curve_mean):
    fig, axis = plt.subplots(figsize=(7.4, 3.8))
    labels = ["A D(C)-D(R)", "B 交互", "D(H)-D(L)", "D(R)-D(L)"]
    keys = ["A", "B", "H_minus_L", "R_minus_L"]
    means = [effects[key]["mean"] for key in keys]
    low = [effects[key]["mean"] - effects[key]["ci_low"] for key in keys]
    high = [effects[key]["ci_high"] - effects[key]["mean"] for key in keys]
    axis.errorbar(means, np.arange(len(keys)), xerr=[low, high], fmt="o", color="#1f4e79", capsize=3)
    axis.axvline(0.0, color="#888888", linewidth=0.8)
    axis.set_yticks(np.arange(len(keys)))
    axis.set_yticklabels(labels)
    axis.set_xlabel("pp，95% 边际区间")
    axis.set_title("R 固定步长，配对差值")
    fig.tight_layout()
    fig.savefig(OUT / "effects.png", dpi=140)
    plt.close(fig)
    colors = {"L": "#4c78a8", "H_fc2": "#54a24b", "R": "#e45756", "C": "#f58518"}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    for axis, agg in zip(axes, ("umean", "cwmed")):
        part = curve_mean[curve_mean["agg"] == agg]
        for method, group in part.groupby("method"):
            group = group.sort_values("round")
            axis.plot(group["round"], group["mean"], label=method, color=colors[method], linewidth=1.4)
        axis.axvspan(410, 500, color="#dddddd", zorder=0)
        axis.set_title(agg)
        axis.set_xlabel("轮")
        axis.set_ylabel("测试准确率均值（%）")
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_curves.png", dpi=140)
    plt.close(fig)

if __name__ == "__main__":
    main()
