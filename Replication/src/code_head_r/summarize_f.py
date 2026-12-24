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
OUT = PROJECT / "out" / "head_f"
CLS = PROJECT / "out" / "cls" / "confirm"
NEXT = PROJECT / "out" / "head_next" / "main"
TZ = timezone(timedelta(hours=8))
WINDOW = list(range(410, 501, 10))
SEEDS = list(range(7501, 7509))

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def locate(method, agg, seed):
    step = "0.00125" if agg == "umean" else "0.0025"
    if method == "F":
        return OUT / "main" / f"F_head_centerednorm_{agg}_{step}_s{seed}" / "metrics.parquet"
    if method == "N":
        return NEXT / f"N_head_tensornorm_{agg}_{step}_s{seed}" / "metrics.parquet"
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
    exposure = OUT / "EXPOSURE_LOG.md"
    exposure.write_text(
        exposure.read_text(encoding="utf-8").rstrip()
        + f"\n\n{now()}：28 个预定 run 已完成，没有边界扩展。从这时开始读取 F 与复用基线的测试准确率。\n",
        encoding="utf-8",
    )
    methods = ["L", "C", "H_fc2", "N", "F"]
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
                part = frame[(frame["round"] > 0) & (frame["round"] % 10 == 0)]
                for _, item in part.iterrows():
                    curves.append({
                        "method": method, "agg": agg, "seed": seed, "round": int(item["round"]),
                        "acc_pp": float(item["test_acc"]) * 100.0,
                    })
        for method in methods:
            record[f"D_{method}"] = record[f"{method}_cwmed"] - record[f"{method}_umean"]
        record["E1"] = record["D_H_fc2"] - record["D_F"]
        record["E2"] = record["D_F"] - record["D_N"]
        record["H_minus_N"] = record["D_H_fc2"] - record["D_N"]
        record["algebra"] = record["E1"] + record["E2"] - record["H_minus_N"]
        rows.append(record)
    by_seed = pd.DataFrame(rows)
    effects = {
        "E1": paired(by_seed["E1"]),
        "E2": paired(by_seed["E2"]),
        "H_minus_N": paired(by_seed["H_minus_N"]),
        "F_minus_L": paired(by_seed["D_F"] - by_seed["D_L"]),
        "H_minus_L": paired(by_seed["D_H_fc2"] - by_seed["D_L"]),
        "C_minus_H": paired(by_seed["D_C"] - by_seed["D_H_fc2"]),
    }
    for agg in ("umean", "cwmed"):
        effects[f"H_minus_F_{agg}"] = paired(by_seed[f"H_fc2_{agg}"] - by_seed[f"F_{agg}"])
        effects[f"F_minus_N_{agg}"] = paired(by_seed[f"F_{agg}"] - by_seed[f"N_{agg}"])
        effects[f"F_minus_L_{agg}"] = paired(by_seed[f"F_{agg}"] - by_seed[f"L_{agg}"])
    adjusted = holm([("E1", effects["E1"]["p"]), ("E2", effects["E2"]["p"])])
    for name in ("E1", "E2"):
        effects[name]["holm_p"] = adjusted[name]
    by_seed.to_csv(OUT / "summary_by_seed.csv", index=False)
    seed_effects = by_seed.melt(id_vars=["seed"], value_vars=["E1", "E2", "H_minus_N"], var_name="effect", value_name="diff_pp")
    seed_effects.to_csv(OUT / "paired_effects.csv", index=False)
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
        for layer, group in frame.groupby("layer"):
            diag_rows.append({
                "run": path.parent.name,
                "layer": layer,
                "mean_offset_sqfrac_uF": float(group["offset_sqfrac_uF"].mean()),
                "mean_norm_match_error": float(group["norm_match_error"].abs().mean()),
                "max_norm_match_error": float(group["norm_match_error"].abs().max()),
                "mean_centered_norm_error": float(group["centered_norm_error"].abs().mean()),
                "mean_offset_vector_error": float(group["offset_vector_error"].mean()),
                "mean_nonhead_l_diff": float(group["nonhead_l_diff"].mean()),
                "mean_cos_Pf_Pl": float(group["cos_Pf_Pl"].mean()),
            })
    pd.DataFrame(diag_rows).to_csv(OUT / "head_diag_summary.csv", index=False)
    plot(by_seed, effects, curve_mean)
    payload = {
        "written_at": now(),
        "effects": effects,
        "absolute": absolute,
        "max_abs_algebra": float(by_seed["algebra"].abs().max()),
    }
    (OUT / "stats.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY_OK", flush=True)

def plot(by_seed, effects, curve_mean):
    fig, axis = plt.subplots(figsize=(7.2, 3.6))
    labels = ["E1 D(H)-D(F)", "E2 D(F)-D(N)", "D(H)-D(N)"]
    keys = ["E1", "E2", "H_minus_N"]
    means = [effects[key]["mean"] for key in keys]
    low = [effects[key]["mean"] - effects[key]["ci_low"] for key in keys]
    high = [effects[key]["ci_high"] - effects[key]["mean"] for key in keys]
    axis.errorbar(means, np.arange(len(keys)), xerr=[low, high], fmt="o", color="#1f4e79", capsize=3)
    axis.axvline(0.0, color="#888888", linewidth=0.8)
    axis.set_yticks(np.arange(len(keys)))
    axis.set_yticklabels(labels)
    axis.set_xlabel("pp，95% 边际区间")
    axis.set_title("F 固定步长，配对差值")
    fig.tight_layout()
    fig.savefig(OUT / "effects.png", dpi=140)
    plt.close(fig)
    colors = {"L": "#4c78a8", "C": "#f58518", "H_fc2": "#54a24b", "N": "#e45756", "F": "#b279a2"}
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
