import hashlib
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
OUT = PROJECT / "out" / "head_next"
CLS = PROJECT / "out" / "cls" / "confirm"
B_OUT = PROJECT / "out" / "B" / "confirm"
TZ = timezone(timedelta(hours=8))
WINDOW = list(range(410, 501, 10))
CNN_SEEDS = list(range(7501, 7509))
RN_SEEDS = list(range(7401, 7411))

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def window_pp(path):
    frame = pd.read_parquet(path, columns=["round", "test_acc"])
    part = frame[frame["round"].isin(WINDOW)].sort_values("round")
    if part["round"].duplicated().any() or list(part["round"]) != WINDOW:
        raise RuntimeError(f"window incomplete: {path}")
    values = part["test_acc"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or values.max() > 1.5:
        raise RuntimeError(f"test accuracy scale or finiteness failed: {path}")
    return float(values.mean() * 100.0), part

def curve(path):
    frame = pd.read_parquet(path, columns=["round", "test_acc"])
    part = frame[(frame["round"] > 0) & (frame["round"] % 10 == 0)].sort_values("round")
    values = part["test_acc"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError(f"nonfinite curve: {path}")
    return part["round"].to_numpy(dtype=int), values * 100.0

def cnn_metrics(server, agg, seed):
    step = "0.00125" if agg == "umean" else "0.0025"
    if server == "N_head_tensornorm":
        return OUT / "main" / f"N_head_tensornorm_{agg}_{step}_s{seed}" / "metrics.parquet"
    return CLS / f"{server}_{agg}_{step}_s{seed}" / "metrics.parquet"

def rn_metrics(server, agg, seed):
    if server == "H_head_rn":
        return OUT / "main" / f"H_head_rn_{agg}_0.005_s{seed}" / "metrics.parquet"
    return B_OUT / f"{server}_{agg}_0.005_s{seed}" / "metrics.parquet"

def paired(values):
    sample = np.asarray(values, dtype=float)
    n = int(sample.size)
    mean = float(sample.mean())
    if n < 2:
        return {"n": n, "mean": mean, "sd": None, "ci_low": None, "ci_high": None, "t": None, "p": None, "df": None}
    sd = float(sample.std(ddof=1))
    df = n - 1
    if sd == 0.0:
        return {"n": n, "mean": mean, "sd": 0.0, "ci_low": mean, "ci_high": mean, "t": None, "p": None, "df": df, "degenerate": True}
    se = sd / np.sqrt(n)
    crit = float(stats.t.ppf(0.975, df))
    test = stats.ttest_1samp(sample, 0.0)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "df": df,
        "t_crit": crit,
        "ci_low": float(mean - crit * se),
        "ci_high": float(mean + crit * se),
        "t": float(test.statistic),
        "p": float(test.pvalue),
        "degenerate": False,
    }

def sign_test(values):
    sample = np.asarray(values, dtype=float)
    nonzero = sample[sample != 0.0]
    n = int(nonzero.size)
    if n == 0:
        return {"n_nonzero": 0, "n_positive": 0, "n_negative": 0, "p": None}
    positive = int((nonzero > 0).sum())
    result = stats.binomtest(positive, n, 0.5, alternative="two-sided")
    return {
        "n_nonzero": n,
        "n_positive": positive,
        "n_negative": int(n - positive),
        "n_zero_excluded": int(sample.size - n),
        "p": float(result.pvalue),
    }

def holm(named):
    order = sorted(named, key=lambda item: item[1])
    adjusted = {}
    running = 0.0
    size = len(order)
    for rank, (name, raw) in enumerate(order):
        value = min(1.0, (size - rank) * raw)
        value = max(value, running)
        running = value
        adjusted[name] = value
    return adjusted

def load_branch(kind):
    seeds = CNN_SEEDS if kind == "cnn" else RN_SEEDS
    methods = ["L", "C", "H_fc2", "N_head_tensornorm"] if kind == "cnn" else ["L", "C", "H_head_rn"]
    locator = cnn_metrics if kind == "cnn" else rn_metrics
    rows = []
    curves = []
    windows = []
    for seed in seeds:
        record = {"branch": kind, "seed": seed}
        for method in methods:
            for agg in ("umean", "cwmed"):
                path = locator(method, agg, seed)
                acc, part = window_pp(path)
                record[f"{method}_{agg}"] = acc
                rounds, series = curve(path)
                for rnd, value in zip(rounds, series):
                    curves.append({"branch": kind, "method": method, "agg": agg, "seed": seed, "round": int(rnd), "acc_pp": float(value)})
                for _, item in part.iterrows():
                    windows.append({
                        "branch": kind, "method": method, "agg": agg, "seed": seed,
                        "round": int(item["round"]), "test_acc": float(item["test_acc"]),
                        "source": str(path),
                    })
        for method in methods:
            record[f"D_{method}"] = record[f"{method}_cwmed"] - record[f"{method}_umean"]
        rows.append(record)
    return pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame(windows)

def add_effects(frame, definitions):
    seed_rows = []
    summaries = []
    for name, label, branch, expression in definitions:
        values = []
        for _, row in frame[frame["branch"] == branch].iterrows():
            value = float(expression(row))
            values.append(value)
            seed_rows.append({"effect": name, "label": label, "branch": branch, "seed": int(row["seed"]), "diff_pp": value})
        summary = paired(values)
        summary.update({"effect": name, "label": label, "branch": branch, "sign": sign_test(values)})
        summaries.append(summary)
    return seed_rows, summaries

def main():
    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
    exposure = OUT / "EXPOSURE_LOG.md"
    previous = exposure.read_text(encoding="utf-8") if exposure.exists() else ""
    exposure.write_text(
        previous.rstrip() + f"\n\n{now()}：预定主 run 与四个调参格都已完成，且没有触发边界扩展。从这时开始读取主 run 和复用基线的测试准确率，用于本轮汇总。\n",
        encoding="utf-8",
    )
    cnn, cnn_curves, cnn_windows = load_branch("cnn")
    rn, rn_curves, rn_windows = load_branch("rn")
    by_seed = pd.concat([cnn, rn], ignore_index=True)
    curves = pd.concat([cnn_curves, rn_curves], ignore_index=True)
    windows = pd.concat([cnn_windows, rn_windows], ignore_index=True)

    definitions = [
        ("cnn_head_extra", "头部额外收益 D(H)-D(L)", "cnn", lambda r: r["D_H_fc2"] - r["D_L"]),
        ("cnn_norm_gain", "范数匹配收益 D(N)-D(L)", "cnn", lambda r: r["D_N_head_tensornorm"] - r["D_L"]),
        ("cnn_direction_remainder", "方向相关剩余差异 D(H)-D(N)", "cnn", lambda r: r["D_H_fc2"] - r["D_N_head_tensornorm"]),
        ("cnn_gap_hc", "H 与 C 的差距 D(C)-D(H)", "cnn", lambda r: r["D_C"] - r["D_H_fc2"]),
        ("cnn_full_coord", "全坐标额外收益 D(C)-D(L)", "cnn", lambda r: r["D_C"] - r["D_L"]),
        ("rn_head_localization", "头部定位收益 D(Hrn)-D(L)", "rn", lambda r: r["D_H_head_rn"] - r["D_L"]),
        ("rn_full_coord", "全坐标额外收益 D(C)-D(L)", "rn", lambda r: r["D_C"] - r["D_L"]),
        ("rn_unrecovered", "未恢复差距 D(C)-D(Hrn)", "rn", lambda r: r["D_C"] - r["D_H_head_rn"]),
    ]
    for branch, methods in (("cnn", ["L", "C", "H_fc2", "N_head_tensornorm"]), ("rn", ["L", "C", "H_head_rn"])):
        for agg in ("umean", "cwmed"):
            for left, right in zip(methods, methods):
                pass
            pairs = []
            for i, left in enumerate(methods):
                for right in methods[i + 1:]:
                    pairs.append((left, right))
            for left, right in pairs:
                definitions.append((
                    f"{branch}_{left}_minus_{right}_{agg}",
                    f"{left} - {right} ({agg})",
                    branch,
                    lambda r, left=left, right=right, agg=agg: r[f"{left}_{agg}"] - r[f"{right}_{agg}"],
                ))
    seed_rows, summaries = add_effects(by_seed, definitions)
    primary = [item for item in summaries if item["effect"] in ("cnn_direction_remainder", "rn_head_localization")]
    adjusted = holm([(item["effect"], item["p"]) for item in primary])
    for item in summaries:
        item["holm_p"] = adjusted.get(item["effect"])
        item["in_holm_family"] = item["effect"] in adjusted

    by_seed.to_csv(OUT / "summary_by_seed.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(OUT / "paired_effects.csv", index=False)
    flat = []
    for item in summaries:
        row = {key: value for key, value in item.items() if key != "sign"}
        row.update({f"sign_{key}": value for key, value in item["sign"].items()})
        flat.append(row)
    pd.DataFrame(flat).to_csv(OUT / "paired_effects_summary.csv", index=False)
    windows.to_csv(OUT / "baseline_window_rows.csv", index=False)
    curve_mean = curves.groupby(["branch", "method", "agg", "round"], as_index=False)["acc_pp"].agg(mean="mean", sd="std")
    curve_mean.to_csv(OUT / "accuracy_curves.csv", index=False)
    absolute = []
    for branch, methods in (("cnn", ["L", "C", "H_fc2", "N_head_tensornorm"]), ("rn", ["L", "C", "H_head_rn"])):
        part = by_seed[by_seed["branch"] == branch]
        for method in methods:
            for agg in ("umean", "cwmed"):
                values = part[f"{method}_{agg}"].to_numpy(dtype=float)
                absolute.append({
                    "branch": branch, "method": method, "agg": agg, "n": int(values.size),
                    "mean_pp": float(values.mean()), "sd_pp": float(values.std(ddof=1)),
                })
    pd.DataFrame(absolute).to_csv(OUT / "absolute_accuracy.csv", index=False)

    diag_rows = []
    for path in sorted((OUT / "main").glob("*/diag_head.csv")):
        frame = pd.read_csv(path)
        diag_rows.append({
            "run": path.parent.name,
            "rows": int(len(frame)),
            "layers": ",".join(sorted(set(frame["layer"]))),
            "mean_abs_norm_match_error": float(frame["norm_match_error"].abs().mean()),
            "max_abs_norm_match_error": float(frame["norm_match_error"].abs().max()),
            "mean_cos_uC_uL": float(frame["cos_uC_uL"].mean()),
        })
    pd.DataFrame(diag_rows).to_csv(OUT / "head_diag_summary.csv", index=False)

    plot_effects(summaries)
    plot_curves(curve_mean)
    write_manifest()
    payload = {
        "written_at": now(),
        "effects": flat,
        "absolute": absolute,
        "diag_mean_abs_norm_match_error": float(np.mean([row["mean_abs_norm_match_error"] for row in diag_rows])),
        "diag_max_abs_norm_match_error": float(np.max([row["max_abs_norm_match_error"] for row in diag_rows])),
    }
    (OUT / "stats.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY_OK", flush=True)

def plot_effects(summaries):
    wanted = [
        "cnn_head_extra", "cnn_norm_gain", "cnn_direction_remainder", "cnn_gap_hc",
        "rn_head_localization", "rn_full_coord", "rn_unrecovered",
    ]
    chosen = [item for item in summaries if item["effect"] in wanted]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    groups = {"cnn": axes[0], "rn": axes[1]}
    titles = {"cnn": "CNN 固定步长，配对差值", "rn": "RN8GN 固定步长，配对差值"}
    for branch, axis in groups.items():
        items = [item for item in chosen if item["branch"] == branch]
        ypos = np.arange(len(items))
        means = [item["mean"] for item in items]
        low = [item["mean"] - item["ci_low"] for item in items]
        high = [item["ci_high"] - item["mean"] for item in items]
        axis.errorbar(means, ypos, xerr=[low, high], fmt="o", color="#1f4e79", capsize=3)
        axis.axvline(0.0, color="#888888", linewidth=0.8)
        axis.set_yticks(ypos)
        axis.set_yticklabels([item["label"] for item in items])
        axis.set_xlabel("pp，95% 边际区间")
        axis.set_title(titles[branch])
    fig.tight_layout()
    fig.savefig(OUT / "effects.png", dpi=140)
    plt.close(fig)

def plot_curves(curve_mean):
    colors = {
        "L": "#4c78a8", "C": "#f58518", "H_fc2": "#54a24b",
        "N_head_tensornorm": "#e45756", "H_head_rn": "#54a24b",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    panels = [("cnn", "umean", axes[0, 0]), ("cnn", "cwmed", axes[0, 1]), ("rn", "umean", axes[1, 0]), ("rn", "cwmed", axes[1, 1])]
    for branch, agg, axis in panels:
        part = curve_mean[(curve_mean["branch"] == branch) & (curve_mean["agg"] == agg)]
        for method, group in part.groupby("method"):
            group = group.sort_values("round")
            axis.plot(group["round"], group["mean"], label=method, color=colors.get(method, "#333333"), linewidth=1.4)
        axis.axvspan(410, 500, color="#dddddd", zorder=0)
        axis.set_title(f"{branch} {agg}")
        axis.set_xlabel("轮")
        axis.set_ylabel("测试准确率均值（%）")
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_curves.png", dpi=140)
    plt.close(fig)

def write_manifest():
    timings = {}
    path = OUT / "timings.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                timings[row["run_id"]] = row["seconds"]
    rows = []
    for folder, phase in (("main", "confirm"), ("tune", "tune")):
        for dest in sorted((OUT / folder).iterdir()):
            metrics = dest / "metrics.parquet"
            spec = json.loads((dest / "spec.json").read_text(encoding="utf-8"))
            status = "done" if (dest / "DONE").exists() else "failed" if (dest / "FAILED").exists() else "stopped" if (dest / "STOP").exists() else "partial"
            rows.append({
                "run_id": spec["run_id"], "status": status, "phase": phase, "source": "new",
                "server": spec["server"], "model": spec["model"], "agg": spec["agg"],
                "step": spec["step"], "seed": spec["full_seed"], "seconds": timings.get(spec["run_id"]),
                "path": str(dest), "metrics_sha256": sha256(metrics) if metrics.exists() else "",
            })
    reused = []
    for seed in CNN_SEEDS:
        for server in ("L", "C", "H_fc2"):
            for agg, step in (("umean", 0.00125), ("cwmed", 0.0025)):
                reused.append((f"reused_{server}_{agg}_{step}_s{seed}", server, "smallcnn", agg, step, seed, cnn_metrics(server, agg, seed)))
    for seed in RN_SEEDS:
        for server in ("L", "C"):
            for agg in ("umean", "cwmed"):
                reused.append((f"reused_{server}_{agg}_0.005_s{seed}", server, "rn8gn", agg, 0.005, seed, rn_metrics(server, agg, seed)))
    for run_id, server, model, agg, step, seed, metrics in reused:
        rows.append({
            "run_id": run_id, "status": "reused", "phase": "confirm", "source": "historical",
            "server": server, "model": model, "agg": agg, "step": step, "seed": seed,
            "seconds": None, "path": str(metrics.parent), "metrics_sha256": sha256(metrics),
        })
    pd.DataFrame(rows).to_csv(OUT / "manifest.csv", index=False)

if __name__ == "__main__":
    main()
