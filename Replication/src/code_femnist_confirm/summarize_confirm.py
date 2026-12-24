import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from fm_run import OUT, confirm_jobs

WINDOW = list(range(410, 501, 10))
SUMMARY = OUT / "summary"
FAMILIES = ("T1", "T2", "T3")

def _status(path):
    if (path / "DONE").exists():
        return "DONE"
    if (path / "STOP").exists():
        return "STOP"
    if (path / "FAILED").exists():
        return "FAILED"
    return "RUNNING"

def _mean(frame, column):
    part = frame[column]
    if part.isna().any():
        return None
    return float(part.mean())

def paired(values):
    x = np.asarray(list(values), dtype=np.float64)
    n = int(x.size)
    out = {
        "n": n, "mean": None if n == 0 else float(x.mean()), "sd": None,
        "ci_low": None, "ci_high": None, "t": None, "df": None, "p": None,
        "tcrit": None, "positive": int(np.sum(x > 0)) if n else 0,
        "negative": int(np.sum(x < 0)) if n else 0, "zero": int(np.sum(x == 0)) if n else 0,
        "values": [float(v) for v in x], "degenerate": None,
    }
    if n < 2:
        out["degenerate"] = "too few pairs"
        return out
    sd = float(x.std(ddof=1))
    out["sd"] = sd
    out["df"] = n - 1
    if sd == 0.0:
        out["degenerate"] = "zero variance"
        return out
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    tstat = out["mean"] / se
    out["tcrit"] = tcrit
    out["t"] = float(tstat)
    out["p"] = float(2 * stats.t.sf(abs(tstat), n - 1))
    out["ci_low"] = float(out["mean"] - tcrit * se)
    out["ci_high"] = float(out["mean"] + tcrit * se)
    return out

def holm(named):
    order = sorted(named, key=lambda item: item["p"] if item["p"] is not None else 1.0)
    running = 0.0
    adjusted = {}
    m = len(order)
    for rank, item in enumerate(order):
        if item["p"] is None:
            adjusted[item["name"]] = None
            continue
        running = max(running, min(1.0, (m - rank) * item["p"]))
        adjusted[item["name"]] = float(running)
    return adjusted

def main():
    jobs = confirm_jobs()
    if len(jobs) != 64:
        raise SystemExit(f"plan is {len(jobs)}, expected 64")
    rows = []
    for job in jobs:
        dest = Path(job["dest"])
        status = _status(dest)
        row = {
            "run_id": job["run_id"], "server": job["server"], "agg": job["agg"],
            "full_seed": job["full_seed"], "status": status, "dest": str(dest),
        }
        if status == "RUNNING":
            rows.append(row)
            continue
        if status == "STOP" and (dest / "STOP").exists():
            row["stop"] = (dest / "STOP").read_text(encoding="utf-8").strip()
        if status == "FAILED" and (dest / "FAILED").exists():
            row["failed"] = (dest / "FAILED").read_text(encoding="utf-8").splitlines()[:2]
        metrics_path = dest / "metrics.parquet"
        if not metrics_path.exists():
            row["metrics"] = "missing"
            rows.append(row)
            continue
        metrics = pd.read_parquet(metrics_path)
        row["rounds"] = int(metrics["round"].max())
        window = metrics[metrics["round"].isin(WINDOW)]
        row["test_points"] = int(window["test_sample_acc"].notna().sum()) if "test_sample_acc" in window.columns else 0
        final = metrics[metrics["round"] == 500]
        row["heldout_present"] = bool(len(final) and final["heldout_sample_acc"].notna().all()) if "heldout_sample_acc" in metrics.columns else False
        if status == "DONE":
            row["test_sample"] = _mean(window, "test_sample_acc")
            row["test_user"] = _mean(window, "test_user_acc")
            row["test_n"] = int(window["test_n"].iloc[0])
            row["test_n_users"] = int(window["test_n_users"].iloc[0])
            row["heldout_sample"] = float(final["heldout_sample_acc"].iloc[0])
            row["heldout_user"] = float(final["heldout_user_acc"].iloc[0])
            row["held_n"] = int(final["held_n"].iloc[0])
            row["held_n_users"] = int(final["held_n_users"].iloc[0])
            outside = metrics.loc[~metrics["round"].isin(WINDOW), "test_sample_acc"]
            row["unplanned_test"] = int(outside.notna().sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    if (table["status"] == "RUNNING").any() or table["status"].isna().any():
        raise SystemExit("confirmation is still running; test metrics stay unread")
    if len(table) != 64:
        raise SystemExit("completion table is not 64 rows")
    SUMMARY.mkdir(parents=True, exist_ok=True)
    table.drop(columns=["dest"]).to_csv(SUMMARY / "completion.csv", index=False)

    done = table[table["status"] == "DONE"].copy()
    for column in ("test_sample", "test_user", "heldout_sample", "heldout_user"):
        done[column + "_pp"] = done[column] * 100.0

    def cell(server, agg, column):
        part = done[(done["server"] == server) & (done["agg"] == agg)].sort_values("full_seed")
        return part

    per_seed = []
    effects = []
    for seed in sorted(done["full_seed"].unique()):
        block = {}
        for server in ("L", "C", "H", "R"):
            for agg in ("umean", "cwmed"):
                part = cell(server, agg, "test_sample_pp")
                part = part[part["full_seed"] == seed]
                block[(server, agg)] = None if part.empty else float(part["test_sample_pp"].iloc[0])
                per_seed.append({
                    "full_seed": int(seed), "server": server, "agg": agg,
                    "test_sample_pp": None if part.empty else float(part["test_sample_pp"].iloc[0]),
                    "test_user_pp": None if part.empty else float(part["test_user_pp"].iloc[0]),
                    "heldout_sample_pp": None if part.empty else float(part["heldout_sample_pp"].iloc[0]),
                    "heldout_user_pp": None if part.empty else float(part["heldout_user_pp"].iloc[0]),
                    "status": "DONE" if not part.empty else "MISSING",
                })
        def d(server):
            left, right = block[(server, "cwmed")], block[(server, "umean")]
            if left is None or right is None:
                return None
            return left - right
        effects.append({
            "full_seed": int(seed),
            "D_L": d("L"), "D_C": d("C"), "D_H": d("H"), "D_R": d("R"),
            "T1": None if d("C") is None or d("L") is None else d("C") - d("L"),
            "T2": None if d("H") is None or d("L") is None else d("H") - d("L"),
            "T3": None if d("C") is None or d("R") is None else d("C") - d("R"),
        })
    per_seed_frame = pd.DataFrame(per_seed)
    effect_frame = pd.DataFrame(effects)
    per_seed_frame.to_csv(SUMMARY / "per_seed_accuracy.csv", index=False)
    effect_frame.to_csv(SUMMARY / "effects.csv", index=False)
    if per_seed_frame.duplicated(["full_seed", "server", "agg"]).any():
        raise SystemExit("stats join is not unique")

    tests = {}
    for name, column in (("T1", "T1"), ("T2", "T2"), ("T3", "T3")):
        values = effect_frame[column].dropna()
        item = paired(values)
        item["name"] = name
        item["planned_n"] = 8
        item["missing_seeds"] = [int(s) for s in effect_frame.loc[effect_frame[column].isna(), "full_seed"]]
        tests[name] = item
    adjusted = holm([{"name": name, "p": tests[name]["p"]} for name in FAMILIES])
    for name in FAMILIES:
        tests[name]["p_holm"] = adjusted[name]
        nonzero = tests[name]["positive"] + tests[name]["negative"]
        if nonzero and tests[name]["degenerate"] is None:
            sign = stats.binomtest(tests[name]["positive"], nonzero, 0.5)
            tests[name]["sign_p"] = float(sign.pvalue)
        else:
            tests[name]["sign_p"] = None

    gaps = {}
    for agg in ("umean", "cwmed"):
        for label, left, right in (("C-L", "C", "L"), ("H-L", "H", "L"), ("C-R", "C", "R")):
            paired_rows = []
            for seed in sorted(set(done["full_seed"])):
                a = cell(left, agg, "test_sample_pp")
                b = cell(right, agg, "test_sample_pp")
                a = a[a["full_seed"] == seed]
                b = b[b["full_seed"] == seed]
                if a.empty or b.empty:
                    continue
                paired_rows.append(float(a["test_sample_pp"].iloc[0] - b["test_sample_pp"].iloc[0]))
            gaps[f"{agg} {label}"] = paired(paired_rows)

    descriptive = {
        "D(R)-D(L)": paired((effect_frame["D_R"] - effect_frame["D_L"]).dropna()),
        "D(C)-D(H)": paired((effect_frame["D_C"] - effect_frame["D_H"]).dropna()),
        "T3-T2": paired((effect_frame["T3"] - effect_frame["T2"]).dropna()),
    }
    for name in ("D_L", "D_C", "D_H", "D_R"):
        descriptive[name] = paired(effect_frame[name].dropna())

    cells = []
    for server in ("L", "C", "H", "R"):
        for agg in ("umean", "cwmed"):
            part = cell(server, agg, "test_sample_pp")
            stats_row = paired(part["test_sample_pp"])
            user_row = paired(part["test_user_pp"])
            held_row = paired(part["heldout_sample_pp"])
            held_user = paired(part["heldout_user_pp"])
            cells.append({
                "server": server, "agg": agg, "n": int(len(part)),
                "test_sample_mean_pp": stats_row["mean"], "test_sample_sd_pp": stats_row["sd"],
                "test_sample_ci_low": stats_row["ci_low"], "test_sample_ci_high": stats_row["ci_high"],
                "test_user_mean_pp": user_row["mean"],
                "heldout_sample_mean_pp": held_row["mean"],
                "heldout_user_mean_pp": held_user["mean"],
            })
    cell_frame = pd.DataFrame(cells)
    cell_frame.to_csv(SUMMARY / "four_cell.csv", index=False)

    secondary = {}
    for column, label in (("test_user_pp", "user"), ("heldout_sample_pp", "heldout_sample"), ("heldout_user_pp", "heldout_user")):
        seed_rows = []
        for seed in sorted(set(done["full_seed"])):
            block = {}
            for server in ("L", "C", "H", "R"):
                for agg in ("umean", "cwmed"):
                    part = done[(done["server"] == server) & (done["agg"] == agg) & (done["full_seed"] == seed)]
                    block[(server, agg)] = None if part.empty else float(part[column].iloc[0])
            def d(server):
                if block[(server, "cwmed")] is None or block[(server, "umean")] is None:
                    return None
                return block[(server, "cwmed")] - block[(server, "umean")]
            if None in (d("C"), d("L"), d("H"), d("R")):
                continue
            seed_rows.append({"T1": d("C") - d("L"), "T2": d("H") - d("L"), "T3": d("C") - d("R")})
        frame = pd.DataFrame(seed_rows)
        secondary[label] = {name: paired(frame[name]) for name in FAMILIES} if not frame.empty else {}

    zero_rows = []
    for job in jobs:
        path = Path(job["dest"]) / "zero_diag.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            item = json.loads(line)
            if int(item["round"]) != 500:
                continue
            zero_rows.append({
                "server": job["server"], "agg": job["agg"], "group": item["group"], "block": item["block"],
                "g_zero_frac": item["g_zero_frac"], "eff_zero_frac": item["eff_zero_frac"],
                "disp_zero_frac": item["disp_zero_frac"],
                "g_zero_but_client_nonzero_frac": item["g_zero_but_client_nonzero_frac"],
            })
    zero = pd.DataFrame(zero_rows)
    if not zero.empty:
        zero.groupby(["server", "agg", "group", "block"], as_index=False).mean(numeric_only=True).to_csv(
            SUMMARY / "zero_round500.csv", index=False
        )

    payload = {
        "endpoint": "same-user test sample accuracy, mean of rounds 410,420,...,500",
        "unit": "percentage points",
        "family": ["T1=D(C)-D(L)", "T2=D(H)-D(L)", "T3=D(C)-D(R)"],
        "holm_m": 3,
        "tests": tests,
        "gaps_pp": gaps,
        "descriptive_pp": descriptive,
        "secondary": secondary,
        "cells": cells,
        "completion": {
            "planned": 64,
            "done": int((table["status"] == "DONE").sum()),
            "stop": int((table["status"] == "STOP").sum()),
            "failed": int((table["status"] == "FAILED").sum()),
        },
    }
    (SUMMARY / "stats.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    servers = ["L", "C", "H", "R"]
    width = 0.36
    xs = np.arange(len(servers))
    for offset, agg, color in ((-width / 2, "umean", "#4C78A8"), (width / 2, "cwmed", "#F58518")):
        part = cell_frame[cell_frame["agg"] == agg].set_index("server").loc[servers]
        y = part["test_sample_mean_pp"].to_numpy()
        low = y - part["test_sample_ci_low"].to_numpy()
        high = part["test_sample_ci_high"].to_numpy() - y
        ax.bar(xs + offset, y, width=width, color=color, label=agg)
        ax.errorbar(xs + offset, y, yerr=np.vstack([low, high]), fmt="none", ecolor="black", capsize=3)
    ax.set_xticks(xs)
    ax.set_xticklabels(servers)
    ax.set_ylabel("同用户测试样本平均精度（百分点）")
    ax.set_xlabel("服务器方法")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SUMMARY / "four_cell.png", dpi=140)
    plt.close(fig)
    print(json.dumps(payload["completion"], ensure_ascii=False), flush=True)
    for name in FAMILIES:
        item = tests[name]
        print(name, "mean", item["mean"], "ci", item["ci_low"], item["ci_high"], "p", item["p"], "holm", item["p_holm"], "n", item["n"], flush=True)
    print("STATS_OK", flush=True)

if __name__ == "__main__":
    main()
