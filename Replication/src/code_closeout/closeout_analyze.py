from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "out" / "closeout"
SUMMARY = OUT / "summary"
PRIMARY = tuple(range(410, 501, 10))
W310 = tuple(range(310, 501, 10))
W460 = tuple(range(460, 501, 10))
S_SEEDS = tuple(range(10701, 10709))
R_SEEDS = tuple(range(7401, 7411))
N_SEEDS = tuple(range(7501, 7509))

def pct(value):
    return float(value) * 100.0

def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def load_curve(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = read_jsonl(path)
        frame = pd.DataFrame(rows)
    else:
        frame = pd.read_parquet(path)
    frame["round"] = frame["round"].astype(int)
    return frame

def window_mean(frame, rounds, column):
    sub = frame[frame["round"].isin(rounds)]
    if sorted(sub["round"].tolist()) != list(rounds):
        raise RuntimeError(f"missing {column} rounds {rounds} in curve")
    values = sub.sort_values("round")[column].astype(float).to_numpy()
    if np.isnan(values).any():
        raise RuntimeError(f"null {column} in window")
    return pct(values.mean()), values

def paired_summary(values):
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else float("nan")
    if n > 1 and sd > 0:
        tcrit = float(stats.t.ppf(0.975, n - 1))
        half = tcrit * sd / math.sqrt(n)
        tstat, p = stats.ttest_1samp(arr, 0.0)
        tstat = float(tstat)
        p = float(p)
    elif n > 1 and sd == 0:
        half = 0.0
        tstat = float("inf") if mean != 0 else 0.0
        p = 0.0 if mean != 0 else 1.0
    else:
        half = float("nan")
        tstat = float("nan")
        p = float("nan")
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "t": tstat,
        "p": p,
        "n_pos": int(np.sum(arr > 0)),
        "n_zero": int(np.sum(arr == 0)),
        "n_neg": int(np.sum(arr < 0)),
        "values": [float(x) for x in arr],
    }

def holm(pvals):
    items = sorted(enumerate(pvals), key=lambda item: item[1])
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, (idx, p) in enumerate(items, start=1):
        value = min(1.0, (m - rank + 1) * p)
        running = max(running, value)
        adj[idx] = running
    return adj

def stability_stats(values):
    arr = np.asarray(values, dtype=float)
    order = np.sort(arr)
    x = np.arange(arr.size, dtype=float)
    slope, intercept = np.polyfit(x, arr, 1)
    resid = arr - (slope * x + intercept)
    return {
        "sd": float(arr.std(ddof=1)),
        "low2": float(order[:2].mean()),
        "high2": float(order[-2:].mean()),
        "median": float(np.median(arr)),
        "resid_sd": float(resid.std(ddof=1)),
    }

def add_run(runs, curves, meta, frame):
    primary, primary_raw = window_mean(frame, PRIMARY, "test_acc")
    val, _ = window_mean(frame, PRIMARY, "val_acc")
    w310, _ = window_mean(frame, W310, "test_acc")
    w460, _ = window_mean(frame, W460, "test_acc")
    final = pct(float(frame.loc[frame["round"] == 500, "test_acc"].iloc[0]))
    stab = stability_stats(primary_raw * 100.0)
    row = dict(meta)
    row.update(
        {
            "primary_test": primary,
            "primary_val": val,
            "w310_test": w310,
            "w460_test": w460,
            "final_test": final,
            "unit": "percent",
            **{f"stab_{k}": v for k, v in stab.items()},
        }
    )
    runs.append(row)
    for item in frame.itertuples(index=False):
        if int(item.round) % 10 != 0:
            continue
        curves.append(
            {
                "source": meta["source"],
                "run_id": meta["run_id"],
                "seed": meta["seed"],
                "model": meta["model"],
                "method": meta["method"],
                "agg": meta["agg"],
                "eta": meta["eta"],
                "gamma": meta["gamma"],
                "round": int(item.round),
                "val_acc": None if pd.isna(item.val_acc) else pct(item.val_acc),
                "test_acc": None if pd.isna(item.test_acc) else pct(item.test_acc),
                "unit": "percent",
            }
        )
    return row

def index_runs(runs):
    table = {}
    for row in runs:
        key = (row["model"], row["method"], row["agg"], row["eta"], int(row["seed"]), row["panel"])
        if key in table:
            raise RuntimeError(f"duplicate cell {key}")
        table[key] = row
    return table

def cell(table, model, method, agg, eta, seed, panel):
    return table[(model, method, agg, eta, int(seed), panel)]

def effect_block(name, values, seeds):
    summary = paired_summary(values)
    summary["effect"] = name
    summary["seeds"] = list(seeds)
    return summary

def main():
    SUMMARY.mkdir(parents=True, exist_ok=True)
    runs = []
    curves = []

    for dest in sorted((OUT / "confirm").iterdir()):
        if not dest.is_dir():
            continue
        if not (dest / "DONE").exists():
            raise RuntimeError(f"incomplete {dest.name}")
        spec = json.loads((dest / "spec.json").read_text(encoding="utf-8"))
        method = "Lt" if spec["method_key"] == "Lt" else "Ht" if spec["method_key"] == "Ht" else spec["method_key"]
        add_run(
            runs,
            curves,
            {
                "source": "closeout",
                "run_id": spec["run_id"],
                "seed": int(spec["full_seed"]),
                "model": spec["model"],
                "method": method,
                "agg": spec["agg"],
                "eta": spec["eta"],
                "gamma": spec["gamma"],
                "panel": "closeout",
                "group": spec["group"],
            },
            load_curve(dest / "metrics.jsonl"),
        )

    hist_small = []
    for seed in S_SEEDS:
        hist_small.extend(
            [
                ("L1", "umean", "0.00125", "1.00", "a1", f"a1_L1_umean_e0.00125_s{seed}"),
                ("L1", "cwmed", "0.00125", "1.00", "b", f"b_L1_cwmed_e0.00125_s{seed}"),
                ("Lt", "umean", "0.00125", "0.015625", "a1", f"a1_Lt_umean_e0.00125_s{seed}"),
                ("L1", "umean", "0.0025", "1.00", "b", f"b_L1_umean_e0.0025_s{seed}"),
                ("L1", "cwmed", "0.0025", "1.00", "a1", f"a1_L1_cwmed_e0.0025_s{seed}"),
                ("Lt", "cwmed", "0.0025", "0.015625", "a1", f"a1_Lt_cwmed_e0.0025_s{seed}"),
                ("H1", "umean", "0.00125", "1.00", "a2", f"a2_H1_umean_e0.00125_s{seed}"),
                ("H1", "cwmed", "0.0025", "1.00", "a2", f"a2_H1_cwmed_e0.0025_s{seed}"),
                ("Ht", "umean", "0.00125", "0.015625", "a2", f"a2_Ht_umean_e0.00125_s{seed}"),
                ("Ht", "cwmed", "0.0025", "0.015625", "a2", f"a2_Ht_cwmed_e0.0025_s{seed}"),
                ("SF", "umean", "0.00125", "0", "a1", f"a1_SF_umean_e0.00125_s{seed}"),
                ("SF", "cwmed", "0.0025", "0", "a1", f"a1_SF_cwmed_e0.0025_s{seed}"),
                ("FF", "umean", "0.00125", "0", "a1", f"a1_FF_umean_e0.00125_s{seed}"),
                ("FF", "cwmed", "0.0025", "0", "a1", f"a1_FF_cwmed_e0.0025_s{seed}"),
                ("SF", "umean", "0.0025", "0", "b", f"b_SF_umean_e0.0025_s{seed}"),
                ("SF", "cwmed", "0.00125", "0", "b", f"b_SF_cwmed_e0.00125_s{seed}"),
            ]
        )
    for method, agg, eta, gamma, panel, run_id in hist_small:
        path = PROJECT / "out" / "m7_overnight" / "confirm" / run_id / "metrics.jsonl"
        add_run(
            runs,
            curves,
            {
                "source": "m7_overnight",
                "run_id": run_id,
                "seed": int(run_id.rsplit("_s", 1)[1]),
                "model": "smallcnn",
                "method": method,
                "agg": agg,
                "eta": eta,
                "gamma": gamma,
                "panel": panel,
                "group": panel.upper(),
            },
            load_curve(path),
        )

    for seed in R_SEEDS:
        for agg in ("umean", "cwmed"):
            add_run(
                runs,
                curves,
                {
                    "source": "B",
                    "run_id": f"L_{agg}_0.005_s{seed}",
                    "seed": seed,
                    "model": "rn8gn",
                    "method": "L1",
                    "agg": agg,
                    "eta": "0.005",
                    "gamma": "1.00",
                    "panel": "B",
                    "group": "B",
                },
                load_curve(PROJECT / "out" / "B" / "confirm" / f"L_{agg}_0.005_s{seed}" / "metrics.parquet"),
            )
            add_run(
                runs,
                curves,
                {
                    "source": "head_next",
                    "run_id": f"H_head_rn_{agg}_0.005_s{seed}",
                    "seed": seed,
                    "model": "rn8gn",
                    "method": "H1",
                    "agg": agg,
                    "eta": "0.005",
                    "gamma": "1.00",
                    "panel": "head_next",
                    "group": "head_next",
                },
                load_curve(PROJECT / "out" / "head_next" / "main" / f"H_head_rn_{agg}_0.005_s{seed}" / "metrics.parquet"),
            )
    for seed in S_SEEDS:
        group = "e1" if seed <= 10704 else "e2"
        for method, gamma in (("L1", "1.00"), ("SF", "0"), ("FF", "0")):
            for agg in ("umean", "cwmed"):
                run_id = f"{group}_{method}_{agg}_e0.005_s{seed}"
                add_run(
                    runs,
                    curves,
                    {
                        "source": "m7_overnight",
                        "run_id": run_id,
                        "seed": seed,
                        "model": "rn8gn",
                        "method": method,
                        "agg": agg,
                        "eta": "0.005",
                        "gamma": gamma,
                        "panel": group,
                        "group": group.upper(),
                    },
                    load_curve(PROJECT / "out" / "m7_overnight" / "confirm" / run_id / "metrics.jsonl"),
                )

    for seed in N_SEEDS:
        for method, agg, eta, folder, source in (
            ("L1", "umean", "0.00125", PROJECT / "out" / "cls" / "confirm" / f"L_umean_0.00125_s{seed}", "cls"),
            ("L1", "cwmed", "0.0025", PROJECT / "out" / "cls" / "confirm" / f"L_cwmed_0.0025_s{seed}", "cls"),
            ("H1", "umean", "0.00125", PROJECT / "out" / "cls" / "confirm" / f"H_fc2_umean_0.00125_s{seed}", "cls"),
            ("H1", "cwmed", "0.0025", PROJECT / "out" / "cls" / "confirm" / f"H_fc2_cwmed_0.0025_s{seed}", "cls"),
            ("N", "umean", "0.00125", PROJECT / "out" / "head_next" / "main" / f"N_head_tensornorm_umean_0.00125_s{seed}", "head_next"),
            ("N", "cwmed", "0.0025", PROJECT / "out" / "head_next" / "main" / f"N_head_tensornorm_cwmed_0.0025_s{seed}", "head_next"),
        ):
            add_run(
                runs,
                curves,
                {
                    "source": source,
                    "run_id": folder.name,
                    "seed": seed,
                    "model": "smallcnn",
                    "method": method,
                    "agg": agg,
                    "eta": eta,
                    "gamma": "1.00",
                    "panel": "n_control",
                    "group": "N",
                },
                load_curve(folder / "metrics.parquet"),
            )

    table = index_runs(runs)

    def A(model, method, agg, eta, seed, panel):
        return cell(table, model, method, agg, eta, seed, panel)["primary_test"]

    small_seed_rows = []
    for eta, lt_u_panel, lt_m_panel, l_u_panel, l_m_panel in (
        ("0.00125", "a1", "closeout", "a1", "b"),
        ("0.0025", "closeout", "a1", "b", "a1"),
    ):
        for seed in S_SEEDS:
            l_u = A("smallcnn", "L1", "umean", eta, seed, l_u_panel)
            l_m = A("smallcnn", "L1", "cwmed", eta, seed, l_m_panel)
            t_u = A("smallcnn", "Lt", "umean", eta, seed, lt_u_panel)
            t_m = A("smallcnn", "Lt", "cwmed", eta, seed, lt_m_panel)
            small_seed_rows.append(
                {
                    "model": "smallcnn",
                    "eta": eta,
                    "seed": seed,
                    "L1_umean": l_u,
                    "L1_cwmed": l_m,
                    "Lt_umean": t_u,
                    "Lt_cwmed": t_m,
                    "D_L1": l_m - l_u,
                    "D_Lt": t_m - t_u,
                    "G_L_umean": t_u - l_u,
                    "G_L_cwmed": t_m - l_m,
                    "J_L": (t_m - l_m) - (t_u - l_u),
                }
            )
    j_low = [row["J_L"] for row in small_seed_rows if row["eta"] == "0.00125"]
    j_high = [row["J_L"] for row in small_seed_rows if row["eta"] == "0.0025"]
    t_vals = [hi - lo for hi, lo in zip(j_high, j_low)]

    split_rows = []
    for seed in S_SEEDS:
        l_u = A("smallcnn", "L1", "umean", "0.00125", seed, "a1")
        l_m = A("smallcnn", "L1", "cwmed", "0.0025", seed, "a1")
        t_u = A("smallcnn", "Lt", "umean", "0.00125", seed, "a1")
        t_m = A("smallcnn", "Lt", "cwmed", "0.0025", seed, "a1")
        h_u = A("smallcnn", "H1", "umean", "0.00125", seed, "a2")
        h_m = A("smallcnn", "H1", "cwmed", "0.0025", seed, "a2")
        ht_u = A("smallcnn", "Ht", "umean", "0.00125", seed, "a2")
        ht_m = A("smallcnn", "Ht", "cwmed", "0.0025", seed, "a2")
        j_l = (t_m - l_m) - (t_u - l_u)
        j_h = (ht_m - h_m) - (ht_u - h_u)
        split_rows.append(
            {
                "seed": seed,
                "L1_umean": l_u,
                "L1_cwmed": l_m,
                "Lt_umean": t_u,
                "Lt_cwmed": t_m,
                "H1_umean": h_u,
                "H1_cwmed": h_m,
                "Ht_umean": ht_u,
                "Ht_cwmed": ht_m,
                "D_L1": l_m - l_u,
                "D_Lt": t_m - t_u,
                "J_L": j_l,
                "J_H": j_h,
                "K": j_l - j_h,
            }
        )

    rn_rows = []
    for seed in R_SEEDS:
        vals = {}
        for method, panel in (("L1", "B"), ("H1", "head_next"), ("Lt", "closeout"), ("Ht", "closeout")):
            for agg in ("umean", "cwmed"):
                vals[(method, agg)] = A("rn8gn", method, agg, "0.005", seed, panel)
        d_l1 = vals[("L1", "cwmed")] - vals[("L1", "umean")]
        d_h1 = vals[("H1", "cwmed")] - vals[("H1", "umean")]
        d_lt = vals[("Lt", "cwmed")] - vals[("Lt", "umean")]
        d_ht = vals[("Ht", "cwmed")] - vals[("Ht", "umean")]
        g_l_u = vals[("Lt", "umean")] - vals[("L1", "umean")]
        g_l_m = vals[("Lt", "cwmed")] - vals[("L1", "cwmed")]
        g_h_u = vals[("Ht", "umean")] - vals[("H1", "umean")]
        g_h_m = vals[("Ht", "cwmed")] - vals[("H1", "cwmed")]
        j_l = g_l_m - g_l_u
        j_h = g_h_m - g_h_u
        e1 = d_h1 - d_l1
        et = d_ht - d_lt
        rn_rows.append(
            {
                "seed": seed,
                **{f"{m}_{a}": vals[(m, a)] for m in ("L1", "H1", "Lt", "Ht") for a in ("umean", "cwmed")},
                "D_L1": d_l1,
                "D_H1": d_h1,
                "D_Lt": d_lt,
                "D_Ht": d_ht,
                "G_L_umean": g_l_u,
                "G_L_cwmed": g_l_m,
                "G_H_umean": g_h_u,
                "G_H_cwmed": g_h_m,
                "J_L": j_l,
                "J_H": j_h,
                "E1": e1,
                "Et": et,
                "K": e1 - et,
                "K_from_J": j_l - j_h,
                "abs_E1": abs(d_h1) - abs(d_l1),
            }
        )

    p1 = effect_block("P1_T", t_vals, S_SEEDS)
    p2 = effect_block("P2_G_L_cwmed", [row["G_L_cwmed"] for row in rn_rows], R_SEEDS)
    p3 = effect_block("P3_K", [row["K"] for row in rn_rows], R_SEEDS)
    for row in rn_rows:
        if abs(row["K"] - row["K_from_J"]) > 1e-9:
            raise RuntimeError(f"K identity failed seed {row['seed']}")
    holm_p = holm([p1["p"], p2["p"], p3["p"]])
    tests = []
    for item, adj in zip((p1, p2, p3), holm_p):
        tests.append(
            {
                "effect": item["effect"],
                "n": item["n"],
                "mean": item["mean"],
                "sd": item["sd"],
                "ci_low": item["ci_low"],
                "ci_high": item["ci_high"],
                "t": item["t"],
                "p": item["p"],
                "holm_p": adj,
                "n_pos": item["n_pos"],
                "n_zero": item["n_zero"],
                "n_neg": item["n_neg"],
                "family": "Holm-3",
                "alpha": 0.05,
            }
        )

    def window_acc(model, method, agg, eta, seed, panel, rounds, column):
        row = cell(table, model, method, agg, eta, seed, panel)
        frame_source = row
        pts = [
            c[column]
            for c in curves
            if c["run_id"] == row["run_id"] and c["source"] == row["source"] and c["round"] in rounds and c[column] is not None
        ]
        if len(pts) != len(rounds):
            raise RuntimeError(f"sensitivity points {row['run_id']} {column} {len(pts)}")
        return float(np.mean(pts))

    sensitivity = []
    windows = {
        "primary_test": (PRIMARY, "test_acc"),
        "w310_test": (W310, "test_acc"),
        "w460_test": (W460, "test_acc"),
        "final_test": ((500,), "test_acc"),
        "primary_val": (PRIMARY, "val_acc"),
    }
    for wname, (rounds, column) in windows.items():
        t_s = []
        g_s = []
        k_s = []
        for seed in S_SEEDS:
            def acc_s(method, agg, eta, panel):
                return window_acc("smallcnn", method, agg, eta, seed, panel, rounds, column)

            j_low_s = (acc_s("Lt", "cwmed", "0.00125", "closeout") - acc_s("L1", "cwmed", "0.00125", "b")) - (
                acc_s("Lt", "umean", "0.00125", "a1") - acc_s("L1", "umean", "0.00125", "a1")
            )
            j_high_s = (acc_s("Lt", "cwmed", "0.0025", "a1") - acc_s("L1", "cwmed", "0.0025", "a1")) - (
                acc_s("Lt", "umean", "0.0025", "closeout") - acc_s("L1", "umean", "0.0025", "b")
            )
            t_s.append(j_high_s - j_low_s)
        for seed in R_SEEDS:
            def acc_r(method, agg, panel):
                return window_acc("rn8gn", method, agg, "0.005", seed, panel, rounds, column)

            g_s.append(acc_r("Lt", "cwmed", "closeout") - acc_r("L1", "cwmed", "B"))
            e1 = (acc_r("H1", "cwmed", "head_next") - acc_r("H1", "umean", "head_next")) - (
                acc_r("L1", "cwmed", "B") - acc_r("L1", "umean", "B")
            )
            et = (acc_r("Ht", "cwmed", "closeout") - acc_r("Ht", "umean", "closeout")) - (
                acc_r("Lt", "cwmed", "closeout") - acc_r("Lt", "umean", "closeout")
            )
            k_s.append(e1 - et)
        for effect, vals, seeds in (("P1_T", t_s, S_SEEDS), ("P2_G_L_cwmed", g_s, R_SEEDS), ("P3_K", k_s, R_SEEDS)):
            summary = paired_summary(vals)
            sensitivity.append({"window": wname, "effect": effect, **{k: summary[k] for k in summary if k != "values"}})

    freeze_rows = []
    sf_l1 = []
    sf_ff = []
    for seed in S_SEEDS:
        sf_u = A("smallcnn", "SF", "umean", "0.00125", seed, "a1")
        sf_m = A("smallcnn", "SF", "cwmed", "0.0025", seed, "a1")
        ff_u = A("smallcnn", "FF", "umean", "0.00125", seed, "a1")
        ff_m = A("smallcnn", "FF", "cwmed", "0.0025", seed, "a1")
        l_u = A("smallcnn", "L1", "umean", "0.00125", seed, "a1")
        l_m = A("smallcnn", "L1", "cwmed", "0.0025", seed, "a1")
        lt_u = A("smallcnn", "Lt", "umean", "0.00125", seed, "a1")
        lt_m = A("smallcnn", "Lt", "cwmed", "0.0025", seed, "a1")
        i_sf_l1 = (sf_m - sf_u) - (l_m - l_u)
        sf_l1.append(sf_m - l_m)
        sf_ff.append(sf_m - ff_m)
        freeze_rows.append(
            {
                "seed": seed,
                "panel": "historical_split",
                "SF_umean": sf_u,
                "SF_cwmed": sf_m,
                "FF_umean": ff_u,
                "FF_cwmed": ff_m,
                "L1_umean": l_u,
                "L1_cwmed": l_m,
                "Lt_umean": lt_u,
                "Lt_cwmed": lt_m,
                "SF_minus_L1_cwmed": sf_m - l_m,
                "SF_minus_FF_cwmed": sf_m - ff_m,
                "SF_minus_Lt_umean": sf_u - lt_u,
                "SF_minus_Lt_cwmed": sf_m - lt_m,
                "D_SF": sf_m - sf_u,
                "D_Lt": lt_m - lt_u,
                "D_SF_minus_D_Lt": (sf_m - sf_u) - (lt_m - lt_u),
            }
        )
    common_freeze = []
    for eta, sf_u_panel, sf_m_panel, l_u_panel, l_m_panel in (
        ("0.00125", "a1", "b", "a1", "b"),
        ("0.0025", "b", "a1", "b", "a1"),
    ):
        diffs = []
        for seed in S_SEEDS:
            sf_u = A("smallcnn", "SF", "umean", eta, seed, sf_u_panel)
            sf_m = A("smallcnn", "SF", "cwmed", eta, seed, sf_m_panel)
            l_u = A("smallcnn", "L1", "umean", eta, seed, l_u_panel)
            l_m = A("smallcnn", "L1", "cwmed", eta, seed, l_m_panel)
            diffs.append((sf_m - sf_u) - (l_m - l_u))
            common_freeze.append(
                {
                    "seed": seed,
                    "eta": eta,
                    "SF_umean": sf_u,
                    "SF_cwmed": sf_m,
                    "L1_umean": l_u,
                    "L1_cwmed": l_m,
                    "I_SF_L1": (sf_m - sf_u) - (l_m - l_u),
                    "SF_minus_L1_cwmed": sf_m - l_m,
                }
            )
        freeze_rows.append({"seed": "summary", "panel": f"common_{eta}", "I_SF_L1_mean": float(np.mean(diffs))})

    holm_freeze = holm([paired_summary(sf_l1)["p"], paired_summary(sf_ff)["p"]])

    n_rows = []
    i_nl = []
    i_hn = []
    for seed in N_SEEDS:
        lu = A("smallcnn", "L1", "umean", "0.00125", seed, "n_control")
        lm = A("smallcnn", "L1", "cwmed", "0.0025", seed, "n_control")
        nu = A("smallcnn", "N", "umean", "0.00125", seed, "n_control")
        nm = A("smallcnn", "N", "cwmed", "0.0025", seed, "n_control")
        hu = A("smallcnn", "H1", "umean", "0.00125", seed, "n_control")
        hm = A("smallcnn", "H1", "cwmed", "0.0025", seed, "n_control")
        d_l = lm - lu
        d_n = nm - nu
        d_h = hm - hu
        i_nl.append(d_n - d_l)
        i_hn.append(d_h - d_n)
        n_rows.append(
            {
                "seed": seed,
                "L_umean": lu,
                "L_cwmed": lm,
                "N_umean": nu,
                "N_cwmed": nm,
                "H_umean": hu,
                "H_cwmed": hm,
                "D_L": d_l,
                "D_N": d_n,
                "D_H": d_h,
                "I_N_L": d_n - d_l,
                "I_H_N": d_h - d_n,
                "I_H_L": d_h - d_l,
            }
        )

    diag_rows = []
    for seed in N_SEEDS:
        for agg, eta in (("umean", "0.00125"), ("cwmed", "0.0025")):
            path = PROJECT / "out" / "head_next" / "main" / f"N_head_tensornorm_{agg}_{eta}_s{seed}" / "diag_head.csv"
            frame = pd.read_csv(path)
            for layer, sub in frame.groupby("layer"):
                diag_rows.append(
                    {
                        "seed": seed,
                        "agg": agg,
                        "eta": eta,
                        "layer": layer,
                        "cos_uC_uL": float(sub["cos_uC_uL"].mean()),
                        "norm_uC": float(sub["norm_uC"].mean()),
                        "norm_uL": float(sub["norm_uL"].mean()),
                        "norm_u_actual": float(sub["norm_u_actual"].mean()),
                        "norm_match_error": float(sub["norm_match_error"].mean()),
                        "n_rounds": int(len(sub)),
                    }
                )

    rn_ihl = [row["E1"] for row in rn_rows]

    stab_rows = []
    for row in runs:
        if row["panel"] in {"closeout", "a1", "a2", "b", "B", "head_next"} and row["model"] in {"smallcnn", "rn8gn"}:
            if row["method"] in {"L1", "Lt", "H1", "Ht", "SF", "FF"}:
                stab_rows.append(
                    {
                        "source": row["source"],
                        "run_id": row["run_id"],
                        "seed": row["seed"],
                        "model": row["model"],
                        "method": row["method"],
                        "agg": row["agg"],
                        "eta": row["eta"],
                        "gamma": row["gamma"],
                        "panel": row["panel"],
                        "sd": row["stab_sd"],
                        "low2": row["stab_low2"],
                        "high2": row["stab_high2"],
                        "median": row["stab_median"],
                        "resid_sd": row["stab_resid_sd"],
                    }
                )

    anchors = {
        "smallcnn_L1_cwmed_split_mean": float(np.mean([row["L1_cwmed"] for row in split_rows])),
        "smallcnn_Lt_cwmed_split_mean": float(np.mean([row["Lt_cwmed"] for row in split_rows])),
        "smallcnn_K_split_mean": float(np.mean([row["K"] for row in split_rows])),
        "rn_I_H_L_mean": float(np.mean(rn_ihl)),
        "n_I_H_N_mean": float(np.mean(i_hn)),
        "expected": {
            "smallcnn_L1_cwmed": 56.097,
            "smallcnn_Lt_cwmed": 59.548,
            "smallcnn_K": 1.790,
            "rn_I_H_L": 0.680,
            "n_I_H_N": 1.452,
        },
    }

    pd.DataFrame(runs).to_csv(SUMMARY / "runs.csv", index=False)
    pd.DataFrame(curves).to_csv(SUMMARY / "curves.csv", index=False)
    per_seed = []
    for row in small_seed_rows:
        per_seed.append({"family": "smallcnn_common", **row})
    for row in split_rows:
        per_seed.append({"family": "smallcnn_split", "model": "smallcnn", **row})
    for row in rn_rows:
        per_seed.append({"family": "rn", "model": "rn8gn", "eta": "0.005", **row})
    for seed, value in zip(S_SEEDS, t_vals):
        per_seed.append({"family": "P1", "seed": seed, "T": value})
    pd.DataFrame(per_seed).to_csv(SUMMARY / "per_seed_effects.csv", index=False)
    pd.DataFrame(tests).to_csv(SUMMARY / "tests.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(SUMMARY / "stability.csv", index=False)
    pd.DataFrame([row for row in freeze_rows if row.get("seed") != "summary"]).to_csv(SUMMARY / "freeze_controls.csv", index=False)
    pd.DataFrame(n_rows).to_csv(SUMMARY / "norm_control.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(SUMMARY / "window_sensitivity.csv", index=False)

    figure = []
    for row in small_seed_rows:
        for method, agg, key in (
            ("L1", "umean", "L1_umean"),
            ("L1", "cwmed", "L1_cwmed"),
            ("Lt", "umean", "Lt_umean"),
            ("Lt", "cwmed", "Lt_cwmed"),
        ):
            figure.append({"panel": "smallcnn_common", "eta": row["eta"], "seed": row["seed"], "method": method, "agg": agg, "primary_test": row[key], "unit": "percent"})
    for row in rn_rows:
        for method in ("L1", "H1", "Lt", "Ht"):
            for agg in ("umean", "cwmed"):
                figure.append({"panel": "rn", "eta": "0.005", "seed": row["seed"], "method": method, "agg": agg, "primary_test": row[f"{method}_{agg}"], "unit": "percent"})
    pd.DataFrame(figure).to_csv(SUMMARY / "figure_data.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(SUMMARY / "n_diag_head.csv", index=False)
    pd.DataFrame(common_freeze).to_csv(SUMMARY / "freeze_common_eta.csv", index=False)

    payload = {
        "n_new_done": 56,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "holm_p": holm_p,
        "tests": tests,
        "small_seed_rows": small_seed_rows,
        "split_rows": split_rows,
        "rn_rows": rn_rows,
        "sensitivity": sensitivity,
        "freeze_holm_p": holm_freeze,
        "freeze_sf_l1": paired_summary(sf_l1),
        "freeze_sf_ff": paired_summary(sf_ff),
        "n_rows": n_rows,
        "n_I_N_L": paired_summary(i_nl),
        "n_I_H_N": paired_summary(i_hn),
        "rn_I_H_L": paired_summary(rn_ihl),
        "anchors": anchors,
        "diag_rows": diag_rows,
        "common_freeze": common_freeze,
    }
    (SUMMARY / "analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"tests": tests, "anchors": anchors}, indent=2))

if __name__ == "__main__":
    main()
