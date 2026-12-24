from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "out" / "closeout"
PRIMARY = list(range(410, 501, 10))

def mean_test(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        frame = pd.DataFrame(rows)
    else:
        frame = pd.read_parquet(path)
    frame["round"] = frame["round"].astype(int)
    sub = frame[frame["round"].isin(PRIMARY)].sort_values("round")
    if sub["round"].tolist() != PRIMARY:
        raise RuntimeError(f"window mismatch {path}")
    return float(sub["test_acc"].astype(float).mean() * 100.0)

def paired(values):
    arr = np.asarray(values, dtype=float)
    tstat, p = stats.ttest_1samp(arr, 0.0)
    return float(arr.mean()), float(p)

def main():
    t_vals = []
    for seed in range(10701, 10709):
        def small(run_id):
            return mean_test(PROJECT / "out" / "m7_overnight" / "confirm" / run_id / "metrics.jsonl")

        def new(run_id):
            return mean_test(OUT / "confirm" / run_id / "metrics.jsonl")

        j_low = (new(f"s2_Lt_cwmed_e0.00125_s{seed}") - small(f"b_L1_cwmed_e0.00125_s{seed}")) - (
            small(f"a1_Lt_umean_e0.00125_s{seed}") - small(f"a1_L1_umean_e0.00125_s{seed}")
        )
        j_high = (small(f"a1_Lt_cwmed_e0.0025_s{seed}") - small(f"a1_L1_cwmed_e0.0025_s{seed}")) - (
            new(f"s1_Lt_umean_e0.0025_s{seed}") - small(f"b_L1_umean_e0.0025_s{seed}")
        )
        t_vals.append(j_high - j_low)

    g_vals = []
    k_vals = []
    for seed in range(7401, 7411):
        l_m = mean_test(PROJECT / "out" / "B" / "confirm" / f"L_cwmed_0.005_s{seed}" / "metrics.parquet")
        l_u = mean_test(PROJECT / "out" / "B" / "confirm" / f"L_umean_0.005_s{seed}" / "metrics.parquet")
        h_m = mean_test(PROJECT / "out" / "head_next" / "main" / f"H_head_rn_cwmed_0.005_s{seed}" / "metrics.parquet")
        h_u = mean_test(PROJECT / "out" / "head_next" / "main" / f"H_head_rn_umean_0.005_s{seed}" / "metrics.parquet")
        lt_m = mean_test(OUT / "confirm" / f"r1_Lt_cwmed_e0.005_s{seed}" / "metrics.jsonl")
        lt_u = mean_test(OUT / "confirm" / f"r1_Lt_umean_e0.005_s{seed}" / "metrics.jsonl")
        ht_m = mean_test(OUT / "confirm" / f"r2_Ht_cwmed_e0.005_s{seed}" / "metrics.jsonl")
        ht_u = mean_test(OUT / "confirm" / f"r2_Ht_umean_e0.005_s{seed}" / "metrics.jsonl")
        g_vals.append(lt_m - l_m)
        e1 = (h_m - h_u) - (l_m - l_u)
        et = (ht_m - ht_u) - (lt_m - lt_u)
        k_from_e = e1 - et
        j_l = (lt_m - l_m) - (lt_u - l_u)
        j_h = (ht_m - h_m) - (ht_u - h_u)
        if abs(k_from_e - (j_l - j_h)) > 1e-9:
            raise RuntimeError(f"K identity {seed}")
        k_vals.append(k_from_e)

    primary = json.loads((OUT / "summary" / "analysis.json").read_text(encoding="utf-8"))
    checks = []
    for name, vals, key in (
        ("P1", t_vals, "p1"),
        ("P2", g_vals, "p2"),
        ("P3", k_vals, "p3"),
    ):
        mean, p = paired(vals)
        ref = primary[key]
        ok = abs(mean - ref["mean"]) < 1e-9 and abs(p - ref["p"]) < 1e-12 and len(vals) == ref["n"]
        if [round(v, 10) for v in vals] != [round(v, 10) for v in ref["values"]]:
            ok = False
        checks.append({"effect": name, "ok": ok, "mean": mean, "p": p, "n": len(vals), "values": vals})
    result = {"ok": all(item["ok"] for item in checks), "checks": checks}
    (OUT / "summary" / "independent_recompute.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"ok": result["ok"], "checks": [{k: c[k] for k in ("effect", "ok", "mean", "p", "n")} for c in checks]}, indent=2))
    if not result["ok"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
