from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "analysis" / "output"


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def mean_ci(values):
    x = np.asarray(values, dtype=float)
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    tstat = mean / se if se else np.nan
    p = float(2 * stats.t.sf(abs(tstat), n - 1)) if se else np.nan
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci_low": mean - tcrit * se,
        "ci_high": mean + tcrit * se,
        "t": tstat,
        "p": p,
        "n_pos": int((x > 0).sum()),
        "n_neg": int((x < 0).sum()),
    }


def s1_lookup(df, **kwargs):
    m = df
    for key, value in kwargs.items():
        if key in {"server_lr", "head_multiplier"}:
            m = m[np.isclose(m[key].astype(float), float(value))]
        else:
            m = m[m[key] == value]
    if len(m) != 1:
        raise ValueError(f"S1 lookup failed for {kwargs}: {len(m)} rows")
    return float(m.accuracy_pct_410_500.iloc[0])


def j_from_acc(lt_cwmed, l1_cwmed, lt_umean, l1_umean):
    return (lt_cwmed - l1_cwmed) - (lt_umean - l1_umean)


def recompute_q_from_s1(s1):
    alloc = s1[s1.cohort == "allocation"]
    rows = []
    for seed in sorted(alloc.seed.unique()):
        rec = {"seed": int(seed)}
        bvals = []
        for eta, tag in [(0.00125, "low"), (0.0025, "high")]:
            js = {}
            for part in ["skewed", "mixed"]:
                js[part] = j_from_acc(
                    s1_lookup(alloc, seed=seed, allocation=part, server_lr=eta, head_multiplier=0.015625, aggregator="cwmed"),
                    s1_lookup(alloc, seed=seed, allocation=part, server_lr=eta, head_multiplier=1.0, aggregator="cwmed"),
                    s1_lookup(alloc, seed=seed, allocation=part, server_lr=eta, head_multiplier=0.015625, aggregator="umean"),
                    s1_lookup(alloc, seed=seed, allocation=part, server_lr=eta, head_multiplier=1.0, aggregator="umean"),
                )
            rec[f"J_skewed_{tag}"] = js["skewed"]
            rec[f"J_mixed_{tag}"] = js["mixed"]
            rec[f"B_{tag}"] = js["skewed"] - js["mixed"]
            bvals.append(rec[f"B_{tag}"])
        rec["Q"] = 0.5 * (bvals[0] + bvals[1])
        rows.append(rec)
    return pd.DataFrame(rows)


def window_accuracy(eval_points, run_id, rounds):
    sub = eval_points[(eval_points.run_id == run_id) & (eval_points["round"].isin(rounds))]
    if len(sub) != len(rounds):
        raise ValueError(f"window length mismatch for {run_id}")
    return float(sub.test_acc.mean() * 100.0)


def recompute_q_from_eval(eval_points, run_index, rounds):
    rows = []
    for seed in sorted(run_index.full_seed.unique()):
        rec = {"seed": int(seed)}
        bvals = []
        for eta, tag in [(0.00125, "low"), (0.0025, "high")]:
            js = {}
            for part, part_name in [("S", "skewed"), ("M", "mixed")]:
                acc = {}
                for method, agg in [("L1", "cwmed"), ("Lt", "cwmed"), ("L1", "umean"), ("Lt", "umean")]:
                    hit = run_index[
                        (run_index.full_seed == seed)
                        & (run_index.partition == part)
                        & (np.isclose(run_index.eta.astype(float), eta))
                        & (run_index.method_key == method)
                        & (run_index["agg"] == agg)
                    ]
                    acc[(method, agg)] = window_accuracy(eval_points, hit.run_id.iloc[0], rounds)
                js[part_name] = j_from_acc(acc[("Lt", "cwmed")], acc[("L1", "cwmed")], acc[("Lt", "umean")], acc[("L1", "umean")])
            rec[f"B_{tag}"] = js["skewed"] - js["mixed"]
            bvals.append(rec[f"B_{tag}"])
        rec["Q"] = 0.5 * (bvals[0] + bvals[1])
        mixed_hi = {}
        for method, agg in [("L1", "cwmed"), ("Lt", "cwmed"), ("L1", "umean"), ("Lt", "umean")]:
            hit = run_index[
                (run_index.full_seed == seed)
                & (run_index.partition == "M")
                & (np.isclose(run_index.eta.astype(float), 0.0025))
                & (run_index.method_key == method)
                & (run_index["agg"] == agg)
            ]
            mixed_hi[(method, agg)] = window_accuracy(eval_points, hit.run_id.iloc[0], rounds)
        rec["mixed_high_D_default"] = mixed_hi[("L1", "cwmed")] - mixed_hi[("L1", "umean")]
        rec["mixed_high_D_reduced"] = mixed_hi[("Lt", "cwmed")] - mixed_hi[("Lt", "umean")]
        rec["mixed_high_delta_cwmed"] = mixed_hi[("Lt", "cwmed")] - mixed_hi[("L1", "cwmed")]
        rec["mixed_high_delta_umean"] = mixed_hi[("Lt", "umean")] - mixed_hi[("L1", "umean")]
        rec["window_reversal"] = int(rec["mixed_high_D_default"] > 0 and rec["mixed_high_D_reduced"] < 0)
        rows.append(rec)
    return pd.DataFrame(rows)


def add_coverage(rows, location, result, inputs, filt, script, expected, computed, note=""):
    diff = None
    try:
        diff = float(computed) - float(expected)
    except (TypeError, ValueError):
        diff = ""
    rows.append(
        {
            "paper_location": location,
            "result": result,
            "input_file": inputs,
            "filter": filt,
            "recompute_script": script,
            "expected_value": expected,
            "computed_value": computed,
            "difference": diff,
            "note": note,
        }
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s1 = pd.read_csv(DATA / "Data_Table_S1.csv")
    s2 = pd.read_csv(DATA / "Data_Table_S2.csv")
    coverage = []

    key_cols = [
        "cohort",
        "seed",
        "model",
        "evaluation",
        "allocation",
        "operator",
        "aggregator",
        "server_lr",
        "head_multiplier",
    ]
    s1_ok = (
        len(s1) == 456
        and list(s1.columns) == key_cols + ["accuracy_pct_410_500", "checkpoint_sd_pp_allocation_only"]
        and int(s1.duplicated(key_cols).sum()) == 0
    )
    s2_ok = len(s2) == 32 and int(s2.duplicated(["seed", "window"]).sum()) == 0
    add_coverage(coverage, "Data Table S1", "row_count", "data/Data_Table_S1.csv", "all", "analysis/recompute.py", 456, len(s1))
    add_coverage(coverage, "Data Table S2", "row_count", "data/Data_Table_S2.csv", "all", "analysis/recompute.py", 32, len(s2))

    q_s1 = recompute_q_from_s1(s1)
    q_s1.to_csv(OUT / "q_from_s1.csv", index=False)
    s2_primary = s2[s2.window == "test_410_500"][["seed", "Q_pp"]].merge(q_s1[["seed", "Q"]], on="seed")
    max_q_diff = float((s2_primary.Q_pp - s2_primary.Q).abs().max())
    add_coverage(
        coverage,
        "Data Table S2",
        "Q_match_S1",
        "data/Data_Table_S1.csv; data/Data_Table_S2.csv",
        "allocation, test_410_500",
        "analysis/recompute.py",
        0.0,
        max_q_diff,
        "maximum absolute per-seed difference",
    )

    eval_points = pd.read_csv(DATA / "skew128" / "eval_points.csv")
    run_index = pd.read_csv(DATA / "skew128" / "run_index.csv")
    windows = {
        "test_410_500": list(range(410, 501, 10)),
        "test_310_500": list(range(310, 501, 10)),
        "test_460_500": list(range(460, 501, 10)),
        "test_500_500": [500],
    }
    q_windows = []
    for window, rounds in windows.items():
        rec = recompute_q_from_eval(eval_points, run_index, rounds)
        rec["window"] = window
        q_windows.append(rec)
        merged = s2[s2.window == window][["seed", "Q_pp"]].merge(rec[["seed", "Q"]], on="seed")
        add_coverage(
            coverage,
            "Table 4 / Table B.4",
            f"Q_{window}",
            "data/skew128/eval_points.csv",
            window,
            "analysis/recompute.py",
            float(s2[s2.window == window].Q_pp.mean()),
            float(rec.Q.mean()),
            f"max seed diff {float((merged.Q_pp - merged.Q).abs().max())}",
        )
    q_eval = pd.concat(q_windows, ignore_index=True)
    q_eval.to_csv(OUT / "q_from_eval_points.csv", index=False)

    q_primary = q_eval[q_eval.window == "test_410_500"]
    q_stats = mean_ci(q_primary.Q)
    add_coverage(coverage, "Table 4", "Q_mean_pp", "data/skew128/eval_points.csv", "test_410_500", "analysis/recompute.py", 1.985, round(q_stats["mean"], 3))
    add_coverage(coverage, "Fig. 1c", "mixed_high_window_reversal", "data/skew128/eval_points.csv", "test_410_500", "analysis/recompute.py", 8, int(q_primary.window_reversal.sum()))
    q_end = q_eval[q_eval.window == "test_500_500"]
    add_coverage(coverage, "Fig. 1c", "mixed_high_round500_reversal", "data/skew128/eval_points.csv", "round 500", "analysis/recompute.py", 5, int(q_end.window_reversal.sum()))

    mech = pd.read_csv(DATA / "mechA" / "per_seed_effects.csv")
    add_coverage(coverage, "Fig. 1a", "SmallCNN_I_S3_S0", "data/mechA/per_seed_effects.csv", "7301-7316", "analysis/recompute.py", 4.727, round(float(mech.I.mean()), 3))
    b = pd.read_csv(DATA / "B" / "per_seed_effects.csv")
    add_coverage(coverage, "Fig. 1a", "ResNet_I_S3_S0", "data/B/per_seed_effects.csv", "7401-7410", "analysis/recompute.py", 3.038, round(float(b.I_B.mean()), 3))

    gate = pd.read_csv(DATA / "gate" / "gate_g4_per_seed.csv")
    gate_rows = []
    for seed in range(7201, 7209):
        def gacc(server, agg, col):
            hit = gate[(gate.seed == seed) & (gate.server == server) & (gate.aggregator == agg)]
            return float(hit[col].iloc[0])
        d_s0 = gacc("S0", "cwmed", "test_pct_410_500") - gacc("S0", "umean", "test_pct_410_500")
        d_s3 = gacc("S3", "cwmed", "test_pct_410_500") - gacc("S3", "umean", "test_pct_410_500")
        gate_rows.append({"seed": seed, "I_410_500": d_s3 - d_s0})
    gate_i = pd.DataFrame(gate_rows)
    gate_i.to_csv(OUT / "gate_I.csv", index=False)
    add_coverage(coverage, "Table B.2", "Gate_I_410_500", "data/gate/gate_g4_per_seed.csv", "7201-7208", "analysis/recompute.py", 5.275, round(float(gate_i.I_410_500.mean()), 3))

    hr = pd.read_csv(DATA / "head_r" / "summary_by_seed.csv")
    i_hl = float((hr.D_H_fc2 - hr.D_L).mean())
    i_cl = float((hr.D_C - hr.D_L).mean())
    i_cr = float((hr.D_C - hr.D_R).mean())
    add_coverage(coverage, "Fig. 3", "forward_share", "data/head_r/summary_by_seed.csv", "7501-7508", "analysis/recompute.py", 0.931, round(i_hl / i_cl, 3))
    add_coverage(coverage, "Fig. 3", "reverse_share", "data/head_r/summary_by_seed.csv", "7501-7508", "analysis/recompute.py", 0.950, round(i_cr / i_cl, 3))
    add_coverage(coverage, "Fig. 3", "I_C_L", "data/head_r/summary_by_seed.csv", "7501-7508", "analysis/recompute.py", 2.303, round(i_cl, 3))

    step = s1[(s1.cohort == "step_test") & (s1.model == "SmallCNN") & (s1.evaluation == "test")]
    gains = []
    e1 = []
    et = []
    j_split = []
    for seed in sorted(step.seed.unique()):
        l1_c = s1_lookup(step, seed=seed, operator="L", aggregator="cwmed", server_lr=0.0025, head_multiplier=1.0)
        lt_c = s1_lookup(step, seed=seed, operator="L", aggregator="cwmed", server_lr=0.0025, head_multiplier=0.015625)
        gains.append(lt_c - l1_c)
        def d(op, gamma, eta_u, eta_c):
            return s1_lookup(step, seed=seed, operator=op, aggregator="cwmed", server_lr=eta_c, head_multiplier=gamma) - s1_lookup(
                step, seed=seed, operator=op, aggregator="umean", server_lr=eta_u, head_multiplier=gamma
            )
        e1.append(d("H", 1.0, 0.00125, 0.0025) - d("L", 1.0, 0.00125, 0.0025))
        et.append(d("H", 0.015625, 0.00125, 0.0025) - d("L", 0.015625, 0.00125, 0.0025))
        j_hi = j_from_acc(
            s1_lookup(step, seed=seed, operator="L", aggregator="cwmed", server_lr=0.0025, head_multiplier=0.015625),
            s1_lookup(step, seed=seed, operator="L", aggregator="cwmed", server_lr=0.0025, head_multiplier=1.0),
            s1_lookup(step, seed=seed, operator="L", aggregator="umean", server_lr=0.0025, head_multiplier=0.015625),
            s1_lookup(step, seed=seed, operator="L", aggregator="umean", server_lr=0.0025, head_multiplier=1.0),
        )
        j_lo = j_from_acc(
            s1_lookup(step, seed=seed, operator="L", aggregator="cwmed", server_lr=0.00125, head_multiplier=0.015625),
            s1_lookup(step, seed=seed, operator="L", aggregator="cwmed", server_lr=0.00125, head_multiplier=1.0),
            s1_lookup(step, seed=seed, operator="L", aggregator="umean", server_lr=0.00125, head_multiplier=0.015625),
            s1_lookup(step, seed=seed, operator="L", aggregator="umean", server_lr=0.00125, head_multiplier=1.0),
        )
        j_split.append(0.5 * (j_lo + j_hi) if False else None)
    add_coverage(coverage, "Table 2", "L_cwmed_gain", "data/Data_Table_S1.csv", "SmallCNN step_test eta=0.0025", "analysis/recompute.py", 3.451, round(float(np.mean(gains)), 3))
    e1_stats = mean_ci(e1)
    et_stats = mean_ci(et)
    k_stats = mean_ci(np.asarray(e1) - np.asarray(et))
    add_coverage(coverage, "Fig. 4b", "E_1", "data/Data_Table_S1.csv", "SmallCNN split rates", "analysis/recompute.py", 1.76, round(e1_stats["mean"], 2))
    add_coverage(coverage, "Fig. 4b", "E_1_64", "data/Data_Table_S1.csv", "SmallCNN split rates", "analysis/recompute.py", -0.026, round(et_stats["mean"], 3))
    add_coverage(coverage, "Fig. 4b", "K", "data/Data_Table_S1.csv", "SmallCNN split rates", "analysis/recompute.py", 1.79, round(k_stats["mean"], 2))

    closeout = pd.read_csv(DATA / "closeout" / "per_seed_effects.csv")
    split = closeout[closeout.family == "smallcnn_split"]
    if len(split):
        j_mean = float(split.J_L.mean())
        add_coverage(coverage, "Table 2", "J_L_split", "data/closeout/per_seed_effects.csv", "smallcnn_split", "analysis/recompute.py", 3.271, round(j_mean, 3))

    m4 = pd.read_csv(DATA / "m4" / "per_seed_effects.csv")
    add_coverage(coverage, "Table B.3", "E_star", "data/m4/per_seed_effects.csv", "9601-9608", "analysis/recompute.py", 1.096, round(float(m4.Estar.mean()), 3))

    fem = pd.read_csv(DATA / "femnist" / "per_seed_accuracy.csv")
    add_coverage(coverage, "Table 3", "FEMNIST_rows", "data/femnist/per_seed_accuracy.csv", "8101-8108", "analysis/recompute.py", 64, len(fem))

    gate_ext = []
    for seed in range(7201, 7209):
        def gacc_ext(server, agg):
            hit = gate[(gate.seed == seed) & (gate.server == server) & (gate.aggregator == agg)]
            return float(hit["test_pct_910_1000"].iloc[0])
        d_s0 = gacc_ext("S0", "cwmed") - gacc_ext("S0", "umean")
        d_s3 = gacc_ext("S3", "cwmed") - gacc_ext("S3", "umean")
        gate_ext.append(d_s3 - d_s0)
    add_coverage(coverage, "Table B.2", "Gate_I_910_1000", "data/gate/gate_g4_per_seed.csv", "7201-7208", "analysis/recompute.py", 3.575, round(float(np.mean(gate_ext)), 3))

    tests = pd.read_csv(DATA / "closeout" / "tests.csv")
    family_p = []
    family_names = []
    p1 = closeout[closeout.family == "P1"]
    rn = closeout[closeout.family == "rn"]
    if "T" in p1.columns and p1["T"].notna().sum() == 8:
        family_p.append(mean_ci(p1["T"])["p"])
        family_names.append("P1_T")
    if "G_L_cwmed" in rn.columns and rn["G_L_cwmed"].notna().sum() == 10:
        family_p.append(mean_ci(rn["G_L_cwmed"])["p"])
        family_names.append("P2_G_L_cwmed")
    if "K" in rn.columns and rn["K"].notna().sum() == 10:
        family_p.append(mean_ci(rn["K"])["p"])
        family_names.append("P3_K")
    if len(family_p) == 3:
        adj = holm_adjust(family_p)
        for name, p_holm in zip(family_names, adj):
            stored = float(tests.loc[tests.effect == name, "holm_p"].iloc[0])
            add_coverage(coverage, "Table A.1", f"Holm_{name}", "data/closeout/per_seed_effects.csv", "Holm-3", "analysis/recompute.py", stored, float(p_holm))

    vol_rows = []
    alloc = s1[s1.cohort == "allocation"]
    eval_points = pd.read_csv(DATA / "skew128" / "eval_points.csv")
    run_index = pd.read_csv(DATA / "skew128" / "run_index.csv")
    last10 = list(range(410, 501, 10))
    for rec in alloc.itertuples(index=False):
        part = "S" if rec.allocation == "skewed" else "M"
        method = "Lt" if np.isclose(rec.head_multiplier, 0.015625) else "L1"
        hit = run_index[
            (run_index.full_seed == rec.seed)
            & (run_index.partition == part)
            & (run_index["agg"] == rec.aggregator)
            & (np.isclose(run_index.eta.astype(float), float(rec.server_lr)))
            & (run_index.method_key == method)
        ]
        sub = eval_points[(eval_points.run_id == hit.run_id.iloc[0]) & (eval_points["round"].isin(last10))]
        sd = float(sub.test_acc.std(ddof=1) * 100.0)
        vol_rows.append(abs(sd - float(rec.checkpoint_sd_pp_allocation_only)))
    add_coverage(coverage, "Data Table S1", "volatility_max_abs", "data/skew128/eval_points.csv", "allocation last ten evals, ddof=1", "analysis/recompute.py", 0.0, float(np.max(vol_rows)))

    cov = pd.DataFrame(coverage)
    cov.to_csv(OUT / "coverage.csv", index=False)
    cov.to_csv(ROOT / "documentation" / "coverage.csv", index=False)
    summary = {
        "s1_ok": s1_ok,
        "s2_ok": s2_ok,
        "q_s1_vs_s2_max_abs": max_q_diff,
        "q_primary": q_stats,
        "fig1a_smallcnn": float(mech.I.mean()),
        "fig1a_resnet": float(b.I_B.mean()),
        "fig3_forward": i_hl / i_cl,
        "fig3_reverse": i_cr / i_cl,
        "fig4_E1": e1_stats,
        "fig4_Et": et_stats,
        "fig4_K": k_stats,
        "table2_cwmed_gain": float(np.mean(gains)),
    }
    (OUT / "recompute_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["s1_ok", "s2_ok", "q_s1_vs_s2_max_abs", "fig1a_smallcnn", "fig1a_resnet", "fig3_forward", "fig3_reverse", "table2_cwmed_gain"]}, indent=2))
    print("Q", q_stats["mean"], "E1", e1_stats["mean"], "K", k_stats["mean"])


if __name__ == "__main__":
    main()
