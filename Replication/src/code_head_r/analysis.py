import json
import math
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data import OUT, load_config

ROUND_COLS = [
    "round",
    "norm_g",
    "norm_theta_step",
    "eff_step_norm",
    "eq_p10",
    "eq_p50",
    "eq_p90",
    "eq_p99",
    "probe_loss",
    "probe_acc",
    "test_acc",
]
CLIENT_COLS = ["round", "client_id", "n_samples", "norm_delta"]
BRANCH_COLS = ["round", "probe_loss", "eff_step_norm", "amp_vs_B0"]
BRANCHES = ["B0", "B1a", "B1b", "B1c", "B4"]
SPEC_AMP = {1: 16.1, 10: 5.2, 50: 2.5, 100: 1.9, 200: 1.5, 300: 1.3}

def _write_frame(df, path, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.loc[:, cols]
    df.to_parquet(path, index=False, engine="pyarrow")

def write_round_table(rows, path):
    df = pd.DataFrame(rows)
    df["round"] = df["round"].astype("int64")
    for col in ROUND_COLS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    _write_frame(df, path, ROUND_COLS)

def write_client_table(rows, path):
    df = pd.DataFrame(rows)
    df["round"] = df["round"].astype("int64")
    df["client_id"] = df["client_id"].astype("int64")
    df["n_samples"] = df["n_samples"].astype("int64")
    df["norm_delta"] = pd.to_numeric(df["norm_delta"], errors="coerce")
    _write_frame(df, path, CLIENT_COLS)

def write_branch_table(rows, path):
    df = pd.DataFrame(rows)
    df["round"] = df["round"].astype("int64")
    for col in BRANCH_COLS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    _write_frame(df, path, BRANCH_COLS)

def _c_clip_from_clients(df):
    sub = df[(df["round"] >= 1) & (df["round"] <= 100)]
    values = sub["norm_delta"].to_numpy(dtype=np.float64)
    if values.size != 1000:
        raise RuntimeError(f"c_clip expected 1000 client norms, got {values.size}")
    q50, q90, q95, q99 = [float(v) for v in np.quantile(values, [0.5, 0.9, 0.95, 0.99])]
    counts, edges = np.histogram(values, bins=20)
    per_round = []
    for r in range(1, 101):
        part = sub.loc[sub["round"] == r, "norm_delta"].to_numpy(dtype=np.float64)
        if part.size != 10:
            raise RuntimeError(f"round {r} has {part.size} client norms")
        per_round.append(float(np.quantile(part, 0.9)))
    return {
        "C": q90,
        "quantiles": {"p50": q50, "p90": q90, "p95": q95, "p99": q99, "max": float(np.max(values))},
        "hist": {"edges": [float(v) for v in edges], "counts": [int(v) for v in counts]},
        "per_round_p90": per_round,
        "count": 1000,
    }

def _fig_loss(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["round"], df["probe_loss"], color="C0")
    ax.axvline(300, color="gray", linestyle="--", label="t=300")
    ax.set_xlim(0, 600)
    ax.set_xlabel("round")
    ax.set_ylabel("probe_loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_loss.png", dpi=120)
    plt.close(fig)

def _fig_effstep(df):
    sub = df[df["round"] >= 1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(sub["round"], sub["eff_step_norm"], color="C0")
    ax.set_xlim(0, 600)
    ax.set_xlabel("round")
    ax.set_ylabel("eff_step_norm")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_effstep.png", dpi=120)
    plt.close(fig)

def write_main_artifacts():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    rounds = pd.read_parquet(OUT / "rounds.parquet")
    clients = pd.read_parquet(OUT / "clients.parquet")
    payload = _c_clip_from_clients(clients)
    with open(OUT / "c_clip.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _fig_loss(rounds)
    _fig_effstep(rounds)
    print(f"C={payload['C']:.6g} wrote c_clip.json fig_loss.png fig_effstep.png", flush=True)
    return payload

def _loss_map(df):
    return {int(r): float(v) for r, v in zip(df["round"], df["probe_loss"])}

def criterion1_from_disk():
    rounds = pd.read_parquet(OUT / "rounds.parquet")
    b0 = pd.read_parquet(OUT / "fork" / "branch_B0.parquet")
    main = _loss_map(rounds)
    other = _loss_map(b0)
    diffs = []
    for r in range(301, 401):
        diffs.append(abs(other[r] - main[r]))
    max_abs = float(max(diffs))
    diff_301 = float(abs(other[301] - main[301]))
    return {
        "pass": bool(max_abs <= 1e-5 and diff_301 < 1e-12),
        "max_abs_diff": max_abs,
        "diff_301": diff_301,
    }

def _theory_b1a(k, beta2=0.999):
    t = 300 + k
    return math.sqrt((1.0 - beta2 ** t) / (1.0 - beta2 ** k))

def _series(df):
    return {int(r): float(v) for r, v in zip(df["round"], df["amp_vs_B0"])}

def _amp_from_eff(branches):
    b0 = {
        int(r): float(v)
        for r, v in zip(branches["B0"]["round"], branches["B0"]["eff_step_norm"])
    }
    out = {}
    for name, df in branches.items():
        frame = df.copy()
        if name == "B0":
            frame["amp_vs_B0"] = 1.0
        else:
            frame["amp_vs_B0"] = [
                float(e) / b0[int(r)] for r, e in zip(frame["round"], frame["eff_step_norm"])
            ]
        write_branch_table(frame.to_dict(orient="records"), OUT / "fork" / f"branch_{name}.parquet")
        out[name] = frame
    return out

def _ad(loss_x, loss_0):
    excess = 0.0
    deficit = 0.0
    for r in range(301, 401):
        excess += max(0.0, loss_x[r] - loss_0[r])
        deficit += max(0.0, loss_0[r] - loss_x[r])
    return excess, deficit

def _ratio(d_value, a_value):
    if a_value == 0.0 and d_value > 0.0:
        return None, True, True
    if a_value == 0.0:
        return None, False, False
    ratio = d_value / a_value
    return ratio, False, bool(ratio >= 4.0)

def _slope_last_50(rounds):
    sub = rounds[(rounds["round"] >= 551) & (rounds["round"] <= 600) & rounds["test_acc"].notna()]
    xs = sub["round"].to_numpy(dtype=np.float64)
    ys = sub["test_acc"].to_numpy(dtype=np.float64)
    if xs.size < 2:
        raise RuntimeError("not enough test points in rounds 551..600")
    slope = float(np.polyfit(xs, ys, 1)[0])
    return slope, [int(v) for v in xs]

def _first_below_two(amps):
    for r in range(301, 401):
        if amps[r] < 2.0:
            return r - 300, r
    return None, None

def write_partial_criterion1(crit):
    payload = {
        "A": None,
        "D": None,
        "recovery_fraction": None,
        "criterion1": crit,
        "criterion2": {"pass": None, "ran": False},
        "criterion3": {"recovery_fraction": None, "ran": False},
        "amp_table": None,
        "n_coord_sqrt_v_below_eps_at_301": None,
        "notes": {
            "stop": "criterion 1 failed; B1a/B1b/B1c/B4 were not run",
        },
    }
    path = OUT / "fork" / "fork_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path

def write_fork_report():
    cfg = load_config()
    rounds = pd.read_parquet(OUT / "rounds.parquet")
    branches = {}
    losses = {}
    amps = {}
    for name in BRANCHES:
        df = pd.read_parquet(OUT / "fork" / f"branch_{name}.parquet")
        branches[name] = df
        losses[name] = _loss_map(df)
    branches = _amp_from_eff(branches)
    for name in BRANCHES:
        amps[name] = _series(branches[name])
    crit1 = criterion1_from_disk()
    a_values = {}
    d_values = {}
    for name in BRANCHES:
        if name == "B0":
            a_values[name], d_values[name] = _ad(losses["B0"], losses["B0"])
        else:
            a_values[name], d_values[name] = _ad(losses[name], losses["B0"])
    ratio, infinite, ratio_pass = _ratio(d_values["B1a"], a_values["B1a"])
    amp_301 = float(amps["B1a"][301])
    amp_low = 16.1 * 0.7
    amp_high = 16.1 * 1.3
    amp_ok = bool(amp_low <= amp_301 <= amp_high)
    crit2_pass = bool(ratio_pass and amp_ok)
    if d_values["B1a"] == 0.0:
        recovery = None
    else:
        recovery = (d_values["B1a"] - d_values["B4"]) / d_values["B1a"]
    rows_310 = []
    for k in range(1, 11):
        r = 300 + k
        rows_310.append(
            {
                "round": r,
                "k": k,
                "measured_B1a": amps["B1a"][r],
                "theory_B1a": _theory_b1a(k),
                "spec_B1a": SPEC_AMP.get(k),
                "measured_B1b": amps["B1b"][r],
                "spec_theory_B1b": 1.0,
            }
        )
    reference = []
    for k in (1, 10, 50, 100, 200, 300):
        r = 300 + k
        measured = amps["B1a"][r] if r in amps["B1a"] else None
        measured_b = amps["B1b"][r] if r in amps["B1b"] else None
        reference.append(
            {
                "k": k,
                "round": r,
                "spec_B1a": SPEC_AMP[k],
                "theory_B1a": _theory_b1a(k),
                "measured_B1a": measured,
                "measured_B1b": measured_b,
                "spec_theory_B1b": 1.0,
            }
        )
    v = torch.load(OUT / "fork" / "v_301.pt", map_location="cpu", weights_only=True)
    eps = float(cfg["server"]["eps"])
    n_coord = int(torch.count_nonzero(torch.sqrt(v) < eps).item())
    c_clip = json.loads((OUT / "c_clip.json").read_text(encoding="utf-8"))
    slope, slope_rounds = _slope_last_50(rounds)
    k_below, round_below = _first_below_two(amps["B1a"])
    s = float(branches["B1a"].loc[branches["B1a"]["round"] == 301, "eff_step_norm"].iloc[0])
    s = s / float(branches["B0"].loc[branches["B0"]["round"] == 301, "eff_step_norm"].iloc[0])
    payload = {
        "A": a_values,
        "D": d_values,
        "recovery_fraction": recovery,
        "criterion1": crit1,
        "criterion2": {
            "pass": crit2_pass,
            "D_over_A": ratio,
            "D_over_A_infinite": infinite,
            "amp_301": amp_301,
            "amp_low": amp_low,
            "amp_high": amp_high,
            "amp_in_band": amp_ok,
        },
        "criterion3": {"recovery_fraction": recovery, "threshold": None},
        "amp_table": {
            "definition": "||eff_branch||_2 / ||eff_B0||_2",
            "formula_B1a": "sqrt((1-beta2^(300+k))/(1-beta2^k))",
            "beta2": 0.999,
            "rounds_301_310": rows_310,
            "reference_k": reference,
        },
        "n_coord_sqrt_v_below_eps_at_301": n_coord,
        "B4_s": s,
        "reported_scalars": {
            "amp_B1a_301": amp_301,
            "rounds_until_amp_B1a_below_2": k_below,
            "round_when_amp_B1a_below_2": round_below,
            "D_B1a": d_values["B1a"],
            "recovery_fraction": recovery,
            "C": c_clip["C"],
            "test_acc_slope_last_50_rounds": slope,
            "test_acc_slope_window": [551, 600],
            "test_acc_slope_rounds_used": slope_rounds,
        },
        "notes": {
            "amp_definition": "||eff_branch||_2 / ||eff_B0||_2. The first report stored the reciprocal.",
            "spec_theory_B1b": "The preregistered constant 1.00 omitted bias correction. Under an eps-dominated denominator the round-301 B1b factor is 1/(1-beta1)=10.",
            "n_coord_definition": "count of coordinates with sqrt(v_i) < eps on the main-run second moment after the round-301 update; v is not v_hat",
            "d": int(v.numel()),
            "eps": eps,
            "B4_s_definition": "eff_step_norm(B1a, 301) / eff_step_norm(B0, 301), held fixed for rounds 301..400",
        },
    }
    path = OUT / "fork" / "fork_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _fig_fork(rounds, branches)
    print(f"wrote {path}", flush=True)
    return payload

def _fig_fork(rounds, branches):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for name in BRANCHES:
        df = branches[name]
        ax1.plot(df["round"], df["probe_loss"], label=name)
        ax2.plot(df["round"], df["amp_vs_B0"], label=name)
    main = rounds[(rounds["round"] >= 301) & (rounds["round"] <= 400)]
    ax1.plot(main["round"], main["probe_loss"], linestyle="--", color="black", label="main")
    ax1.set_ylabel("probe_loss")
    ax2.set_ylabel("amp_vs_B0")
    ax2.set_xlabel("round")
    ax1.set_xlim(301, 400)
    ax1.legend(ncol=3)
    ax2.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_fork.png", dpi=120)
    plt.close(fig)

if __name__ == "__main__":
    if (OUT / "rounds.parquet").exists() and (OUT / "clients.parquet").exists():
        write_main_artifacts()
    report = OUT / "fork" / "fork_report.json"
    needed = [OUT / "fork" / f"branch_{name}.parquet" for name in BRANCHES]
    if all(path.exists() for path in needed) and (OUT / "fork" / "v_301.pt").exists():
        write_fork_report()
    elif not report.exists():
        print("fork branches are incomplete; skipped fork_report.json", flush=True)
