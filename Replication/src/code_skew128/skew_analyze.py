from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "skew128"
PRIMARY = tuple(range(410, 501, 10))
W310 = tuple(range(310, 501, 10))
W460 = tuple(range(460, 501, 10))
ETA = {"lo": "0.00125", "hi": "0.0025"}
GAMMA = {"1": "L1", "t": "Lt"}
AGG = {"u": "umean", "m": "cwmed"}

def pct(value):
    return float(value) * 100.0

def window_acc(rows, rounds):
    by_round = {int(row["round"]): row for row in rows}
    missing = [rnd for rnd in rounds if rnd not in by_round]
    if missing:
        raise RuntimeError(f"missing eval rounds {missing}")
    acc = [float(by_round[rnd]["test_acc"]) for rnd in rounds]
    correct = [int(by_round[rnd]["test_correct"]) for rnd in rounds]
    return pct(float(np.mean(acc))), correct

def cell_key(seed, partition, eta_name, gamma_name, agg_name):
    return (int(seed), partition, eta_name, gamma_name, agg_name)

def load_cells(seeds):
    cells = {}
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    for job in plan["jobs"]:
        dest = Path(job["dest"])
        rows = [json.loads(line) for line in (dest / "test_eval.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        eta_name = "lo" if job["eta"] == "0.00125" else "hi" if job["eta"] == "0.0025" else None
        gamma_name = "1" if job["method_key"] == "L1" else "t" if job["method_key"] == "Lt" else None
        agg_name = "u" if job["agg"] == "umean" else "m" if job["agg"] == "cwmed" else None
        if None in (eta_name, gamma_name, agg_name):
            raise RuntimeError(job["run_id"])
        key = cell_key(job["full_seed"], job["partition"], eta_name, gamma_name, agg_name)
        if key in cells:
            raise RuntimeError(f"duplicate {key}")
        cells[key] = {"job": job, "rows": rows}
    expected = len(seeds) * 16
    if len(cells) != expected:
        raise RuntimeError(f"expected {expected} cells, got {len(cells)}")
    return cells

def seed_effects(cells, seed, rounds):
    acc = {}
    for partition in ("S", "M"):
        for eta_name in ("lo", "hi"):
            for gamma_name in ("1", "t"):
                for agg_name in ("u", "m"):
                    key = cell_key(seed, partition, eta_name, gamma_name, agg_name)
                    if key not in cells:
                        raise RuntimeError(f"missing {key}")
                    acc[key], _correct = window_acc(cells[key]["rows"], rounds)
    def A(partition, eta_name, gamma_name, agg_name):
        return acc[cell_key(seed, partition, eta_name, gamma_name, agg_name)]
    out = {"seed": int(seed)}
    for partition in ("S", "M"):
        for eta_name in ("lo", "hi"):
            d1 = A(partition, eta_name, "1", "m") - A(partition, eta_name, "1", "u")
            dt = A(partition, eta_name, "t", "m") - A(partition, eta_name, "t", "u")
            dm = A(partition, eta_name, "t", "m") - A(partition, eta_name, "1", "m")
            du = A(partition, eta_name, "t", "u") - A(partition, eta_name, "1", "u")
            j = dm - du
            if abs(j - (dt - d1)) > 1e-10:
                raise RuntimeError("J identity failed")
            out[f"D1_{partition}_{eta_name}"] = d1
            out[f"Dt_{partition}_{eta_name}"] = dt
            out[f"dm_{partition}_{eta_name}"] = dm
            out[f"du_{partition}_{eta_name}"] = du
            out[f"J_{partition}_{eta_name}"] = j
        out[f"T_{partition}"] = out[f"J_{partition}_hi"] - out[f"J_{partition}_lo"]
        for gamma_name in ("1", "t"):
            for agg_name, label in (("u", "U"), ("m", "Mlr")):
                out[f"{label}_{partition}_{gamma_name}"] = A(partition, "hi", gamma_name, agg_name) - A(partition, "lo", gamma_name, agg_name)
    out["B_lo"] = out["J_S_lo"] - out["J_M_lo"]
    out["B_hi"] = out["J_S_hi"] - out["J_M_hi"]
    out["Q"] = 0.5 * (out["B_lo"] + out["B_hi"])
    out["W_m"] = 0.5 * ((out["dm_S_lo"] - out["dm_M_lo"]) + (out["dm_S_hi"] - out["dm_M_hi"]))
    out["W_u"] = 0.5 * ((out["du_S_lo"] - out["du_M_lo"]) + (out["du_S_hi"] - out["du_M_hi"]))
    if abs(out["Q"] - (out["W_m"] - out["W_u"])) > 1e-10:
        raise RuntimeError("Q decomposition failed")
    out["T_diff"] = out["T_S"] - out["T_M"]
    if abs(out["T_diff"] - (out["B_hi"] - out["B_lo"])) > 1e-10:
        raise RuntimeError("T identity failed")
    out["acc"] = {f"{p}_{e}_{g}_{a}": acc[cell_key(seed, p, e, g, a)] for p in ("S", "M") for e in ("lo", "hi") for g in ("1", "t") for a in ("u", "m")}
    return out

def summarize(values):
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else float("nan")
    degenerate = bool(n > 1 and sd == 0.0)
    if n > 1 and sd > 0:
        tcrit = float(stats.t.ppf(0.975, n - 1))
        half = tcrit * sd / math.sqrt(n)
        tstat, p = stats.ttest_1samp(arr, 0.0)
        tstat = float(tstat)
        p = float(p)
    else:
        half = 0.0 if degenerate else float("nan")
        tstat = float("nan")
        p = float("nan")
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": (sd / math.sqrt(n)) if n > 1 else float("nan"),
        "ci_low": mean - half if n > 1 else float("nan"),
        "ci_high": mean + half if n > 1 else float("nan"),
        "t": tstat,
        "p": p,
        "df": n - 1,
        "degenerate_variance": degenerate,
        "n_pos": int((arr > 0).sum()),
        "n_zero": int((arr == 0).sum()),
        "n_neg": int((arr < 0).sum()),
        "values": [float(v) for v in arr],
    }

def sign_flip(values):
    arr = np.asarray(values, dtype=float)
    observed = abs(float(arr.mean()))
    hits = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(arr)):
        flipped = abs(float(np.mean(arr * np.asarray(signs))))
        total += 1
        if flipped + 1e-15 >= observed:
            hits += 1
    return {"n": total, "hits": hits, "proportion": hits / total, "observed_abs_mean": observed}

def leave_one_out(values):
    arr = np.asarray(values, dtype=float)
    rows = []
    for i in range(len(arr)):
        kept = np.delete(arr, i)
        rows.append({"dropped_index": i, "mean": float(kept.mean())})
    return rows

def formula_fixture():
    base = 50.0
    delta = {
        ("S", "lo", "m"): 2.0,
        ("S", "lo", "u"): 0.5,
        ("S", "hi", "m"): 1.0,
        ("S", "hi", "u"): 1.0,
        ("M", "lo", "m"): 1.0,
        ("M", "lo", "u"): 0.5,
        ("M", "hi", "m"): 0.5,
        ("M", "hi", "u"): 0.5,
    }
    cells = {}
    seed = 1
    for partition in ("S", "M"):
        for eta_name in ("lo", "hi"):
            for agg_name in ("u", "m"):
                for gamma_name, add in (("1", 0.0), ("t", delta[(partition, eta_name, agg_name)])):
                    acc = (base + add) / 100.0
                    rows = [{"round": rnd, "test_acc": acc, "test_correct": int(round(acc * 10000))} for rnd in PRIMARY]
                    cells[cell_key(seed, partition, eta_name, gamma_name, agg_name)] = {"rows": rows}
    got = seed_effects(cells, seed, PRIMARY)
    expect = {"B_lo": 1.0, "B_hi": 0.0, "Q": 0.5, "W_m": 0.75, "W_u": 0.25}
    bad = [name for name, value in expect.items() if abs(got[name] - value) > 1e-12]
    swapped = {}
    for key, payload in cells.items():
        seed_i, partition, eta_name, gamma_name, agg_name = key
        other = "M" if partition == "S" else "S"
        swapped[cell_key(seed_i, other, eta_name, gamma_name, agg_name)] = payload
    flipped = seed_effects(swapped, seed, PRIMARY)
    if abs(flipped["Q"] + got["Q"]) > 1e-12:
        bad.append("swap sign")
    equal = {}
    for partition in ("S", "M"):
        for eta_name in ("lo", "hi"):
            for agg_name in ("u", "m"):
                for gamma_name, add in (("1", 0.0), ("t", 1.25)):
                    acc = (base + add) / 100.0
                    rows = [{"round": rnd, "test_acc": acc, "test_correct": int(round(acc * 10000))} for rnd in PRIMARY]
                    equal[cell_key(seed, partition, eta_name, gamma_name, agg_name)] = {"rows": rows}
    zero = seed_effects(equal, seed, PRIMARY)
    if abs(zero["Q"]) > 1e-12:
        bad.append("equal gain")
    return {"ok": not bad, "bad": bad, "got": {k: got[k] for k in expect}}

def analyze(seeds):
    fixture = formula_fixture()
    if not fixture["ok"]:
        raise RuntimeError(fixture)
    cells = load_cells(seeds)
    per_seed = [seed_effects(cells, seed, PRIMARY) for seed in seeds]
    q = summarize([row["Q"] for row in per_seed])
    summary_dir = OUT / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    effect_rows = []
    for row in per_seed:
        flat = {k: v for k, v in row.items() if k != "acc"}
        effect_rows.append(flat)
    pd.DataFrame(effect_rows).to_csv(summary_dir / "per_seed_effects.csv", index=False)
    tests = {"Q": q, "sign_flip": sign_flip(q["values"]), "leave_one_out": leave_one_out(q["values"])}
    (summary_dir / "analysis.json").write_text(json.dumps({"fixture": fixture, "tests": tests, "per_seed": effect_rows}, indent=2) + "\n", encoding="utf-8")
    return {"fixture": fixture, "tests": tests, "per_seed": per_seed}
