from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "skew128"
ROUNDS = (410, 420, 430, 440, 450, 460, 470, 480, 490, 500)

def _rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def _mean_pct(rows):
    by_round = {int(row["round"]): float(row["test_acc"]) for row in rows}
    if sorted(by_round) != list(range(310, 501, 10)) and not set(ROUNDS).issubset(by_round):
        raise RuntimeError(f"eval rounds incomplete in recompute: {sorted(by_round)}")
    vals = [by_round[rnd] for rnd in ROUNDS]
    return float(np.mean(vals) * 100.0)

def recompute():
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    jobs = plan["jobs"]
    if len(jobs) != 128:
        raise RuntimeError(f"job count {len(jobs)}")
    table = {}
    train_rounds = 0
    client_rows = 0
    test_points = 0
    for job in jobs:
        dest = Path(job["dest"])
        if not (dest / "DONE").exists():
            raise RuntimeError(f"missing DONE {job['run_id']}")
        metrics = _rows(dest / "metrics.jsonl")
        clients = _rows(dest / "clients.jsonl")
        tests = _rows(dest / "test_eval.jsonl")
        if [int(row["round"]) for row in metrics] != list(range(0, 501)):
            raise RuntimeError(f"metric rounds {job['run_id']}")
        if any("test_acc" in row and row["test_acc"] is not None for row in metrics):
            raise RuntimeError(f"training log contains test accuracy {job['run_id']}")
        if len(clients) != 5000:
            raise RuntimeError(f"client rows {job['run_id']} {len(clients)}")
        if sorted(int(row["round"]) for row in tests) != list(range(310, 501, 10)):
            raise RuntimeError(f"test points {job['run_id']}")
        train_rounds += 500
        client_rows += len(clients)
        test_points += len(tests)
        key = (int(job["full_seed"]), job["partition"], job["eta"], job["method_key"], job["agg"])
        if key in table:
            raise RuntimeError(f"duplicate {key}")
        table[key] = _mean_pct(tests)
    if train_rounds != 64000 or client_rows != 640000 or test_points != 2560:
        raise RuntimeError(f"counts rounds={train_rounds} clients={client_rows} tests={test_points}")

    seeds = sorted({int(job["full_seed"]) for job in jobs})
    if len(seeds) != 8:
        raise RuntimeError(seeds)
    per_seed = []
    for seed in seeds:
        def A(partition, eta, method, agg):
            return table[(seed, partition, eta, method, agg)]

        rec = {"seed": seed}
        for partition in ("S", "M"):
            for eta, eta_name in (("0.00125", "lo"), ("0.0025", "hi")):
                dm = A(partition, eta, "Lt", "cwmed") - A(partition, eta, "L1", "cwmed")
                du = A(partition, eta, "Lt", "umean") - A(partition, eta, "L1", "umean")
                rec[f"J_{partition}_{eta_name}"] = dm - du
                rec[f"dm_{partition}_{eta_name}"] = dm
                rec[f"du_{partition}_{eta_name}"] = du
        rec["B_lo"] = rec["J_S_lo"] - rec["J_M_lo"]
        rec["B_hi"] = rec["J_S_hi"] - rec["J_M_hi"]
        rec["Q"] = (rec["B_lo"] + rec["B_hi"]) / 2.0
        wm = ((rec["dm_S_lo"] - rec["dm_M_lo"]) + (rec["dm_S_hi"] - rec["dm_M_hi"])) / 2.0
        wu = ((rec["du_S_lo"] - rec["du_M_lo"]) + (rec["du_S_hi"] - rec["du_M_hi"])) / 2.0
        if abs(rec["Q"] - (wm - wu)) > 1e-12:
            raise RuntimeError("independent Q split failed")
        rec["W_m"] = wm
        rec["W_u"] = wu
        per_seed.append(rec)

    primary = json.loads((OUT / "summary" / "analysis.json").read_text(encoding="utf-8"))
    primary_q = {int(row["seed"]): float(row["Q"]) for row in primary["per_seed"]}
    diffs = []
    for row in per_seed:
        diff = abs(row["Q"] - primary_q[row["seed"]])
        diffs.append(diff)
        if diff > 1e-8:
            raise RuntimeError(f"Q mismatch seed {row['seed']} diff {diff}")
    payload = {
        "train_rounds": train_rounds,
        "client_rows": client_rows,
        "test_points": test_points,
        "cells": len(table),
        "seeds": seeds,
        "per_seed": per_seed,
        "max_abs_q_diff_pp": max(diffs),
        "q_mean": float(np.mean([row["Q"] for row in per_seed])),
    }
    out = OUT / "summary" / "independent_recompute.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(per_seed).to_csv(OUT / "summary" / "independent_per_seed.csv", index=False)
    return payload
