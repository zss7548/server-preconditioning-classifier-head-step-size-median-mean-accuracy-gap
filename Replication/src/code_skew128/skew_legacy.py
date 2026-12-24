from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from derive import derive
from skew_partition import load_pool

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "skew128"
SMALL_SEEDS = tuple(range(10701, 10709))
RN_SEEDS = tuple(range(7401, 7411))
EVALS = tuple(range(110, 501, 10))

def _jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def _small_dest(seed, method, agg, eta):
    roots = [
        PROJECT / "out" / "m7_overnight" / "confirm",
        PROJECT / "out" / "closeout" / "confirm",
    ]
    hits = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.iterdir():
            name = path.name
            if path.is_dir() and f"s{seed}" in name and method in name and agg in name and eta in name and (path / "DONE").exists():
                hits.append(path)
    if len(hits) != 1:
        raise RuntimeError(f"smallcnn dest {seed} {method} {agg} {eta}: {[str(h) for h in hits]}")
    return hits[0]

def _rn_dest(seed, method, agg):
    if method == "L1":
        path = PROJECT / "out" / "B" / "confirm" / f"L_{agg}_0.005_s{seed}"
    elif method == "Lt":
        path = PROJECT / "out" / "closeout" / "confirm" / f"r1_Lt_{agg}_e0.005_s{seed}"
    else:
        raise RuntimeError(method)
    if not path.exists():
        raise RuntimeError(f"missing rn {path}")
    return path

def _clients(dest):
    parquet = Path(dest) / "clients.parquet"
    if parquet.exists():
        frame = pd.read_parquet(parquet)
        return [{"round": int(row.round), "client_id": int(row.client_id)} for row in frame.itertuples(index=False)]
    return _jsonl(Path(dest) / "clients.jsonl")

def _metrics(dest):
    parquet = Path(dest) / "metrics.parquet"
    if parquet.exists():
        frame = pd.read_parquet(parquet)
        rows = []
        for row in frame.itertuples(index=False):
            acc = getattr(row, "test_acc", None)
            rows.append({"round": int(row.round), "test_acc": None if acc is None or acc != acc else float(acc)})
        return rows
    return _jsonl(Path(dest) / "metrics.jsonl")

def _partition(kind, seed):
    if kind == "smallcnn":
        path = PROJECT / "out" / "m7_overnight" / "splits" / f"partition_{seed}.npz"
    else:
        path = PROJECT / "out" / "B" / "splits" / f"partition_{seed}.npz"
    blob = np.load(path)
    return [blob[f"c{i}"] for i in range(100)], str(path)

def _z_from_clients(clients, y_pool, ids):
    props = []
    for cid in ids:
        labels = y_pool[np.asarray(clients[int(cid)], dtype=np.int64)]
        hist = np.bincount(labels, minlength=10).astype(np.float64)
        props.append(hist / hist.sum())
    props = np.stack(props, axis=0)
    z = np.median(props, axis=0)
    return float(np.linalg.norm(z - z.mean()))

def _series(kind, seed, method, agg, eta, y_pool):
    dest = _small_dest(seed, method, agg, eta) if kind == "smallcnn" else _rn_dest(seed, method, agg)
    clients, part_path = _partition(kind, seed)
    logs = _clients(dest)
    by_round = {}
    for row in logs:
        by_round.setdefault(int(row["round"]), []).append(int(row["client_id"]))
    metrics = {int(row["round"]): row.get("test_acc") for row in _metrics(dest)}
    z = {}
    source = "observed"
    for rnd in range(1, 501):
        ids = by_round.get(rnd)
        if ids is None or len(ids) != 10:
            source = "missing"
            break
        z[rnd] = _z_from_clients(clients, y_pool, ids)
    return {"dest": str(dest), "partition": part_path, "source": source, "z": z, "test": metrics}

def _block_groups(z_by_round):
    groups = []
    for block_start in (110, 210, 310, 410):
        rounds = list(range(block_start, block_start + 100, 10))
        ordered = sorted(rounds, key=lambda rnd: (z_by_round[rnd], rnd))
        groups.append([ordered[i : i + 2] for i in range(0, 10, 2)])
    return groups

def _features(cache, kind, seed, eta, rnd, y_pool):
    base = cache[(kind, seed, "L1", "cwmed", eta)]
    dest_clients, _ = _partition(kind, seed)
    logs = _clients(base["dest"])
    ids = [int(row["client_id"]) for row in logs if int(row["round"]) == rnd]
    sizes = []
    tvs = []
    steps = 0
    for cid in ids:
        labels = y_pool[np.asarray(dest_clients[cid], dtype=np.int64)]
        sizes.append(len(labels))
        hist = np.bincount(labels, minlength=10).astype(np.float64)
        prop = hist / hist.sum()
        tvs.append(float(0.5 * np.abs(prop - 0.1).sum()))
        steps += int(np.ceil(len(labels) / 32))
    sizes = np.asarray(sizes, dtype=float)
    return {
        "round": float(rnd),
        "size_mean": float(sizes.mean()),
        "size_cv": float(sizes.std(ddof=0) / sizes.mean()) if sizes.mean() else 0.0,
        "steps": float(steps),
        "tv_mean": float(np.mean(tvs)),
        "z": float(base["z"][rnd]),
    }

def _fit_predict(train_x, train_y):
    beta, *_ = np.linalg.lstsq(train_x, train_y, rcond=None)
    return beta

def _regressions(cache, y_pool, notes):
    rows = []
    for eta in ("0.00125", "0.0025"):
        for target in ("dm", "J"):
            train_y = []
            train_base = []
            train_ext = []
            for seed in SMALL_SEEDS:
                for rnd in range(110, 301, 10):
                    feat = _features(cache, "smallcnn", seed, eta, rnd, y_pool)
                    a_m_t = cache[("smallcnn", seed, "Lt", "cwmed", eta)]["test"].get(rnd)
                    a_m_1 = cache[("smallcnn", seed, "L1", "cwmed", eta)]["test"].get(rnd)
                    a_u_t = cache[("smallcnn", seed, "Lt", "umean", eta)]["test"].get(rnd)
                    a_u_1 = cache[("smallcnn", seed, "L1", "umean", eta)]["test"].get(rnd)
                    if None in (a_m_t, a_m_1, a_u_t, a_u_1):
                        continue
                    dm = (float(a_m_t) - float(a_m_1)) * 100.0
                    du = (float(a_u_t) - float(a_u_1)) * 100.0
                    train_y.append(dm if target == "dm" else dm - du)
                    train_base.append([1.0, feat["round"], feat["size_mean"], feat["size_cv"], feat["steps"], feat["tv_mean"]])
                    train_ext.append([1.0, feat["round"], feat["size_mean"], feat["size_cv"], feat["steps"], feat["tv_mean"], feat["z"]])
            if len(train_y) < 10:
                notes.append(f"regression train short {eta} {target}")
                continue
            train_y = np.asarray(train_y, dtype=float)
            train_base = np.asarray(train_base, dtype=float)
            train_ext = np.asarray(train_ext, dtype=float)
            mu_b = train_base[:, 1:].mean(axis=0)
            sd_b = train_base[:, 1:].std(axis=0)
            sd_b[sd_b == 0] = 1.0
            mu_e = train_ext[:, 1:].mean(axis=0)
            sd_e = train_ext[:, 1:].std(axis=0)
            sd_e[sd_e == 0] = 1.0
            xb = train_base.copy()
            xe = train_ext.copy()
            xb[:, 1:] = (xb[:, 1:] - mu_b) / sd_b
            xe[:, 1:] = (xe[:, 1:] - mu_e) / sd_e
            beta_b = _fit_predict(xb, train_y)
            beta_e = _fit_predict(xe, train_y)

            def rmse_on(kind, seeds, eta_use, start, stop):
                ys, pb, pe = [], [], []
                for seed in seeds:
                    for rnd in range(start, stop + 1, 10):
                        feat = _features(cache, kind, seed, eta_use, rnd, y_pool)
                        a_m_t = cache[(kind, seed, "Lt", "cwmed", eta_use)]["test"].get(rnd)
                        a_m_1 = cache[(kind, seed, "L1", "cwmed", eta_use)]["test"].get(rnd)
                        a_u_t = cache[(kind, seed, "Lt", "umean", eta_use)]["test"].get(rnd)
                        a_u_1 = cache[(kind, seed, "L1", "umean", eta_use)]["test"].get(rnd)
                        if None in (a_m_t, a_m_1, a_u_t, a_u_1):
                            continue
                        dm = (float(a_m_t) - float(a_m_1)) * 100.0
                        du = (float(a_u_t) - float(a_u_1)) * 100.0
                        ys.append(dm if target == "dm" else dm - du)
                        xb1 = np.array([feat["round"], feat["size_mean"], feat["size_cv"], feat["steps"], feat["tv_mean"]], dtype=float)
                        xe1 = np.array([feat["round"], feat["size_mean"], feat["size_cv"], feat["steps"], feat["tv_mean"], feat["z"]], dtype=float)
                        pb.append(float(beta_b[0] + ((xb1 - mu_b) / sd_b) @ beta_b[1:]))
                        pe.append(float(beta_e[0] + ((xe1 - mu_e) / sd_e) @ beta_e[1:]))
                if not ys:
                    return None
                ys = np.asarray(ys)
                return {
                    "rmse_base": float(np.sqrt(np.mean((ys - np.asarray(pb)) ** 2))),
                    "rmse_ext": float(np.sqrt(np.mean((ys - np.asarray(pe)) ** 2))),
                }

            small = rmse_on("smallcnn", SMALL_SEEDS, eta, 310, 500)
            rn = rmse_on("rn8gn", RN_SEEDS, "0.005", 310, 500)
            rows.append({
                "eta": eta,
                "target": target,
                "small_rmse_base": None if small is None else small["rmse_base"],
                "small_rmse_ext": None if small is None else small["rmse_ext"],
                "small_rmse_diff": None if small is None else small["rmse_ext"] - small["rmse_base"],
                "rn_rmse_base": None if rn is None else rn["rmse_base"],
                "rn_rmse_ext": None if rn is None else rn["rmse_ext"],
                "rn_rmse_diff": None if rn is None else rn["rmse_ext"] - rn["rmse_base"],
                "label": "exploratory_regression",
            })
    return rows

def run_legacy():
    pool = load_pool()
    y_pool = pool["y_pool"]
    notes = []
    try:
        configs = []
        for seed in SMALL_SEEDS:
            for eta in ("0.00125", "0.0025"):
                for agg in ("umean", "cwmed"):
                    for method in ("L1", "Lt"):
                        configs.append(("smallcnn", seed, method, agg, eta))
        for seed in RN_SEEDS:
            for agg in ("umean", "cwmed"):
                for method in ("L1", "Lt"):
                    configs.append(("rn8gn", seed, method, agg, "0.005"))
        cache = {}
        for kind, seed, method, agg, eta in configs:
            cache[(kind, seed, method, agg, eta)] = _series(kind, seed, method, agg, eta, y_pool)
            if cache[(kind, seed, method, agg, eta)]["source"] != "observed":
                notes.append(f"missing roster {kind} {seed} {method} {agg} {eta}")
    except Exception as exc:
        payload = {"ok": False, "error": str(exc), "notes": notes}
        (OUT / "summary").mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"status": "missing", "detail": str(exc)}]).to_csv(OUT / "summary" / "legacy_checks.csv", index=False)
        (OUT / "summary" / "legacy_checks.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    summary_rows = []
    rng = np.random.default_rng(derive("paperA_legacy_placebo_v1"))
    for eta in ("0.00125", "0.0025"):
        seed_gaps_dm = []
        seed_gaps_j = []
        future_gaps = []
        for seed in SMALL_SEEDS:
            base = cache[("smallcnn", seed, "L1", "cwmed", eta)]
            if base["source"] != "observed":
                continue
            groups_by_block = _block_groups(base["z"])
            dm_group = {g: [] for g in range(5)}
            j_group = {g: [] for g in range(5)}
            for block in groups_by_block:
                for gi, pair in enumerate(block):
                    for rnd in pair:
                        a_m_t = cache[("smallcnn", seed, "Lt", "cwmed", eta)]["test"][rnd]
                        a_m_1 = cache[("smallcnn", seed, "L1", "cwmed", eta)]["test"][rnd]
                        a_u_t = cache[("smallcnn", seed, "Lt", "umean", eta)]["test"][rnd]
                        a_u_1 = cache[("smallcnn", seed, "L1", "umean", eta)]["test"][rnd]
                        if None in (a_m_t, a_m_1, a_u_t, a_u_1):
                            continue
                        dm = (float(a_m_t) - float(a_m_1)) * 100.0
                        du = (float(a_u_t) - float(a_u_1)) * 100.0
                        dm_group[gi].append(dm)
                        j_group[gi].append(dm - du)
            if not dm_group[0] or not dm_group[4]:
                notes.append(f"incomplete groups seed {seed} eta {eta}")
                continue
            seed_gaps_dm.append(float(np.mean(dm_group[4]) - np.mean(dm_group[0])))
            seed_gaps_j.append(float(np.mean(j_group[4]) - np.mean(j_group[0])))
            z_future = {}
            for rnd in EVALS:
                if rnd <= 490 and (rnd + 1) in base["z"]:
                    z_future[rnd] = base["z"][rnd + 1]
            if len(z_future) == len(EVALS):
                fut_dm = {g: [] for g in range(5)}
                for block in _block_groups(z_future):
                    for gi, pair in enumerate(block):
                        for rnd in pair:
                            a_m_t = cache[("smallcnn", seed, "Lt", "cwmed", eta)]["test"][rnd]
                            a_m_1 = cache[("smallcnn", seed, "L1", "cwmed", eta)]["test"][rnd]
                            if None in (a_m_t, a_m_1):
                                continue
                            fut_dm[gi].append((float(a_m_t) - float(a_m_1)) * 100.0)
                if fut_dm[0] and fut_dm[4]:
                    future_gaps.append(float(np.mean(fut_dm[4]) - np.mean(fut_dm[0])))

        placebo = []
        if seed_gaps_j:
            for _rep in range(1000):
                rep_gaps = []
                for seed in SMALL_SEEDS:
                    base = cache[("smallcnn", seed, "L1", "cwmed", eta)]
                    if base["source"] != "observed":
                        continue
                    z_eval = {}
                    for block_start in (110, 210, 310, 410):
                        rounds = list(range(block_start, block_start + 100, 10))
                        values = [base["z"][rnd] for rnd in rounds]
                        order = rng.permutation(len(rounds))
                        for rnd, idx in zip(rounds, order):
                            z_eval[rnd] = values[int(idx)]
                    j_group = {g: [] for g in range(5)}
                    for block in _block_groups(z_eval):
                        for gi, pair in enumerate(block):
                            for rnd in pair:
                                a_m_t = cache[("smallcnn", seed, "Lt", "cwmed", eta)]["test"][rnd]
                                a_m_1 = cache[("smallcnn", seed, "L1", "cwmed", eta)]["test"][rnd]
                                a_u_t = cache[("smallcnn", seed, "Lt", "umean", eta)]["test"][rnd]
                                a_u_1 = cache[("smallcnn", seed, "L1", "umean", eta)]["test"][rnd]
                                if None in (a_m_t, a_m_1, a_u_t, a_u_1):
                                    continue
                                dm = (float(a_m_t) - float(a_m_1)) * 100.0
                                du = (float(a_u_t) - float(a_u_1)) * 100.0
                                j_group[gi].append(dm - du)
                    if j_group[0] and j_group[4]:
                        rep_gaps.append(float(np.mean(j_group[4]) - np.mean(j_group[0])))
                if rep_gaps:
                    placebo.append(float(np.mean(rep_gaps)))
        summary_rows.append({
            "eta": eta,
            "n_seed_dm": len(seed_gaps_dm),
            "dm_q5_q1_mean": None if not seed_gaps_dm else float(np.mean(seed_gaps_dm)),
            "j_q5_q1_mean": None if not seed_gaps_j else float(np.mean(seed_gaps_j)),
            "future_dm_q5_q1_mean": None if not future_gaps else float(np.mean(future_gaps)),
            "placebo_j_p025": None if not placebo else float(np.quantile(placebo, 0.025)),
            "placebo_j_p50": None if not placebo else float(np.quantile(placebo, 0.50)),
            "placebo_j_p975": None if not placebo else float(np.quantile(placebo, 0.975)),
            "label": "exploratory",
        })

    summary_rows.extend(_regressions(cache, y_pool, notes))
    (OUT / "summary").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(OUT / "summary" / "legacy_checks.csv", index=False)
    payload = {"ok": True, "notes": notes, "rows": summary_rows, "label": "exploratory"}
    (OUT / "summary" / "legacy_checks.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload

if __name__ == "__main__":
    print(run_legacy())
