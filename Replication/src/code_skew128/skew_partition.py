from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import pv_lib as pv
from derive import derive

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
VAL_SHA = "0f928b9c44e99f34c934f0fe073801e0e510b4b82f0cd68d86ff099ae0c5fc7a"
REFERENCE = {
    23101: {"nmin": 10, "nmax": 2372, "tv_s": 0.713756, "tv_m": 0.085242, "s": "9afb27c8a5be88d9", "m": "255ff364a9c22039"},
    23102: {"nmin": 10, "nmax": 2243, "tv_s": 0.701303, "tv_m": 0.097178, "s": "6def98858b8f04de", "m": "b1e4b89cc3b4f523"},
    23103: {"nmin": 10, "nmax": 1915, "tv_s": 0.706530, "tv_m": 0.085622, "s": "6962ffeb3d12f1cc", "m": "258c75f88624635a"},
    23104: {"nmin": 10, "nmax": 1780, "tv_s": 0.722702, "tv_m": 0.088668, "s": "55e18893ef412a0c", "m": "12321116da08915c"},
    23105: {"nmin": 10, "nmax": 2094, "tv_s": 0.704780, "tv_m": 0.095463, "s": "2b7a3a6ced0fb18f", "m": "f82b931e656ffb37"},
    23106: {"nmin": 10, "nmax": 1970, "tv_s": 0.714557, "tv_m": 0.083828, "s": "f921fd648da61c17", "m": "8098a25bdac581b9"},
    23107: {"nmin": 10, "nmax": 2193, "tv_s": 0.706002, "tv_m": 0.086864, "s": "14fdd61373078654", "m": "f6f946b81cd70ef4"},
    23108: {"nmin": 10, "nmax": 2239, "tv_s": 0.714859, "tv_m": 0.088178, "s": "bd2855074038504b", "m": "6ca62fa19264b8ac"},
}

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_pool():
    val_path = PROJECT / "out" / "preview" / "splits" / "val_idx.npy"
    digest = sha256_file(val_path)
    if digest != VAL_SHA:
        raise RuntimeError(f"val_idx sha256 mismatch: {digest}")
    val_idx = np.load(val_path).astype(np.int64)
    base = pv.load_base(include_test=False)
    y_all = base["y_numpy"]
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    pool_idx = np.flatnonzero(pool).astype(np.int64)
    if pool_idx.shape[0] != 45000:
        raise RuntimeError("pool size")
    y_pool = y_all[pool_idx]
    counts = np.bincount(y_pool, minlength=10)
    if not np.array_equal(counts, np.full(10, 4500)):
        raise RuntimeError(f"pool class counts {counts.tolist()}")
    return {
        "val_idx": val_idx,
        "pool_idx": pool_idx,
        "y_pool": y_pool,
        "y_all": y_all,
        "val_sha256": digest,
    }

def partition_digest(clients):
    digest = hashlib.sha256()
    for client in clients:
        arr = np.asarray(client, dtype=np.int64)
        digest.update(np.asarray([arr.shape[0], *arr.tolist()], dtype="<i8").tobytes())
    full = digest.hexdigest()
    return full, full[:16]

def client_tv(labels):
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=10).astype(np.float64)
    prop = counts / counts.sum()
    return float(0.5 * np.abs(prop - 0.1).sum())

def summarize_partition(clients, y_pool):
    rows = []
    tvs = []
    for cid, client in enumerate(clients):
        labels = y_pool[np.asarray(client, dtype=np.int64)]
        hist = np.bincount(labels, minlength=10).astype(int)
        tv = client_tv(labels)
        tvs.append(tv)
        ent = pv.label_entropy(labels)
        rows.append(
            {
                "cid": cid,
                "n": int(labels.shape[0]),
                "n_classes": int((hist > 0).sum()),
                "entropy": ent,
                "tv": tv,
                "hist": hist.tolist(),
            }
        )
    sizes = np.array([row["n"] for row in rows], dtype=np.int64)
    full, prefix = partition_digest(clients)
    return {
        "n_min": int(sizes.min()),
        "n_max": int(sizes.max()),
        "n_sum": int(sizes.sum()),
        "tv_mean": float(np.mean(tvs)),
        "digest": full,
        "digest16": prefix,
        "clients": rows,
    }

def build_sm(y_pool, full_seed):
    full_seed = int(full_seed)
    split_s, moved = pv.build_partition(y_pool, full_seed)
    sizes = np.array([len(item) for item in split_s], dtype=np.int64)
    rng = np.random.default_rng(derive("paperA_mix_v1", full_seed))
    split_m = np.split(rng.permutation(45000).astype(np.int64), sizes.cumsum()[:-1])
    split_m = [np.asarray(item, dtype=np.int64) for item in split_m]
    for clients in (split_s, split_m):
        if len(clients) != 100:
            raise RuntimeError("client count")
        if not np.array_equal(np.sort(np.concatenate(clients)), np.arange(45000)):
            raise RuntimeError("partition does not cover the pool")
        if not np.array_equal(np.array(list(map(len, clients))), sizes):
            raise RuntimeError("capacity mismatch")
    if int(sizes.min()) < 10 or int(sizes.sum()) != 45000:
        raise RuntimeError("capacity bounds")
    return split_s, split_m, sizes, int(moved)

def planned_clients(rounds=500):
    import train as train_mod
    import pv_lib as pv

    cfg = pv.make_cfg(0.00125, rounds)
    return {str(rnd): train_mod.sample_clients(rnd, cfg) for rnd in range(1, rounds + 1)}

def save_seed_partitions(out_dir, pool, full_seed, rounds=500):
    out_dir = Path(out_dir)
    dest = out_dir / "splits" / f"seed_{int(full_seed)}"
    dest.mkdir(parents=True, exist_ok=True)
    split_s, split_m, sizes, moved = build_sm(pool["y_pool"], full_seed)
    summary = {}
    for name, clients in (("S", split_s), ("M", split_m)):
        payload = {f"c{i}": np.asarray(clients[i], dtype=np.int64) for i in range(100)}
        payload["sizes"] = sizes
        path = dest / f"partition_{name}.npz"
        np.savez(path, **payload)
        info = summarize_partition(clients, pool["y_pool"])
        info["path"] = str(path)
        info["sha256"] = sha256_file(path)
        summary[name] = info
    if summary["S"]["tv_mean"] <= summary["M"]["tv_mean"]:
        raise RuntimeError(f"seed {full_seed} S is not more skewed than M")
    plan = planned_clients(rounds)
    (dest / "planned_clients.json").write_text(json.dumps(plan) + "\n", encoding="utf-8")
    steps = {}
    for name in ("S", "M"):
        clients = split_s if name == "S" else split_m
        steps[name] = {
            str(rnd): [int(pv.k_of(len(clients[cid]))) for cid in ids]
            for rnd, ids in ((int(k), v) for k, v in plan.items())
        }
    (dest / "planned_steps.json").write_text(json.dumps(steps) + "\n", encoding="utf-8")
    meta = {
        "full_seed": int(full_seed),
        "moved": moved,
        "sizes": sizes.tolist(),
        "S": {k: summary["S"][k] for k in ("n_min", "n_max", "n_sum", "tv_mean", "digest", "digest16", "sha256", "path")},
        "M": {k: summary["M"][k] for k in ("n_min", "n_max", "n_sum", "tv_mean", "digest", "digest16", "sha256", "path")},
    }
    (dest / "summary.json").write_text(json.dumps({"meta": meta, "S": summary["S"]["clients"], "M": summary["M"]["clients"]}, indent=2) + "\n", encoding="utf-8")
    return meta

def load_partition(out_dir, full_seed, partition):
    path = Path(out_dir) / "splits" / f"seed_{int(full_seed)}" / f"partition_{partition}.npz"
    if not path.exists():
        raise RuntimeError(f"missing partition {path}")
    blob = np.load(path)
    clients = [blob[f"c{i}"] for i in range(100)]
    return clients, path

def check_reference(meta):
    seed = int(meta["full_seed"])
    expect = REFERENCE.get(seed)
    if expect is None:
        return {"seed": seed, "checked": False, "reason": "no reference row"}
    bad = []
    if meta["S"]["n_min"] != expect["nmin"] or meta["S"]["n_max"] != expect["nmax"]:
        bad.append(f"capacity {meta['S']['n_min']}/{meta['S']['n_max']}")
    if abs(meta["S"]["tv_mean"] - expect["tv_s"]) > 5e-7:
        bad.append(f"tv_s {meta['S']['tv_mean']}")
    if abs(meta["M"]["tv_mean"] - expect["tv_m"]) > 5e-7:
        bad.append(f"tv_m {meta['M']['tv_mean']}")
    if meta["S"]["digest16"] != expect["s"]:
        bad.append(f"digest_s {meta['S']['digest16']}")
    if meta["M"]["digest16"] != expect["m"]:
        bad.append(f"digest_m {meta['M']['digest16']}")
    return {"seed": seed, "checked": True, "ok": not bad, "bad": bad, "meta": meta}
