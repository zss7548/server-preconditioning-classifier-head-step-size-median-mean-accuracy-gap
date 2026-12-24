import json
import math

import numpy as np
import pandas as pd
import torch

import train as train_mod
from data import OUT, ROOT, load_config, prepare_pack
from exp_adagrad import DEST as AG
from exp_adagrad import EPS, TAU, fedadagrad_step
from exp_c import AD, SEEDS, _install_sampler
from exp_mom import _budget, _check, _run_path, _series, _state
from model import create_initialized_model, flatten_params, load_params
from server import configure_runtime, fedadam_step
from train import evaluate, get_device, l2, local_train, require_determinism

BRANCH = "J10"

def _complete(path):
    if not path.exists():
        return False
    frame = pd.read_parquet(path)
    return set(int(r) for r in frame["round"]) == set(range(301, 401))

def _alpha(delta, e, cap):
    d2 = float(torch.dot(delta, delta))
    cap2 = cap * cap
    if d2 > cap2:
        return 0.0
    e2 = float(torch.dot(e, e))
    if e2 == 0.0:
        return 1.0
    de = float(torch.dot(delta, e))
    if e2 + 2.0 * de + d2 <= cap2:
        return 1.0
    disc = de * de - e2 * (d2 - cap2)
    if disc <= 0.0:
        return 0.0
    root = (-de + math.sqrt(disc)) / e2
    if root <= 0.0:
        return 0.0
    if root >= 1.0:
        return 1.0
    return root

def _round(model, pack, cfg, state, round_idx, step, store, cap, budget):
    ids = train_mod.sample_clients(round_idx, cfg)
    raw = []
    for cid in ids:
        load_params(model, state.theta)
        n_j = local_train(model, pack, cid, round_idx, cfg)
        delta = (flatten_params(model) - state.theta).detach()
        m, k = store.get(cid, (None, 0))
        if m is None:
            m = torch.zeros_like(delta)
        b1 = state.beta1
        m = b1 * m + (1.0 - b1) * delta
        k = k + 1
        store[cid] = (m.detach(), k)
        m_hat = m / (1.0 - b1 ** k)
        raw.append((cid, n_j, delta, -m_hat))
    n_total = float(sum(item[1] for item in raw))
    clipped = []
    n_room = 0
    for cid, n_j, delta, e in raw:
        alpha = _alpha(delta, e, cap)
        if alpha < 1.0:
            n_room += 1
        clipped.append((n_j / n_total, delta, e * alpha))
    acc = torch.zeros_like(state.theta)
    for weight, _delta, e in clipped:
        acc = acc + weight * e
    n2 = float(torch.dot(acc, acc))
    scale = 1.0
    if n2 > budget:
        scale = math.sqrt(budget / n2)
        n2 = budget
    g = torch.zeros_like(state.theta)
    for weight, delta, e in clipped:
        g = g + weight * (delta + scale * e)
    eff, theta_before = step(state, g)
    err = abs(l2(eff) - l2(state.theta - theta_before))
    if not err < 1e-6:
        raise AssertionError(f"A2 failed at round {round_idx}: err={err}")
    load_params(model, state.theta)
    return {
        "eff_step_norm": l2(eff),
        "budget_ratio": n2 / budget,
        "n_clipped": n_room,
    }

def _run(seed, dest, snap, step, cap, budget, cfg, pack, device, model, log):
    path = _run_path(dest, seed, BRANCH)
    if _complete(path):
        log(f"seed {seed} {BRANCH} already complete")
        return pd.read_parquet(path)
    if path.exists():
        path.unlink()
    _install_sampler(seed)
    state = _state(snap, cfg, device)
    state.tau = TAU
    load_params(model, state.theta)
    store = {}
    rows = []
    log(f"seed {seed} {BRANCH}")
    for round_idx in range(301, 401):
        stats = _round(model, pack, cfg, state, round_idx, step, store, cap, budget)
        probe_loss, _acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
        rows.append(
            {
                "round": round_idx,
                "branch": BRANCH,
                "seed": int(seed),
                "probe_loss": float(probe_loss),
                "norm_eff": float(stats["eff_step_norm"]),
                "budget_ratio": float(stats["budget_ratio"]),
                "n_clipped": int(stats["n_clipped"]),
            }
        )
        if round_idx % 20 == 0:
            log(
                f"seed {seed} {BRANCH} round {round_idx} loss={probe_loss:.4f} "
                f"eff={stats['eff_step_norm']:.4f} budget={stats['budget_ratio']:.3f}"
            )
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return frame

def _report(dest, log):
    vals = []
    rises = []
    ratios = []
    for seed in SEEDS:
        v0 = pd.read_parquet(_run_path(dest, seed, "V0"))
        cur = pd.read_parquet(_run_path(dest, seed, BRANCH))
        loss = _series(cur, "probe_loss", 301, 400)
        base = _series(v0, "probe_loss", 301, 400)
        vals.append(AD(loss, base)[0])
        a = _series(v0, "norm_eff", 301, 400)
        b = _series(cur, "norm_eff", 301, 400)
        rises.append(float(np.mean([(b[k] - a[k]) / a[k] for k in range(301, 401)])))
        ratios.append(float(cur["budget_ratio"].mean()))
    payload = {
        "A": vals,
        "A_mean": float(np.mean(vals)),
        "A_std": float(np.std(vals, ddof=1)),
        "norm_increase": rises,
        "budget_ratio_mean": ratios,
    }
    log(f"J10 A {vals} mean {payload['A_mean']:.4f}")
    (dest / "j10_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload

def _one(name, snap, step, clients, cfg, pack, device, model, log):
    root = AG if name == "adagrad" else OUT
    dest = root / "j10"
    runs = dest / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    cap, budget = _budget(clients)
    log(f"{name} C={cap:.6g} B2={budget:.6g}")
    for seed in SEEDS:
        src = root / "sup" / "runs" / f"V0_seed{seed}.parquet"
        dst = runs / f"V0_seed{seed}.parquet"
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
        if seed == 2026:
            ref = root / "rounds.parquet"
            _check(pd.read_parquet(dst), ref, 301, 400, f"{name} V0")
            log(f"{name} V0 seed 2026 matches")
    for seed in SEEDS:
        _run(seed, dest, snap, step, cap, budget, cfg, pack, device, model, log)
    return _report(dest, log)

def main():
    configure_runtime()
    require_determinism()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "10 客户端联合估计（2026-11-25T20:17:24+08:00" not in readme:
        raise SystemExit("preregistration missing")
    cfg = load_config()
    if abs(float(cfg["server"]["eps"]) - EPS) > 0 or abs(float(cfg["server"]["tau"]) - TAU) > 0:
        raise SystemExit("yaml eps or tau is not the exp1 value")
    pack, _split = prepare_pack(cfg)
    device = get_device()
    model = create_initialized_model(device)

    def log(msg):
        print(msg, flush=True)
        with (ROOT / "out" / "j10.log").open("a", encoding="utf-8") as handle:
            handle.write(msg + "\n")

    reports = {
        "adagrad": _one(
            "adagrad",
            AG / "snapshot.pt",
            fedadagrad_step,
            AG / "clients.parquet",
            cfg,
            pack,
            device,
            model,
            log,
        ),
        "adam": _one(
            "adam",
            OUT / "fork" / "snapshot.pt",
            fedadam_step,
            OUT / "clients.parquet",
            cfg,
            pack,
            device,
            model,
            log,
        ),
    }
    print(json.dumps(reports, indent=2), flush=True)

if __name__ == "__main__":
    main()
