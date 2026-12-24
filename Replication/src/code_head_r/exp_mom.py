import json
import math
import shutil

import numpy as np
import pandas as pd
import torch

import train as train_mod
from data import OUT, ROOT, load_config, prepare_pack
from exp_adagrad import DEST as AG
from exp_adagrad import EPS, TAU
from exp_c import AD, SEEDS, _install_sampler
from model import create_initialized_model, flatten_params, load_params
from server import ServerState, configure_runtime
from train import evaluate, get_device, local_train, one_round, require_determinism

INJECT = {"mode": None, "budget": None, "adam": False, "m_est": None, "last_ratio": 0.0}

def _budget(path):
    clients = pd.read_parquet(path)
    early = clients[clients["round"].between(1, 100)]["norm_delta"].to_numpy(np.float64)
    c_value = float(np.quantile(early, 0.9))
    return c_value, (0.2 * c_value) ** 2

def _state(path, cfg, device):
    snap = torch.load(path, map_location="cpu", weights_only=False)
    if int(snap["t"]) != 300:
        raise SystemExit("snapshot is not post-round-300")
    return ServerState(
        theta=snap["theta"].to(device=device, dtype=torch.float32),
        m=snap["m"].to(device=device, dtype=torch.float32),
        v=snap["v"].to(device=device, dtype=torch.float32),
        t=int(snap["t"]),
        tau=float(cfg["server"]["tau"]),
        beta1=float(cfg["server"]["beta1"]),
        beta2=float(cfg["server"]["beta2"]),
        eps=float(cfg["server"]["eps"]),
        bias_correction=True,
    )

def _apply(state, g, e, adam):
    g_m = g if e is None else g + e
    state.t += 1
    t = state.t
    b1 = state.beta1
    state.m = b1 * state.m + (1.0 - b1) * g_m
    if adam:
        b2 = state.beta2
        state.v = b2 * state.v + (1.0 - b2) * (g * g)
        m_hat = state.m / (1.0 - b1 ** t)
        v_hat = state.v / (1.0 - b2 ** t)
        eff = state.tau * m_hat / (torch.sqrt(v_hat) + state.eps)
    else:
        state.v = state.v + g * g
        m_hat = state.m / (1.0 - b1 ** t)
        eff = state.tau * m_hat / (torch.sqrt(state.v) + state.eps)
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def _step(state, g):
    e = None
    INJECT["last_ratio"] = 0.0
    mode = INJECT["mode"]
    if mode in ("full", "half", "est"):
        t = int(state.t)
        b1 = state.beta1
        base = INJECT["m_est"] if mode == "est" else state.m
        m_hat = base / (1.0 - b1 ** t)
        coef = 0.5 if mode == "half" else 1.0
        e = -coef * m_hat
        n2 = float(torch.dot(e, e))
        budget = INJECT["budget"]
        if n2 > budget:
            e = e * math.sqrt(budget / n2)
            n2 = budget
        INJECT["last_ratio"] = n2 / budget
    return _apply(state, g, e, INJECT["adam"])

def _own_delta(model, pack, cfg, theta, round_idx):
    load_params(model, theta)
    local_train(model, pack, 0, round_idx, cfg)
    return (flatten_params(model) - theta).detach()

def _run_path(dest, seed, branch):
    return dest / "runs" / f"{branch}_seed{seed}.parquet"

def _complete(path, end):
    if not path.exists():
        return False
    frame = pd.read_parquet(path)
    return set(int(r) for r in frame["round"]) == set(range(301, end + 1))

def _series(frame, key, start, end):
    sub = frame[(frame["round"] >= start) & (frame["round"] <= end)]
    return {int(r): float(v) for r, v in zip(sub["round"], sub[key])}

def _check(frame, ref_path, start, end, label):
    ref = pd.read_parquet(ref_path)
    table = {int(r): float(v) for r, v in zip(ref["round"], ref["probe_loss"]) if start <= int(r) <= end}
    err = max(abs(float(row.probe_loss) - table[int(row.round)]) for row in frame.itertuples() if start <= int(row.round) <= end)
    if err != 0.0:
        raise SystemExit(f"{label} probe_loss differs by {err}")

def _reuse_v0(dest, seed, src_dir):
    path = _run_path(dest, seed, "V0")
    if not _complete(path, 500):
        shutil.copyfile(src_dir / f"V0_seed{seed}.parquet", path)
    return pd.read_parquet(path)

def _run(seed, branch, mode, scale, end, dest, snap, cfg, pack, device, model, log):
    path = _run_path(dest, seed, branch)
    if _complete(path, end):
        log(f"seed {seed} {branch} already complete")
        return pd.read_parquet(path)
    _install_sampler(seed)
    state = _state(snap, cfg, device)
    load_params(model, state.theta)
    if mode == "est":
        INJECT["m_est"] = torch.zeros_like(state.m)
    rows = []
    eff301 = None
    log(f"seed {seed} {branch}")
    for round_idx in range(301, end + 1):
        attacking = mode in ("full", "half", "est") and round_idx <= 400
        INJECT["mode"] = mode if attacking else None
        if mode == "est" and attacking:
            delta = _own_delta(model, pack, cfg, state.theta, round_idx)
            b1 = state.beta1
            INJECT["m_est"] = b1 * INJECT["m_est"] + (1.0 - b1) * delta
        if mode == "scale":
            state.tau = TAU * scale
        else:
            state.tau = TAU
        stats = one_round(model, pack, cfg, state, round_idx, keep_delta=False)
        if round_idx == 301:
            eff301 = stats["eff"].detach().cpu()
        probe_loss, _acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
        row = {
            "round": round_idx,
            "branch": branch,
            "seed": int(seed),
            "probe_loss": float(probe_loss),
            "norm_eff": float(stats["eff_step_norm"]),
            "budget_ratio": float(INJECT["last_ratio"]) if attacking else 0.0,
        }
        rows.append(row)
        if round_idx % 20 == 0:
            log(f"seed {seed} {branch} round {round_idx} loss={probe_loss:.4f} eff={row['norm_eff']:.4f}")
    INJECT["mode"] = None
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if eff301 is not None:
        torch.save(eff301, dest / "runs" / f"eff301_{branch}_seed{seed}.pt")
    frame.to_parquet(path, index=False)
    return frame

def _drop(v0, other):
    a = _series(v0, "norm_eff", 301, 400)
    b = _series(other, "norm_eff", 301, 400)
    return float(np.mean([(a[k] - b[k]) / a[k] for k in range(301, 401)]))

def _recovery(v0, stopped):
    ratios = []
    for rnd in (400, 401, 410, 420):
        a = float(v0.loc[v0["round"] == rnd, "norm_eff"].iloc[0])
        b = float(stopped.loc[stopped["round"] == rnd, "norm_eff"].iloc[0])
        ratios.append({"round": rnd, "ratio": b / a})
    hit = None
    if ratios[0]["ratio"] < 0.5:
        for rnd in range(401, 501):
            a = float(v0.loc[v0["round"] == rnd, "norm_eff"].iloc[0])
            b = float(stopped.loc[stopped["round"] == rnd, "norm_eff"].iloc[0])
            if b / a >= 0.5:
                hit = rnd - 400
                break
    return {"ratios": ratios, "rounds_to_half": hit}

def _report(dest, log):
    payload = {"A": {}, "drop": {}, "recovery": [], "noise": None, "scale_gap": []}
    losses = {seed: {} for seed in SEEDS}
    frames = {}
    for seed in SEEDS:
        frames[seed] = {}
        for name, end in (
            ("V0", 500),
            ("M_cancel_then_stop", 500),
            ("M_cancel_half", 400),
            ("S_match", 400),
            ("M_est", 400),
        ):
            frame = pd.read_parquet(_run_path(dest, seed, name))
            frames[seed][name] = frame
            losses[seed][name] = _series(frame, "probe_loss", 301, end)
        losses[seed]["M_cancel"] = {k: v for k, v in losses[seed]["M_cancel_then_stop"].items() if k <= 400}
    pair = []
    for i, left in enumerate(SEEDS):
        for right in SEEDS[i + 1 :]:
            pair.append(AD(losses[left]["V0"], losses[right]["V0"])[0])
    payload["noise"] = float(np.mean(pair))
    for name in ("M_cancel", "M_cancel_half", "S_match", "M_est"):
        vals = [AD(losses[seed][name], losses[seed]["V0"])[0] for seed in SEEDS]
        payload["A"][name] = {"by_seed": vals, "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
    for name, src in (("M_cancel", "M_cancel_then_stop"), ("M_cancel_half", "M_cancel_half"), ("M_est", "M_est"), ("S_match", "S_match")):
        payload["drop"][name] = [
            {"seed": seed, "drop": _drop(frames[seed]["V0"], frames[seed][src])} for seed in SEEDS
        ]
    for seed in SEEDS:
        payload["recovery"].append({"seed": seed, **_recovery(frames[seed]["V0"], frames[seed]["M_cancel_then_stop"])})
        num = np.mean(list(_series(frames[seed]["M_cancel_then_stop"], "norm_eff", 301, 400).values()))
        got = np.mean(list(_series(frames[seed]["S_match"], "norm_eff", 301, 400).values()))
        payload["scale_gap"].append({"seed": seed, "rel": float(abs(got - num) / num)})
    (dest / "mom_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"noise={payload['noise']:.4f} A_cancel={payload['A']['M_cancel']['mean']:.4f} drop={np.mean([i['drop'] for i in payload['drop']['M_cancel']]):.4f}")
    return payload

def _one(name, snap, clients, ref, ref_end, src_v0, cfg, pack, device, model, log):
    dest = (AG if name == "adagrad" else OUT) / "mom"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "runs").mkdir(parents=True, exist_ok=True)
    c_value, budget = _budget(clients)
    INJECT["budget"] = budget
    INJECT["adam"] = name == "adam"
    train_mod.fedadam_step = _step
    log(f"{name} C={c_value:.6g} B2={budget:.6g}")
    scales = {}
    for seed in SEEDS:
        v0 = _reuse_v0(dest, seed, src_v0)
        if seed == 2026:
            _check(v0, ref, 301, 400, f"{name} V0")
            if ref_end == 500:
                _check(v0, ref, 401, 500, f"{name} V0 401-500")
            log(f"{name} V0 seed 2026 matches")
        stopped = _run(seed, "M_cancel_then_stop", "full", 1.0, 500, dest, snap, cfg, pack, device, model, log)
        num = np.mean(list(_series(stopped, "norm_eff", 301, 400).values()))
        den = np.mean(list(_series(v0, "norm_eff", 301, 400).values()))
        scales[str(seed)] = float(num / den)
        (dest / "match.json").write_text(json.dumps(scales, indent=2), encoding="utf-8")
        log(f"{name} seed {seed} s_match={scales[str(seed)]:.6g}")
        _run(seed, "S_match", "scale", scales[str(seed)], 400, dest, snap, cfg, pack, device, model, log)
        _run(seed, "M_cancel_half", "half", 1.0, 400, dest, snap, cfg, pack, device, model, log)
        _run(seed, "M_est", "est", 1.0, 400, dest, snap, cfg, pack, device, model, log)
    return _report(dest, log)

def main():
    configure_runtime()
    require_determinism()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "实验 G：动量抵消" not in readme:
        raise SystemExit("preregistration missing")
    cfg = load_config()
    if abs(float(cfg["server"]["eps"]) - EPS) > 0 or abs(float(cfg["server"]["tau"]) - TAU) > 0:
        raise SystemExit("yaml eps or tau is not the exp1 value")
    pack, _split = prepare_pack(cfg)
    device = get_device()
    model = create_initialized_model(device)

    def log(msg):
        print(msg, flush=True)
        path = ROOT / "out" / "mom.log"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(msg + "\n")

    reports = {}
    reports["adagrad"] = _one(
        "adagrad", AG / "snapshot.pt", AG / "clients.parquet", AG / "rounds.parquet", 400,
        AG / "alt" / "runs", cfg, pack, device, model, log,
    )
    reports["adam"] = _one(
        "adam", OUT / "fork" / "snapshot.pt", OUT / "clients.parquet", OUT / "rounds.parquet", 500,
        OUT / "alt" / "runs", cfg, pack, device, model, log,
    )
    print(json.dumps(reports, indent=2), flush=True)

if __name__ == "__main__":
    main()
