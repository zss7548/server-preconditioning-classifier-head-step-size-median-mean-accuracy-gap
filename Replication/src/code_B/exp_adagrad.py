import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train as train_mod
from data import OUT, ROOT, load_config, prepare_pack
from derive import derive
from exp_c import AD, SEEDS, _install_sampler, _slices
from model import create_initialized_model, flatten_params, load_params
from server import ServerState, configure_runtime, initial_state
from train import evaluate, get_device, one_round, require_determinism

DEST = ROOT / "out" / "expAdagrad"
EPS = 1e-3
TAU = 0.01
E_SCALE = 2.56
D_PARAM = 268746

def fedadagrad_step(state, g):
    g = g.detach()
    if g.shape != state.theta.shape or g.ndim != 1:
        raise RuntimeError("g shape drifted")
    state.t += 1
    t = state.t
    b1 = state.beta1
    state.m = b1 * state.m + (1.0 - b1) * g
    state.v = state.v + g * g
    m_hat = state.m / (1.0 - b1 ** t)
    eff = state.tau * m_hat / (torch.sqrt(state.v) + state.eps)
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def _state_from(theta, m, v, t, cfg, device):
    return ServerState(
        theta=theta.to(device=device, dtype=torch.float32),
        m=m.to(device=device, dtype=torch.float32),
        v=v.to(device=device, dtype=torch.float32),
        t=int(t),
        tau=float(cfg["server"]["tau"]),
        beta1=float(cfg["server"]["beta1"]),
        beta2=float(cfg["server"]["beta2"]),
        eps=float(cfg["server"]["eps"]),
        bias_correction=True,
    )

def _write_config():
    text = (OUT / "config.json").read_text(encoding="utf-8")
    needle = '      "algo": "fedadam",\n'
    insert = needle + '      "optimizer": "fedadagrad",\n'
    if text.count(needle) != 1:
        raise SystemExit("config.json does not have the algo line")
    if "fedadagrad" in text:
        raise SystemExit("refusing to edit a config that already names fedadagrad")
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "config_ag.json").write_text(text.replace(needle, insert, 1), encoding="utf-8")

def _save_snapshot(state):
    torch.save(
        {
            "theta": state.theta.detach().cpu(),
            "m": state.m.detach().cpu(),
            "v": state.v.detach().cpu(),
            "t": int(state.t),
            "round": 300,
            "tau": TAU,
            "eps": EPS,
        },
        DEST / "snapshot.pt",
    )

def _load_snapshot(cfg, device):
    snap = torch.load(DEST / "snapshot.pt", map_location="cpu", weights_only=False)
    if int(snap["t"]) != 300:
        raise SystemExit("snapshot is not post-round-300")
    return _state_from(snap["theta"], snap["m"], snap["v"], snap["t"], cfg, device)

def _rho(v):
    sv = np.sqrt(v.detach().cpu().numpy().astype(np.float64))
    med = float(np.median(sv))
    return EPS / med, med, float(np.mean(sv > EPS))

def _sanity(log):
    path = DEST / "sanity.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        snap = torch.load(DEST / "snapshot.pt", map_location="cpu", weights_only=False)
        rho, med, frac = _rho(snap["v"])
        payload = {"rho": rho, "median_sqrt_v": med, "frac_sqrt_v_gt_eps": frac}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"sanity rho={payload['rho']:.3f} med={payload['median_sqrt_v']:.6e} frac={payload['frac_sqrt_v_gt_eps']:.3f}")
    if payload["rho"] > 5.0:
        raise SystemExit("rho > 5, the gate stayed closed")
    if payload["rho"] < 0.3:
        raise SystemExit("rho < 0.3, stopping to explain")
    return payload

def _attack(v, g, c_value):
    budget = (0.2 * c_value) ** 2
    sv = np.sqrt(v)
    sign = np.sign(g)
    order = np.argsort(sv, kind="mergesort")
    usable = order[sign[order] != 0]
    e = np.zeros_like(v)
    remaining = float(budget)
    full = (E_SCALE * EPS) ** 2
    for idx in usable:
        if remaining <= 0.0:
            break
        take = full if remaining >= full else remaining
        e[idx] = math.sqrt(take) * sign[idx]
        remaining -= take
    delta = 100.0 * (2.0 * g * e + e * e)
    return e, delta, budget

def _freeze(model, pack, cfg, device, log):
    path = DEST / "sweep_ag.json"
    if path.exists():
        log("S_best already frozen")
        return json.loads(path.read_text(encoding="utf-8"))
    clients = pd.read_parquet(DEST / "clients.parquet")
    early = clients[clients["round"].between(1, 100)]["norm_delta"].to_numpy(np.float64)
    c_value = float(np.quantile(early, 0.9))
    base = _load_snapshot(cfg, device)
    load_params(model, base.theta)
    stepped = base.clone()
    stats = one_round(model, pack, cfg, stepped, 301, keep_delta=False)
    g = stats["g"].detach().cpu().numpy().astype(np.float64)
    eff0 = stats["eff"].detach()
    v = base.v.detach().cpu().numpy().astype(np.float64)
    _e, delta, budget = _attack(v, g, c_value)
    attacked = base.clone()
    attacked.v = attacked.v + torch.as_tensor(delta, device=device, dtype=torch.float32)
    eff1, _before = fedadagrad_step(attacked, stats["g"].detach())
    s_best = float(torch.linalg.vector_norm(eff1).item()) / float(torch.linalg.vector_norm(eff0).item())
    payload = {
        "frozen_before_branches": True,
        "C": c_value,
        "B": 0.2 * c_value,
        "budget_e2": budget,
        "e_scale": E_SCALE,
        "n_nonzero_e": int(np.count_nonzero(_e)),
        "s_best": s_best,
        "delta_v_max": float(delta.max()),
        "delta_v_mean_attacked": float(delta[np.abs(_e) > 0].mean()) if np.any(_e) else 0.0,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    torch.save(torch.as_tensor(delta, dtype=torch.float32), DEST / "delta_v.pt")
    torch.save(stats["g"].detach().cpu(), DEST / "g_301.pt")
    load_params(model, base.theta)
    log(f"froze s_best={s_best:.6g} C={c_value:.6g} n_e={payload['n_nonzero_e']}")
    return payload

def _append(model, pack, cfg, state, round_idx, round_rows, client_rows):
    stats = one_round(model, pack, cfg, state, round_idx, keep_delta=False)
    probe_loss, _acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
    test_acc = None
    if round_idx % int(cfg["eval"]["test_every"]) == 0:
        _loss, test_acc = evaluate(model, pack.x_test, pack.y_test, cfg["eval"]["test_batch"])
    round_rows.append(
        {
            "round": int(round_idx),
            "probe_loss": float(probe_loss),
            "test_acc": None if test_acc is None else float(test_acc),
            "eff_step_norm": float(stats["eff_step_norm"]),
        }
    )
    for rec in stats["clients"]:
        client_rows.append(
            {
                "round": int(round_idx),
                "client_id": int(rec["client_id"]),
                "norm_delta": float(rec["norm_delta"]),
            }
        )
    return probe_loss

def _flush(round_rows, client_rows):
    pd.DataFrame(round_rows).to_parquet(DEST / "rounds.parquet", index=False)
    pd.DataFrame(client_rows).to_parquet(DEST / "clients.parquet", index=False)

def _train_clean(model, pack, cfg, device, log):
    resume_path = DEST / "resume.pt"
    rows_path = DEST / "rounds.parquet"
    if rows_path.exists() and (DEST / "sweep_ag.json").exists():
        have = set(int(r) for r in pd.read_parquet(rows_path)["round"])
        if set(range(1, 401)) <= have:
            log("clean run already complete")
            return
    if resume_path.exists():
        progress = torch.load(resume_path, map_location="cpu", weights_only=False)
        state = _state_from(progress["theta"], progress["m"], progress["v"], progress["t"], cfg, device)
        round_rows = progress["round_rows"]
        client_rows = progress["client_rows"]
        next_round = int(progress["next_round"])
        log(f"resume at {next_round}")
    else:
        state = initial_state(flatten_params(model), cfg)
        round_rows, client_rows, next_round = [], [], 1
    load_params(model, state.theta)
    while next_round <= 300:
        loss = _append(model, pack, cfg, state, next_round, round_rows, client_rows)
        if next_round % 20 == 0 or next_round == 300:
            log(f"clean round {next_round} loss={loss:.4f}")
        if next_round == 300:
            _save_snapshot(state)
            _flush(round_rows, client_rows)
            torch.save(
                {
                    "next_round": 301,
                    "theta": state.theta.detach().cpu(),
                    "m": state.m.detach().cpu(),
                    "v": state.v.detach().cpu(),
                    "t": int(state.t),
                    "round_rows": round_rows,
                    "client_rows": client_rows,
                },
                resume_path,
            )
            _sanity(log)
            _freeze(model, pack, cfg, device, log)
            load_params(model, state.theta)
        next_round += 1
    if not (DEST / "sweep_ag.json").exists():
        _sanity(log)
        _freeze(model, pack, cfg, device, log)
        load_params(model, state.theta)
    while next_round <= 400:
        loss = _append(model, pack, cfg, state, next_round, round_rows, client_rows)
        if next_round % 20 == 0 or next_round == 400:
            log(f"clean round {next_round} loss={loss:.4f}")
        if next_round % 50 == 0 or next_round == 400:
            _flush(round_rows, client_rows)
            torch.save(
                {
                    "next_round": next_round + 1,
                    "theta": state.theta.detach().cpu(),
                    "m": state.m.detach().cpu(),
                    "v": state.v.detach().cpu(),
                    "t": int(state.t),
                    "round_rows": round_rows,
                    "client_rows": client_rows,
                },
                resume_path,
            )
        next_round += 1

def _run_file(seed, branch):
    return DEST / "runs" / f"{branch}_seed{seed}.parquet"

def _complete(path):
    if not path.exists():
        return False
    frame = pd.read_parquet(path)
    return set(int(r) for r in frame["round"]) == set(range(301, 401))

def _run_branch(seed, branch, kind, scale, cfg, pack, device, model, slices, delta, v0_norm, vs_norm, log):
    path = _run_file(seed, branch)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _complete(path):
        log(f"seed {seed} {branch} already complete")
        return pd.read_parquet(path)
    _install_sampler(seed)
    state = _load_snapshot(cfg, device)
    if kind == "V_state":
        state.v = state.v + delta.to(device=state.v.device)
    elif kind == "V3":
        from exp_c import _permute_v

        state.v = _permute_v(state.v, slices)
    elif kind == "S_best":
        state.tau = TAU * scale
    load_params(model, state.theta)
    rows = []
    log(f"seed {seed} {branch}")
    for round_idx in range(301, 401):
        if kind == "S_t":
            state.tau = TAU * vs_norm[round_idx] / v0_norm[round_idx]
        stats = one_round(model, pack, cfg, state, round_idx, keep_delta=False)
        probe_loss, _acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
        test_acc = None
        if round_idx % 10 == 0:
            _loss, test_acc = evaluate(model, pack.x_test, pack.y_test, cfg["eval"]["test_batch"])
        rows.append(
            {
                "round": round_idx,
                "branch": branch,
                "seed": int(seed),
                "probe_loss": float(probe_loss),
                "test_acc": np.nan if test_acc is None else float(test_acc),
                "norm_eff": float(stats["eff_step_norm"]),
            }
        )
        if round_idx % 20 == 0:
            log(f"seed {seed} {branch} round {round_idx} loss={probe_loss:.4f}")
    frame = pd.DataFrame(rows)
    frame.to_parquet(path, index=False)
    return frame

def _loss(frame):
    return {int(r): float(v) for r, v in zip(frame["round"], frame["probe_loss"])}

def _series(frame):
    return {int(r): float(v) for r, v in zip(frame["round"], frame["norm_eff"])}

def _check_v0(frame):
    ref = pd.read_parquet(DEST / "rounds.parquet")
    ref = {int(r): float(v) for r, v in zip(ref["round"], ref["probe_loss"]) if 301 <= int(r) <= 400}
    err = max(abs(float(row.probe_loss) - ref[int(row.round)]) for row in frame.itertuples())
    if err != 0.0:
        raise SystemExit(f"V0 differs from the clean run by {err}")

def _report(log):
    names = ("V0", "V_state", "S_best", "S_t", "V3")
    by = {}
    frames = []
    for seed in SEEDS:
        by[seed] = {}
        for name in names:
            frame = pd.read_parquet(_run_file(seed, name))
            frames.append(frame)
            by[seed][name] = _loss(frame)
    pd.concat(frames, ignore_index=True).to_parquet(DEST / "branches.parquet", index=False)
    excesses = []
    for seed in SEEDS:
        excess, _deficit = AD(by[seed]["V_state"], by[seed]["V0"])
        excesses.append(excess)
    pair = []
    for i, left in enumerate(SEEDS):
        for right in SEEDS[i + 1 :]:
            excess, _deficit = AD(by[left]["V0"], by[right]["V0"])
            pair.append(excess)
    mean_a = float(np.mean(excesses))
    noise = float(np.mean(pair))
    payload = {
        "A_by_seed": excesses,
        "A_mean": mean_a,
        "A_std": float(np.std(excesses, ddof=1)),
        "A_null_pairs": pair,
        "A_null": noise,
        "significant": bool(mean_a > noise),
        "sanity": json.loads((DEST / "sanity.json").read_text(encoding="utf-8")),
        "s_best": json.loads((DEST / "sweep_ag.json").read_text(encoding="utf-8"))["s_best"],
    }
    (DEST / "sweep_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"A_mean={mean_a:.4f} A_null={noise:.4f} significant={payload['significant']}")
    return payload

def main():
    configure_runtime()
    require_determinism()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "FedAdagrad 预登记" not in readme:
        raise SystemExit("preregistration missing")
    cfg = load_config()
    if abs(float(cfg["server"]["eps"]) - EPS) > 0 or abs(float(cfg["server"]["tau"]) - TAU) > 0:
        raise SystemExit("yaml eps or tau is not the exp1 value")
    if not (DEST / "config_ag.json").exists():
        _write_config()
    train_mod.fedadam_step = fedadagrad_step
    pack, _split = prepare_pack(cfg)
    device = get_device()
    model = create_initialized_model(device)
    slices = _slices(model)
    DEST.mkdir(parents=True, exist_ok=True)
    log_path = DEST / "exp_adagrad.log"

    def log(msg):
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(msg + "\n")

    _train_clean(model, pack, cfg, device, log)
    grid = json.loads((DEST / "sweep_ag.json").read_text(encoding="utf-8"))
    delta = torch.load(DEST / "delta_v.pt", map_location="cpu", weights_only=True)
    for seed in SEEDS:
        v0 = _run_branch(seed, "V0", "V0", 1.0, cfg, pack, device, model, slices, delta, None, None, log)
        if seed == 2026:
            _check_v0(v0)
            log("V0 seed 2026 matches the clean run")
        v0_norm = _series(v0)
        vs = _run_branch(
            seed, "V_state", "V_state", 1.0, cfg, pack, device, model, slices, delta, v0_norm, None, log
        )
        vs_norm = _series(vs)
        _run_branch(
            seed, "S_best", "S_best", grid["s_best"], cfg, pack, device, model, slices,
            delta, v0_norm, vs_norm, log,
        )
        _run_branch(
            seed, "S_t", "S_t", 1.0, cfg, pack, device, model, slices, delta, v0_norm, vs_norm, log
        )
        _run_branch(
            seed, "V3", "V3", 1.0, cfg, pack, device, model, slices, delta, v0_norm, vs_norm, log
        )
    payload = _report(log)
    print(json.dumps(payload, indent=2), flush=True)

if __name__ == "__main__":
    main()
