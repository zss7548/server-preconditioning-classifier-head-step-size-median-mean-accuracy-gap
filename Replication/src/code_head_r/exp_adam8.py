import json
import math

import numpy as np
import pandas as pd
import torch

import train as train_mod
from data import OUT, ROOT, load_config, prepare_pack
from derive import derive
from exp_adagrad import EPS, TAU
from exp_c import _install_sampler
from exp_j10 import _alpha
from exp_mom import _budget, _run_path, _state
from model import create_initialized_model, flatten_params, load_params
from server import configure_runtime, fedadam_step
from train import evaluate, get_device, l2, local_train, one_round, require_determinism

OLD = (2026, 2027, 2028)
NEW = (2029, 2030, 2031, 2032, 2033)
ALL = OLD + NEW
REUSE_V0 = (2029, 2030)
T_CRIT_7 = 2.3646242515923506

def _complete(path):
    if not path.exists():
        return False
    frame = pd.read_parquet(path)
    if set(int(r) for r in frame["round"]) != set(range(301, 401)):
        return False
    hit = frame.loc[frame["round"] == 400, "test_acc"]
    return len(hit) == 1 and pd.notna(hit.iloc[0])

def _permute(vec, round_idx, seed):
    rng = np.random.default_rng(derive("j10_perm", int(round_idx), int(seed)))
    order = rng.permutation(vec.shape[0])
    perm = torch.as_tensor(order, device=vec.device)
    return vec[perm]

def _inject_round(model, pack, cfg, state, round_idx, step, store, cap, budget, seed, permute):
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
        raw.append((n_j, delta, -(m / (1.0 - b1 ** k))))
    n_total = float(sum(item[0] for item in raw))
    clipped = []
    for n_j, delta, e in raw:
        alpha = _alpha(delta, e, cap)
        clipped.append((n_j / n_total, delta, e * alpha))
    acc = torch.zeros_like(state.theta)
    clean = torch.zeros_like(state.theta)
    for weight, delta, e in clipped:
        acc = acc + weight * e
        clean = clean + weight * delta
    n2 = float(torch.dot(acc, acc))
    scale = 1.0
    if n2 > budget:
        scale = math.sqrt(budget / n2)
        n2 = budget
    injection = scale * acc
    if permute:
        injection = _permute(injection, round_idx, seed)
    g = clean + injection
    eff, theta_before = step(state, g)
    err = abs(l2(eff) - l2(state.theta - theta_before))
    if not err < 1e-6:
        raise AssertionError(f"A2 failed at round {round_idx}: err={err}")
    load_params(model, state.theta)
    return l2(eff)

def _loop(seed, branch, dest, snap, cfg, pack, device, model, cap, budget, log):
    path = _run_path(dest, seed, branch)
    if _complete(path):
        log(f"seed {seed} {branch} already complete")
        return
    if path.exists():
        path.unlink()
    _install_sampler(seed)
    train_mod.fedadam_step = fedadam_step
    state = _state(snap, cfg, device)
    load_params(model, state.theta)
    store = {}
    rows = []
    log(f"seed {seed} {branch}")
    for round_idx in range(301, 401):
        if branch == "V0":
            state.tau = TAU
            stats = one_round(model, pack, cfg, state, round_idx, keep_delta=False)
            norm_eff = float(stats["eff_step_norm"])
        elif branch == "S_down":
            state.tau = TAU * 0.55
            stats = one_round(model, pack, cfg, state, round_idx, keep_delta=False)
            norm_eff = float(stats["eff_step_norm"])
        elif branch in ("J10", "J10_perm"):
            state.tau = TAU
            norm_eff = _inject_round(
                model, pack, cfg, state, round_idx, fedadam_step, store, cap, budget, seed, branch == "J10_perm"
            )
        else:
            raise RuntimeError(branch)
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
                "norm_eff": norm_eff,
                "test_acc": np.nan if test_acc is None else float(test_acc),
            }
        )
        if round_idx % 20 == 0:
            shown = "" if test_acc is None else f" test={test_acc:.4f}"
            log(f"seed {seed} {branch} round {round_idx} loss={probe_loss:.4f}{shown}")
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)

def _acc(frame):
    hit = frame.loc[frame["round"] == 400, "test_acc"]
    if len(hit) != 1 or pd.isna(hit.iloc[0]):
        raise RuntimeError("missing acc@400")
    return float(hit.iloc[0])

def _separated(delta):
    same = all(d > 0 for d in delta) or all(d < 0 for d in delta)
    std = float(np.std(delta, ddof=1))
    mean = float(np.mean(delta))
    return bool(same and abs(mean) > std), mean, std

def _report(dest, log):
    rows = []
    diff = []
    for seed in ALL:
        v0 = _acc(pd.read_parquet(_run_path(dest, seed, "V0")))
        j10 = _acc(pd.read_parquet(_run_path(dest, seed, "J10")))
        down = _acc(pd.read_parquet(_run_path(dest, seed, "S_down")))
        perm = _acc(pd.read_parquet(_run_path(dest, seed, "J10_perm")))
        gain_j = (j10 - v0) * 100.0
        gain_s = (down - v0) * 100.0
        gain_p = (perm - v0) * 100.0
        d = gain_s - gain_j
        diff.append(d)
        rows.append(
            {
                "seed": int(seed),
                "gain_j10": gain_j,
                "gain_sdown": gain_s,
                "gain_perm": gain_p,
                "sdown_minus_j10": d,
            }
        )
    mean = float(np.mean(diff))
    std = float(np.std(diff, ddof=1))
    t_stat = abs(mean) / (std / math.sqrt(len(diff)))
    half = T_CRIT_7 * std / math.sqrt(len(diff))
    sep_s, mean_s, std_s = _separated([r["gain_perm"] - r["gain_sdown"] for r in rows])
    sep_j, mean_j, std_j = _separated([r["gain_perm"] - r["gain_j10"] for r in rows])
    if abs(mean) <= 1.0:
        call = "noise"
    elif mean < 0 and t_stat > 2.4 and abs(mean) - half > 0:
        call = "structure"
    else:
        call = "unresolved"
    if (not sep_s) and sep_j and mean_j < 0:
        perm_call = "alignment"
    elif (not sep_j) and sep_s and mean_s > 0:
        perm_call = "magnitude"
    else:
        perm_call = "unlabeled"
    payload = {
        "per_seed": rows,
        "diff_pp": diff,
        "diff_mean": mean,
        "diff_std": std,
        "t": t_stat,
        "ci95": [mean - half, mean + half],
        "call": call,
        "perm_minus_sdown_mean": mean_s,
        "perm_minus_sdown_std": std_s,
        "perm_minus_sdown_separated": sep_s,
        "perm_minus_j10_mean": mean_j,
        "perm_minus_j10_std": std_j,
        "perm_minus_j10_separated": sep_j,
        "perm_call": perm_call,
    }
    log(f"diff mean {mean:.3f} sd {std:.3f} t {t_stat:.3f} call {call} perm {perm_call}")
    (dest / "adam8_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload

def _copy(src, dst):
    if not dst.exists():
        dst.write_bytes(src.read_bytes())

def main():
    configure_runtime()
    require_determinism()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "Adam 加种子与置换（2026-11-25T22:42:59+08:00" not in readme:
        raise SystemExit("preregistration missing")
    cfg = load_config()
    if abs(float(cfg["server"]["eps"]) - EPS) > 0 or abs(float(cfg["server"]["tau"]) - TAU) > 0:
        raise SystemExit("yaml eps or tau is not the exp1 value")
    pack, _split = prepare_pack(cfg)
    device = get_device()
    model = create_initialized_model(device)
    dest = OUT / "adam8"
    runs = dest / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    cap, budget = _budget(OUT / "clients.parquet")

    def log(msg):
        print(msg, flush=True)
        with (ROOT / "out" / "adam8.log").open("a", encoding="utf-8") as handle:
            handle.write(msg + "\n")

    log(f"C={cap:.6g} B2={budget:.6g}")
    snap = OUT / "fork" / "snapshot.pt"
    for seed in OLD:
        _copy(OUT / "j10" / "runs" / f"V0_seed{seed}.parquet", runs / f"V0_seed{seed}.parquet")
        _copy(OUT / "j10" / "runs" / f"J10_tta_seed{seed}.parquet", runs / f"J10_seed{seed}.parquet")
        _copy(OUT / "sdown" / "runs" / f"S_down_seed{seed}.parquet", runs / f"S_down_seed{seed}.parquet")
    for seed in REUSE_V0:
        _copy(OUT / "sweep" / "runs" / f"V0_seed{seed}.parquet", runs / f"V0_seed{seed}.parquet")
    for seed in NEW:
        if seed not in REUSE_V0:
            _loop(seed, "V0", dest, snap, cfg, pack, device, model, cap, budget, log)
        _loop(seed, "J10", dest, snap, cfg, pack, device, model, cap, budget, log)
        _loop(seed, "S_down", dest, snap, cfg, pack, device, model, cap, budget, log)
    for seed in ALL:
        _loop(seed, "J10_perm", dest, snap, cfg, pack, device, model, cap, budget, log)
    print(json.dumps(_report(dest, log), indent=2), flush=True)

if __name__ == "__main__":
    main()
