import datetime
import importlib.util
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import train as train_mod
from data import OUT, ROOT, load_config, prepare_pack
from derive import derive
from model import create_initialized_model, flatten_params, load_params
from server import ServerState, configure_runtime, fedadam_step, initial_state
from train import evaluate, get_device, one_round, require_determinism

DEST = ROOT / "out" / "expC"
EXP1 = OUT
SEEDS = (2026, 2027, 2028)
EPS = 1e-4
TAU = 1e-3
BETA2 = 0.999
D_PARAM = 268746
CLEAN_END = 400

def _ad():
    path = ROOT / "analysis.py"
    spec = importlib.util.spec_from_file_location("_expc_analysis", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._ad

AD = _ad()

def client_seed(round_idx, base_seed):
    if int(base_seed) == 2026:
        return derive("client_sample", int(round_idx))
    return derive("client_sample", int(round_idx), int(base_seed))

def _install_sampler(base_seed):
    def sample(round_idx, cfg):
        n_clients = int(cfg["split"]["n_clients"])
        k = int(cfg["server"]["clients_per_round"])
        picked = np.random.default_rng(client_seed(round_idx, base_seed)).choice(
            n_clients, size=k, replace=False
        )
        ids = sorted(int(i) for i in picked)
        if len(ids) != k or len(set(ids)) != k:
            raise RuntimeError("client sample is not 10 unique ids")
        return ids

    train_mod.sample_clients = sample

def _cfg():
    cfg = load_config()
    cfg["server"]["eps"] = EPS
    cfg["server"]["tau"] = TAU
    if abs(cfg["server"]["tau"] / cfg["server"]["eps"] - 10.0) > 1e-9:
        raise SystemExit("tau/eps is not 10")
    frozen = json.loads((EXP1 / "config.json").read_text(encoding="utf-8"))["config"]
    for key, value in frozen["server"].items():
        if key in ("eps", "tau"):
            continue
        if cfg["server"][key] != value:
            raise SystemExit(f"server.{key} drifted")
    return cfg

def _write_config_file():
    text = (EXP1 / "config.json").read_text(encoding="utf-8")
    old_tau = '      "tau": 0.01,\n'
    old_eps = '      "eps": 0.001,\n'
    new_tau = '      "tau": 0.001,\n'
    new_eps = '      "eps": 0.0001,\n'
    if text.count(old_tau) != 1 or text.count(old_eps) != 1:
        raise SystemExit("config.json does not have the two expected lines")
    updated = text.replace(old_tau, new_tau, 1).replace(old_eps, new_eps, 1)
    if updated == text:
        raise SystemExit("config diff failed")
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "config_C.json").write_text(updated, encoding="utf-8")

def _state_from_tensors(theta, m, v, t, cfg, device):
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

def _save_snapshot(state, cfg):
    torch.save(
        {
            "theta": state.theta.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            "m": state.m.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            "v": state.v.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            "t": int(state.t),
            "round": 300,
            "tau": float(cfg["server"]["tau"]),
            "eps": float(cfg["server"]["eps"]),
        },
        DEST / "snapshot.pt",
    )

def _load_snapshot(cfg, device):
    snap = torch.load(DEST / "snapshot.pt", map_location="cpu", weights_only=False)
    if int(snap["t"]) != 300 or int(snap["round"]) != 300:
        raise SystemExit("snapshot is not post-round-300")
    if abs(float(snap["eps"]) - EPS) > 0 or abs(float(snap["tau"]) - TAU) > 0:
        raise SystemExit("snapshot eps/tau is not the C value")
    return _state_from_tensors(snap["theta"], snap["m"], snap["v"], snap["t"], cfg, device)

def _rows_path():
    return DEST / "rounds.parquet"

def _clients_path():
    return DEST / "clients.parquet"

def _append_round(model, pack, cfg, state, round_idx, round_rows, client_rows):
    stats = one_round(model, pack, cfg, state, round_idx, keep_delta=False)
    probe_loss, probe_acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
    test_acc = None
    if round_idx % int(cfg["eval"]["test_every"]) == 0:
        _loss, test_acc = evaluate(model, pack.x_test, pack.y_test, cfg["eval"]["test_batch"])
    round_rows.append(
        {
            "round": int(round_idx),
            "probe_loss": float(probe_loss),
            "probe_acc": float(probe_acc),
            "test_acc": None if test_acc is None else float(test_acc),
            "eff_step_norm": float(stats["eff_step_norm"]),
            "norm_g": float(stats["norm_g"]),
        }
    )
    for rec in stats["clients"]:
        client_rows.append(
            {
                "round": int(round_idx),
                "client_id": int(rec["client_id"]),
                "n_samples": int(rec["n_samples"]),
                "norm_delta": float(rec["norm_delta"]),
            }
        )
    return probe_loss, test_acc, stats

def _flush_tables(round_rows, client_rows):
    pd.DataFrame(round_rows).to_parquet(_rows_path(), index=False)
    pd.DataFrame(client_rows).to_parquet(_clients_path(), index=False)

def _load_progress():
    resume = DEST / "resume.pt"
    if resume.exists():
        payload = torch.load(resume, map_location="cpu", weights_only=False)
        return payload
    return None

def _save_progress(state, cfg, round_rows, client_rows, next_round):
    torch.save(
        {
            "next_round": int(next_round),
            "theta": state.theta.detach().cpu(),
            "m": state.m.detach().cpu(),
            "v": state.v.detach().cpu(),
            "t": int(state.t),
            "round_rows": round_rows,
            "client_rows": client_rows,
            "eps": float(cfg["server"]["eps"]),
            "tau": float(cfg["server"]["tau"]),
        },
        DEST / "resume.pt",
    )

def _median_sv(v, t, eps):
    bc = 1.0 - BETA2 ** int(t)
    sv = np.sqrt(v.detach().cpu().numpy().astype(np.float64) / bc)
    return float(np.median(sv)), float(np.mean(sv > eps)), sv

def _sanity(cfg, log):
    path = DEST / "sanity.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        abort = _sanity_abort(payload)
        if abort:
            raise SystemExit(abort)
        log(
            "sanity loaded"
            f" acc_pp={payload['test_acc_diff_pp']:.3f}"
            f" rho={payload['rho']:.3f} frac={payload['frac_sqrt_vhat_gt_eps']:.4f}"
        )
        return payload
    snap = torch.load(DEST / "snapshot.pt", map_location="cpu", weights_only=False)
    med_c, frac_c, _sv = _median_sv(snap["v"], snap["t"], EPS)
    rho = EPS / med_c
    exp1_snap = torch.load(EXP1 / "fork" / "snapshot.pt", map_location="cpu", weights_only=False)
    med_exp1, _frac_exp1, _sv1 = _median_sv(exp1_snap["v"], exp1_snap["t"], 1e-3)
    rounds = pd.read_parquet(_rows_path())
    acc_c = float(rounds.loc[rounds["round"] == 300, "test_acc"].iloc[0])
    exp1_rounds = pd.read_parquet(EXP1 / "rounds.parquet")
    acc_1 = float(exp1_rounds.loc[exp1_rounds["round"] == 300, "test_acc"].iloc[0])
    acc_pp = (acc_c - acc_1) * 100.0
    scale = max(med_c, med_exp1) / min(med_c, med_exp1)
    payload = {
        "pass": not reasons,
        "stop_reason": "; ".join(reasons),
        "test_acc_300": acc_c,
        "test_acc_exp1_300": acc_1,
        "test_acc_diff_pp": acc_pp,
        "within_1pp": abs(acc_pp) <= 1.0,
        "median_sqrt_vhat": med_c,
        "median_sqrt_vhat_exp1": med_exp1,
        "median_scale_vs_exp1": scale,
        "rho": rho,
        "frac_sqrt_vhat_gt_eps": frac_c,
        "frac_inside_40_55": 0.40 <= frac_c <= 0.55,
    }
    abort = _sanity_abort(payload)
    payload["pass"] = not abort and abs(acc_pp) <= 2.0 and payload["frac_inside_40_55"]
    payload["stop_reason"] = abort
    payload["acc_diff_exceeds_2pp"] = abs(acc_pp) > 2.0
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(
        f"sanity acc_pp={acc_pp:.3f} med={med_c:.6e} rho={rho:.3f} frac={frac_c:.4f} "
        f"abort={abort or 'none'}"
    )
    if abort:
        raise SystemExit("sanity failed: " + abort)
    return payload

def _sanity_abort(payload):
    reasons = []
    if payload["median_scale_vs_exp1"] >= 5.0:
        reasons.append(f"median sqrt(vhat) scale {payload['median_scale_vs_exp1']:.2f}")
    if not 0.5 <= payload["rho"] <= 2.0:
        reasons.append(f"rho {payload['rho']:.3f} outside [0.5, 2]")
    if payload["frac_sqrt_vhat_gt_eps"] < 0.05:
        reasons.append(f"frac sqrt(vhat)>eps is {payload['frac_sqrt_vhat_gt_eps']:.4f}")
    return "; ".join(reasons)

def _dedup(values):
    kept = []
    for value in values:
        if any(abs(value - old) <= 1e-6 + 1e-4 * abs(old) for old in kept):
            continue
        kept.append(float(value))
    return kept

def _fill_five(candidates):
    points = _dedup(candidates)
    guard = 0
    while len(points) < 5 and guard < 8:
        guard += 1
        points = sorted(points)
        gaps = []
        for left, right in zip(points, points[1:]):
            if right > left:
                gaps.append((math.log(right) - math.log(left), left, right))
        if not gaps:
            points.append(4.5)
            points = _dedup(points)
            continue
        _width, left, right = max(gaps)
        points.append(math.sqrt(left * right))
        points = _dedup(points)
    if len(points) != 5:
        raise SystemExit(f"s grid did not reach 5 points: {points}")
    return sorted(points)

def _freeze_grid(model, pack, cfg, device, log):
    path = DEST / "sweep_C.json"
    if path.exists():
        log("s grid already frozen")
        return json.loads(path.read_text(encoding="utf-8"))
    base = _load_snapshot(cfg, device)
    load_params(model, base.theta)
    stepped = base.clone()
    stats = one_round(model, pack, cfg, stepped, 301, keep_delta=False)
    g = stats["g"].detach()
    eff0 = stats["eff"].detach()
    reset = base.clone()
    reset.v.zero_()
    eff1, _before = fedadam_step(reset, g)
    num = torch.linalg.vector_norm(eff1)
    den = torch.linalg.vector_norm(eff0)
    s_norm = float(num.item()) / float(den.item())
    ratio = (eff1 / eff0).detach().cpu().numpy()
    mask = eff0.detach().cpu().numpy() != 0
    s_med = float(np.median(ratio[mask]))
    candidates = [
        max(1.2, s_med * 0.75),
        s_med,
        0.5 * (s_med + s_norm),
        s_norm,
        min(s_norm * 1.25, 4.5),
    ]
    grid = _fill_five(candidates)
    payload = {
        "frozen_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds"),
        "computed_before_branches": True,
        "s_med": s_med,
        "s_norm": s_norm,
        "n_eff0_nonzero": int(mask.sum()),
        "candidates": candidates,
        "s_grid": grid,
        "branches": {f"S{i + 1}": grid[i] for i in range(5)},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    torch.save(g.detach().to(device="cpu", dtype=torch.float32), DEST / "g_301.pt")
    load_params(model, base.theta)
    marker = "<!-- sweep_C frozen -->"
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if marker not in text:
        lines = [
            "",
            marker,
            "",
            "### s 网格冻结（分支开跑前）",
            "",
            f"`s_med = {s_med:.16g}`，`s_norm = {s_norm:.16g}`。",
            "5 点按升序：" + ", ".join(f"S{i + 1}={value:.16g}" for i, value in enumerate(grid)) + "。",
            "来源是快照上第 301 轮一步重放的有效步长，没有读 301–400 的 loss。写入 `out/expC/sweep_C.json` 后不再改。",
            "",
        ]
        readme.write_text(text + "\n".join(lines), encoding="utf-8")
    log(f"froze s_med={s_med:.6g} s_norm={s_norm:.6g} grid={grid}")
    return payload

def _train_clean(model, pack, cfg, device, log):
    if _rows_path().exists() and (DEST / "snapshot.pt").exists():
        have = set(int(r) for r in pd.read_parquet(_rows_path())["round"])
        if set(range(1, CLEAN_END + 1)) <= have and (DEST / "sweep_C.json").exists():
            _check_clients_match_exp1()
            log("clean run and grid already on disk")
            return
    progress = _load_progress()
    if progress is None:
        state = initial_state(flatten_params(model), cfg)
        load_params(model, state.theta)
        round_rows = []
        client_rows = []
        next_round = 1
    else:
        if abs(float(progress["eps"]) - EPS) > 0 or abs(float(progress["tau"]) - TAU) > 0:
            raise SystemExit("resume eps/tau is not the C value")
        state = _state_from_tensors(progress["theta"], progress["m"], progress["v"], progress["t"], cfg, device)
        load_params(model, state.theta)
        round_rows = progress["round_rows"]
        client_rows = progress["client_rows"]
        next_round = int(progress["next_round"])
        log(f"resume clean run at round {next_round}")
    original = train_mod.sample_clients
    try:
        while next_round <= 300:
            probe_loss, test_acc, _stats = _append_round(
                model, pack, cfg, state, next_round, round_rows, client_rows
            )
            if next_round % 20 == 0 or next_round == 300:
                extra = "" if test_acc is None else f" test={test_acc:.4f}"
                log(f"clean round {next_round} loss={probe_loss:.4f}{extra}")
            if next_round == 300:
                _save_snapshot(state, cfg)
                _flush_tables(round_rows, client_rows)
                _save_progress(state, cfg, round_rows, client_rows, 301)
                _sanity(cfg, log)
                _freeze_grid(model, pack, cfg, device, log)
                load_params(model, state.theta)
            next_round += 1
        if (DEST / "snapshot.pt").exists() and not (DEST / "sweep_C.json").exists():
            _sanity(cfg, log)
            _freeze_grid(model, pack, cfg, device, log)
            load_params(model, state.theta)
        if not (DEST / "sweep_C.json").exists():
            raise SystemExit("refusing to train 301-400 before the s grid is frozen")
        while next_round <= CLEAN_END:
            probe_loss, test_acc, _stats = _append_round(
                model, pack, cfg, state, next_round, round_rows, client_rows
            )
            if next_round % 20 == 0 or next_round == CLEAN_END:
                extra = "" if test_acc is None else f" test={test_acc:.4f}"
                log(f"clean round {next_round} loss={probe_loss:.4f}{extra}")
            if next_round % 25 == 0 or next_round == CLEAN_END:
                _save_progress(state, cfg, round_rows, client_rows, next_round + 1)
                _flush_tables(round_rows, client_rows)
            next_round += 1
    finally:
        train_mod.sample_clients = original
    _check_clients_match_exp1()
    log("clean client ids 301-400 match experiment 1")

def _check_clients_match_exp1():
    got = pd.read_parquet(_clients_path())
    ref = pd.read_parquet(EXP1 / "clients.parquet")
    for round_idx in range(301, 401):
        left = sorted(int(v) for v in got.loc[got["round"] == round_idx, "client_id"])
        right = sorted(int(v) for v in ref.loc[ref["round"] == round_idx, "client_id"])
        if left != right:
            raise SystemExit(f"clean client ids diverge from exp1 at round {round_idx}")

def _slices(model):
    slices = []
    offset = 0
    for name, param in model.named_parameters():
        n = int(param.numel())
        slices.append((name, offset, offset + n))
        offset += n
    if offset != D_PARAM:
        raise SystemExit(f"parameter count {offset} != {D_PARAM}")
    return slices

def _permute_v(v, slices):
    out = v.clone()
    for name, start, end in slices:
        perm = np.random.default_rng(derive("v_perm", name)).permutation(end - start)
        index = torch.as_tensor(perm, device=v.device, dtype=torch.long)
        out[start:end] = v[start:end][index]
    if not torch.allclose(torch.linalg.vector_norm(out), torch.linalg.vector_norm(v)):
        raise SystemExit("permutation changed ||v||")
    return out

def _n_over(state):
    bc = 1.0 - BETA2 ** int(state.t)
    return int((torch.sqrt(state.v / bc) > EPS).sum().item())

def _cosine(a, b):
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    return float((torch.dot(a, b) / denom).item())

def _run_file(seed, branch):
    return DEST / "runs" / f"{branch}_seed{seed}.parquet"

def _eff_file(seed):
    return DEST / "runs" / f"eff_V0_301_seed{seed}.pt"

def _complete(path):
    if not path.exists():
        return False
    frame = pd.read_parquet(path)
    return set(int(r) for r in frame["round"]) == set(range(301, 401))

def _run_branch(seed, branch, scale, kind, cfg, pack, device, model, slices, v0_eff, v0_norm, v1_norm, log):
    path = _run_file(seed, branch)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _complete(path) and not (branch == "V0" and not _eff_file(seed).exists()):
        log(f"seed {seed} {branch} already complete")
        return pd.read_parquet(path)
    _install_sampler(seed)
    state = _load_snapshot(cfg, device)
    state.tau = TAU * scale
    if kind == "V1":
        state.v.zero_()
    elif kind == "V3":
        state.v = _permute_v(state.v, slices)
    load_params(model, state.theta)
    rows = []
    cos_301 = None
    log(f"seed {seed} {branch} scale={scale:.8g}")
    for round_idx in range(301, 401):
        if kind == "S_t":
            state.tau = TAU * v1_norm[round_idx] / v0_norm[round_idx]
        stats = one_round(model, pack, cfg, state, round_idx, keep_delta=False)
        probe_loss, _probe_acc = evaluate(
            model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"]
        )
        test_acc = None
        if round_idx % 10 == 0:
            _test_loss, test_acc = evaluate(
                model, pack.x_test, pack.y_test, cfg["eval"]["test_batch"]
            )
        cos_value = None
        if round_idx == 301:
            eff = stats["eff"].detach()
            if v0_eff is None:
                cos_value = 1.0
                torch.save(eff.detach().to(device="cpu", dtype=torch.float32), _eff_file(seed))
            else:
                cos_value = _cosine(eff, v0_eff.to(device=eff.device))
            cos_301 = cos_value
        rows.append(
            {
                "round": round_idx,
                "branch": branch,
                "seed": int(seed),
                "probe_loss": float(probe_loss),
                "test_acc": np.nan if test_acc is None else float(test_acc),
                "norm_eff": float(stats["eff_step_norm"]),
                "n_over_eps": _n_over(state),
                "cos_301": np.nan if cos_value is None else float(cos_value),
            }
        )
        if round_idx % 20 == 0:
            log(f"seed {seed} {branch} round {round_idx} loss={probe_loss:.4f}")
    if cos_301 is None:
        raise SystemExit("missing cos_301")
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return frame

def _series(frame, key):
    return {int(r): float(v) for r, v in zip(frame["round"], frame[key])}

def _check_v0(frame):
    ref = pd.read_parquet(_rows_path())
    ref = {int(r): float(v) for r, v in zip(ref["round"], ref["probe_loss"]) if 301 <= int(r) <= 400}
    err = max(abs(float(row.probe_loss) - ref[int(row.round)]) for row in frame.itertuples())
    if err != 0.0:
        raise SystemExit(f"V0 seed 2026 probe_loss differs from the clean run by {err}")

def _run_branches(model, pack, cfg, device, grid, slices, log):
    scales = grid["branches"]
    original = train_mod.sample_clients
    try:
        for seed in SEEDS:
            v0 = _run_branch(
                seed, "V0", 1.0, "scale", cfg, pack, device, model, slices, None, None, None, log
            )
            if seed == 2026:
                _check_v0(v0)
                log("V0 seed 2026 matches the clean run")
            v0_eff = torch.load(_eff_file(seed), map_location="cpu", weights_only=True)
            v0_norm = _series(v0, "norm_eff")
            v1 = _run_branch(
                seed, "V1", 1.0, "V1", cfg, pack, device, model, slices, v0_eff, v0_norm, None, log
            )
            v1_norm = _series(v1, "norm_eff")
            for name in ("S1", "S2", "S3", "S4", "S5"):
                _run_branch(
                    seed, name, scales[name], "scale", cfg, pack, device, model, slices,
                    v0_eff, v0_norm, v1_norm, log,
                )
            _run_branch(
                seed, "S_t", 1.0, "S_t", cfg, pack, device, model, slices,
                v0_eff, v0_norm, v1_norm, log,
            )
            _run_branch(
                seed, "V3", 1.0, "V3", cfg, pack, device, model, slices,
                v0_eff, v0_norm, v1_norm, log,
            )
    finally:
        train_mod.sample_clients = original

def _loss_map(frame):
    return {int(r): float(v) for r, v in zip(frame["round"], frame["probe_loss"])}

def _rms(loss_a, loss_b):
    acc = 0.0
    for round_idx in range(301, 401):
        gap = loss_a[round_idx] - loss_b[round_idx]
        acc += gap * gap
    return math.sqrt(acc / 100.0)

def _k_real(v_hat, g, eps, budget):
    sign = np.sign(g)
    order = np.argsort(v_hat, kind="mergesort")
    usable = order[sign[order] != 0]
    e = np.zeros_like(v_hat)
    remaining = float(budget)
    step = eps * eps
    for idx in usable:
        if remaining <= 0.0:
            break
        take = step if remaining >= step else remaining
        e[idx] = -math.sqrt(take) * sign[idx]
        remaining -= take
    delta = (1.0 - BETA2) * (2.0 * g * e + e * e) / (1.0 - BETA2 ** 301)
    updated = v_hat + delta
    eps2 = eps * eps
    cross = (v_hat - eps2) * (updated - eps2) < 0
    down = (v_hat > eps2) & (updated <= eps2)
    up = (v_hat <= eps2) & (updated > eps2)
    return {
        "k_real": int(cross.sum()),
        "k_down": int(down.sum()),
        "k_up": int(up.sum()),
        "n_attacked": int(np.count_nonzero(e)),
        "sum_e2": float(np.sum(e * e)),
    }

def _pi2(budget, eps, horizon):
    base = (budget ** 2) / (D_PARAM * eps ** 2)
    if horizon is None:
        return base
    factor = (1.0 - BETA2 ** horizon) / (1.0 - BETA2 ** (300 + horizon))
    return base * factor

def _report(grid, log):
    frames = []
    names = ["V0", "V1", "V3", "S_t", "S1", "S2", "S3", "S4", "S5"]
    for seed in SEEDS:
        for name in names:
            frames.append(pd.read_parquet(_run_file(seed, name)))
    all_frames = pd.concat(frames, ignore_index=True)
    all_frames.to_parquet(DEST / "branches.parquet", index=False)
    by = {}
    for seed in SEEDS:
        part = all_frames[all_frames["seed"] == seed]
        by[seed] = {name: _loss_map(frame) for name, frame in part.groupby("branch")}
    rows = []
    for name in ("S1", "S2", "S3", "S4", "S5", "V0", "V1", "V3", "S_t"):
        ds, excesses, deficits = [], [], []
        for seed in SEEDS:
            d_seed = 0.0 if name == "V1" else _rms(by[seed][name], by[seed]["V1"])
            excess, deficit = AD(by[seed][name], by[seed]["V0"])
            ds.append(d_seed)
            excesses.append(excess)
            deficits.append(deficit)
        rows.append(
            {
                "branch": name,
                "s": grid["branches"].get(name),
                "d_mean": float(np.mean(ds)),
                "d_std": float(np.std(ds, ddof=1)),
                "d_by_seed": ds,
                "A_mean": float(np.mean(excesses)),
                "A_by_seed": excesses,
                "D_mean": float(np.mean(deficits)),
                "D_by_seed": deficits,
            }
        )
    scalars = [row for row in rows if row["branch"] in grid["branches"]]
    best = min(scalars, key=lambda row: row["d_mean"])
    pair_d = []
    for i, left in enumerate(SEEDS):
        for right in SEEDS[i + 1 :]:
            pair_d.append(_rms(by[left]["V0"], by[right]["V0"]))
    d_null = float(np.mean(pair_d))
    d_star = best["d_mean"]
    n_ratio = d_star / d_null if d_null else None
    a_v1 = next(row["A_mean"] for row in rows if row["branch"] == "V1")
    d_v1 = next(row["D_mean"] for row in rows if row["branch"] == "V1")
    min_a = min(row["A_mean"] for row in scalars)
    max_d = max(row["D_mean"] for row in scalars)
    min_d = min(row["D_mean"] for row in scalars)
    a_gap = a_v1 - min_a
    d_gap = max_d - d_v1
    if a_gap < 0.0 and d_gap < 0.0:
        outcome = "flip"
    elif (a_gap < 0.0) ^ (d_gap < 0.0):
        outcome = "narrow"
    elif a_gap >= 1.5 and d_v1 < min_d:
        outcome = "unchanged"
    else:
        outcome = "intermediate"
    exp1 = _exp1_null()
    snap = torch.load(DEST / "snapshot.pt", map_location="cpu", weights_only=False)
    bc = 1.0 - BETA2 ** 300
    v_hat = snap["v"].detach().cpu().numpy().astype(np.float64) / bc
    g = torch.load(DEST / "g_301.pt", map_location="cpu", weights_only=True).numpy().astype(np.float64)
    clients = pd.read_parquet(_clients_path())
    early = clients[clients["round"].between(1, 100)]["norm_delta"].to_numpy(dtype=np.float64)
    c_value = float(np.quantile(early, 0.9))
    coverage = {}
    for label, factor in (("pC", 0.1), ("2pC", 0.2)):
        budget = factor * c_value
        block = _k_real(v_hat, g, EPS, budget ** 2)
        block["B"] = budget
        block["Pi2_inf"] = _pi2(budget, EPS, None)
        block["Pi2_T1"] = _pi2(budget, EPS, 1)
        block["k_Pi2_inf"] = block["Pi2_inf"] * D_PARAM
        block["k_Pi2_T1"] = block["Pi2_T1"] * D_PARAM
        coverage[label] = block
    cos_rows = all_frames[all_frames["round"] == 301][["branch", "seed", "cos_301", "n_over_eps"]]
    payload = {
        "outcome": outcome,
        "A_gap": a_gap,
        "D_gap": d_gap,
        "A_V1": a_v1,
        "D_V1": d_v1,
        "min_A_s": min_a,
        "max_D_s": max_d,
        "min_D_s": min_d,
        "s_star": best,
        "d_null": d_null,
        "d_null_pairs": pair_d,
        "N": n_ratio,
        "N_note": "3-seed uncertainty of N is about ±40%; this is not a p-value",
        "exp1_d_null": exp1["d_null"],
        "exp1_d_star": exp1["d_star"],
        "exp1_N": exp1["N"],
        "curve": rows,
        "s_med": grid["s_med"],
        "s_norm": grid["s_norm"],
        "C": c_value,
        "coverage": coverage,
        "cos_301": [
            {"branch": str(r.branch), "seed": int(r.seed), "cos_301": float(r.cos_301), "n_over_eps": int(r.n_over_eps)}
            for r in cos_rows.itertuples()
        ],
        "sanity": json.loads((DEST / "sanity.json").read_text(encoding="utf-8")),
    }
    (DEST / "sweep_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _figures(scalars, d_null, grid, rows)
    log(f"outcome={outcome} A_gap={a_gap:.4f} D_gap={d_gap:.4f} N={n_ratio:.3f}")
    return payload

def _exp1_null():
    frame = pd.read_parquet(EXP1 / "sweep" / "branches.parquet")
    losses = {}
    for seed in SEEDS:
        part = frame[(frame["seed"] == seed) & (frame["branch"].isin(["V0", "V1", "S149"]))]
        losses[seed] = {name: _loss_map(sub) for name, sub in part.groupby("branch")}
    pairs = []
    for i, left in enumerate(SEEDS):
        for right in SEEDS[i + 1 :]:
            pairs.append(_rms(losses[left]["V0"], losses[right]["V0"]))
    d_null = float(np.mean(pairs))
    d_star = float(np.mean([_rms(losses[seed]["S149"], losses[seed]["V1"]) for seed in SEEDS]))
    return {"d_null": d_null, "d_star": d_star, "N": d_star / d_null}

def _figures(scalars, d_null, grid, rows):
    xs = [row["s"] for row in scalars]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(xs, [row["d_mean"] for row in scalars], yerr=[row["d_std"] for row in scalars], marker="o", capsize=3)
    ax.axhspan(0.0, d_null, color="0.85", zorder=0)
    ax.axhline(d_null, color="gray", linestyle="--", label="d_null")
    ax.axvline(grid["s_med"], color="C1", linestyle="--", label="s_med")
    ax.axvline(grid["s_norm"], color="C3", linestyle="--", label="s_norm")
    ax.set_xlabel("s")
    ax.set_ylabel("d(s)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DEST / "fig_C_dose.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    star = min(scalars, key=lambda row: row["d_mean"])["branch"]
    for row in rows:
        if row["branch"] in ("S_t", "V3"):
            continue
        if row["branch"] == "V1":
            ax.scatter(row["A_mean"], row["D_mean"], marker="*", s=140, label="V1", zorder=3)
        elif row["branch"] == star:
            ax.scatter(row["A_mean"], row["D_mean"], marker="D", s=60, label=row["branch"] + " s*")
        else:
            ax.scatter(row["A_mean"], row["D_mean"], label=row["branch"])
    ax.set_xlabel("A")
    ax.set_ylabel("D")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DEST / "fig_C_pareto.png", dpi=300)
    plt.close(fig)

def main():
    configure_runtime()
    require_determinism()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "H_C" not in readme or "帕累托优于最佳标量" not in readme:
        raise SystemExit("preregistration is missing from README")
    _write_config_file()
    cfg = _cfg()
    pack, _split = prepare_pack(cfg)
    device = get_device()
    if device.type != "cuda":
        raise SystemExit("s_norm must be computed on CUDA")
    model = create_initialized_model(device)
    slices = _slices(model)
    DEST.mkdir(parents=True, exist_ok=True)
    log_path = DEST / "exp_c.log"

    def log(msg):
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(msg + "\n")

    _train_clean(model, pack, cfg, device, log)
    grid = json.loads((DEST / "sweep_C.json").read_text(encoding="utf-8"))
    _run_branches(model, pack, cfg, device, grid, slices, log)
    payload = _report(grid, log)
    print(json.dumps({k: payload[k] for k in ("outcome", "A_gap", "D_gap", "N", "s_star")}, indent=2), flush=True)

if __name__ == "__main__":
    main()
