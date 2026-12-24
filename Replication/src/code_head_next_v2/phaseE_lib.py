import json
import os
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train as train_mod
from aggregators import AGGREGATORS
from data import ROOT, prepare_pack
from derive import derive
from exp_adam8 import _inject_round
from exp_c import _install_sampler
from model import SmallCNN, create_initialized_model, flatten_params, load_params
from phase_record import append_record, assert_phase_dir, file_sha256, script_sha256
from phaseB_lib import fedavg_step, make_cfg
from server import ServerState, configure_runtime, fedadam_step, initial_state
from train import evaluate, get_device, l2, local_train

DEST = ROOT / "out" / "phaseE"
PRED = DEST / "predictions.json"
T_CRIT_7 = 2.3646242515923506
LATE = list(range(410, 501, 10))
SEEDS8 = (2026, 2027, 2028, 2029, 2030, 2031, 2032, 2033)
SEEDS3 = (2026, 2027, 2028)

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")

def ensure_dest(path: Path):
    assert_phase_dir(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def append_run(record):
    append_record("phaseE", record)

def require_predictions():
    if not PRED.exists():
        raise SystemExit("predictions.json is missing; refusing to train")
    payload = json.loads(PRED.read_text(encoding="utf-8"))
    for key in ("E1-1", "F1-1", "C-1"):
        if key not in payload:
            raise SystemExit(f"predictions.json is missing {key}")
    return file_sha256(PRED), payload

def fedavg_step_tau(state, g):
    g = g.detach()
    state.t += 1
    eff = g * float(state.tau)
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def load_snap(path, device):
    snap = torch.load(path, map_location="cpu", weights_only=False)
    cfg = snap["config"]
    algo = snap.get("algo") or "fedadam"
    server = cfg["server"]
    state = ServerState(
        theta=snap["theta"].to(device=device, dtype=torch.float32),
        m=snap["m"].to(device=device, dtype=torch.float32),
        v=snap["v"].to(device=device, dtype=torch.float32),
        t=int(snap["t"]),
        tau=float(server["tau"]),
        beta1=float(server["beta1"]),
        beta2=float(server["beta2"]),
        eps=float(server["eps"]),
        bias_correction=bool(server["bias_correction"]),
    )
    return state, cfg, algo

def frac_energy(state, eff):
    if eff is None:
        return None
    t = int(state.t)
    if t <= 0:
        return None
    if float(torch.linalg.vector_norm(state.v).item()) == 0.0 and float(state.beta1) == 0.0:
        return None
    if state.bias_correction:
        v_hat = state.v / (1.0 - state.beta2 ** t)
    else:
        v_hat = state.v
    mask = torch.sqrt(v_hat) > float(state.eps)
    energy = eff * eff
    total = torch.sum(energy)
    if float(total) == 0.0:
        return None
    return float((torch.sum(energy * mask) / total).item())

def _install_algo(spec):
    if spec.get("algo") == "fedavg":
        train_mod.fedadam_step = fedavg_step if spec.get("fedavg_literal") else fedavg_step_tau
    else:
        train_mod.fedadam_step = fedadam_step

def _clients(model, pack, cfg, state, round_idx):
    ids = train_mod.sample_clients(round_idx, cfg)
    parts = []
    for cid in ids:
        load_params(model, state.theta)
        n_j = local_train(model, pack, cid, round_idx, cfg)
        delta = (flatten_params(model) - state.theta).detach()
        parts.append((int(cid), int(n_j), delta))
    return parts

def _finish_step(model, state, g):
    eff, theta_before = train_mod.fedadam_step(state, g)
    err = abs(l2(eff) - l2(state.theta - theta_before))
    if not err < 1e-6:
        raise AssertionError(f"A2 failed: err={err}")
    load_params(model, state.theta)
    return eff

def one_step(spec, model, pack, cfg, state, round_idx, store):
    state.tau = float(spec["tau"])
    state.eps = float(spec["eps"])
    mode = spec["mode"]
    if mode == "j10":
        captured = {}

        def step(state, g):
            eff, before = train_mod.fedadam_step(state, g)
            captured["eff"] = eff
            captured["g"] = g
            return eff, before

        norm_eff = _inject_round(
            model,
            pack,
            cfg,
            state,
            round_idx,
            step,
            store,
            float(spec["cap"]),
            float(spec["budget"]),
            int(spec["seed"]),
            False,
        )
        eff = captured["eff"]
        return l2(captured["g"]), float(norm_eff), eff
    if mode == "clean":
        parts = _clients(model, pack, cfg, state, round_idx)
        g = AGGREGATORS[spec.get("agg") or "mean"](parts, spec.get("cap"))
    else:
        raise RuntimeError(mode)
    eff = _finish_step(model, state, g)
    return l2(g), l2(eff), eff

def _row(rnd, probe, test_acc, norm_g, norm_eff, energy):
    return {
        "round": int(rnd),
        "probe_loss": float(probe),
        "norm_g": None if norm_g is None else float(norm_g),
        "norm_eff": None if norm_eff is None else float(norm_eff),
        "test_acc": float("nan") if test_acc is None else float(test_acc),
        "frac_energy": energy,
    }

def _eval_row(model, pack, cfg, state, rnd, norm_g, norm_eff, eff):
    probe, _acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
    test_acc = None
    if rnd % 5 == 0:
        _loss, test_acc = evaluate(model, pack.x_test, pack.y_test, cfg["eval"]["test_batch"])
    energy = None
    if rnd % 10 == 0 and eff is not None and spec_records_energy(state):
        energy = frac_energy(state, eff)
    return probe, _row(rnd, probe, test_acc, norm_g, norm_eff, energy)

def spec_records_energy(state):
    return not (float(state.beta1) == 0.0 and float(torch.linalg.vector_norm(state.v).item()) == 0.0)

def run_fork(spec, cfg, pack, device, model, ref=None):
    seed = int(spec["seed"])
    end = int(spec["end"])
    _install_sampler(seed)
    _install_algo(spec)
    state, _snap_cfg, algo = load_snap(ROOT / spec["snap"], device)
    if spec.get("algo") != algo and not (spec.get("algo") == "fedadam" and algo == "fedadam"):
        raise SystemExit(f"algo {spec.get('algo')} != snapshot {algo}")
    load_params(model, state.theta)
    store = {}
    rows = []
    for rnd in range(301, end + 1):
        norm_g, norm_eff, eff = one_step(spec, model, pack, cfg, state, rnd, store)
        probe, row = _eval_row(model, pack, cfg, state, rnd, norm_g, norm_eff, eff)
        if ref is not None and rnd in ref and float(probe) != ref[rnd]:
            raise SystemExit(f"bitwise mismatch at round {rnd}: {probe} != {ref[rnd]}")
        rows.append(row)
        if rnd % 25 == 0:
            print(f"{spec['run_id']} round {rnd} probe={float(probe):.4f}", flush=True)
    return pd.DataFrame(rows), state.theta.detach().cpu().contiguous().clone(), state

def run_fresh(spec, cfg, pack, device, model, ref=None):
    seed = int(spec["seed"])
    end = int(spec["end"])
    _install_sampler(seed)
    _install_algo(spec)
    state = initial_state(flatten_params(model), cfg)
    state.tau = float(spec["tau"])
    state.eps = float(spec["eps"])
    load_params(model, state.theta)
    probe, _acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
    rows = [_row(0, probe, None, None, None, None)]
    store = {}
    snap_state = None
    for rnd in range(1, end + 1):
        norm_g, norm_eff, eff = one_step(spec, model, pack, cfg, state, rnd, store)
        probe, row = _eval_row(model, pack, cfg, state, rnd, norm_g, norm_eff, eff)
        if ref is not None and rnd in ref and float(probe) != ref[rnd]:
            raise SystemExit(f"bitwise mismatch at round {rnd}: {probe} != {ref[rnd]}")
        rows.append(row)
        if rnd == int(spec.get("snapshot_round") or 0):
            snap_state = _snapshot(state, cfg, seed, spec["algo"])
        if rnd % 25 == 0:
            print(f"{spec['run_id']} round {rnd} probe={float(probe):.4f}", flush=True)
    theta = state.theta.detach().cpu().contiguous().clone()
    return pd.DataFrame(rows), theta, snap_state

def _snapshot(state, cfg, seed, algo):
    return {
        "theta": state.theta.detach().cpu().contiguous(),
        "m": state.m.detach().cpu().contiguous(),
        "v": state.v.detach().cpu().contiguous(),
        "t": int(state.t),
        "round": int(state.t),
        "config": cfg,
        "seed": int(seed),
        "algo": algo,
    }

def ref_map(path, rounds):
    frame = pd.read_parquet(path)
    out = {}
    for rnd in rounds:
        hit = frame.loc[frame["round"] == rnd, "probe_loss"]
        if len(hit) != 1:
            raise SystemExit(f"missing round {rnd} in {path}")
        out[int(rnd)] = float(hit.iloc[0])
    return out

def window_mean(frame, rounds=None):
    rounds = LATE if rounds is None else rounds
    vals = []
    for rnd in rounds:
        hit = frame.loc[frame["round"] == rnd, "test_acc"]
        if len(hit) != 1 or pd.isna(hit.iloc[0]):
            raise SystemExit(f"missing test_acc at {rnd}")
        vals.append(float(hit.iloc[0]))
    return float(sum(vals) / len(vals))

def paired_ci(diffs, tcrit):
    n = len(diffs)
    mean = float(sum(diffs) / n)
    var = sum((v - mean) ** 2 for v in diffs) / (n - 1)
    std = var ** 0.5
    half = tcrit * std / (n ** 0.5)
    return mean, std, mean - half, mean + half

def install_vary_all(full_seed):
    full_seed = int(full_seed)

    def sample(round_idx, cfg):
        n_clients = int(cfg["split"]["n_clients"])
        k = int(cfg["server"]["clients_per_round"])
        picked = np.random.default_rng(derive("client_sample", int(round_idx), full_seed)).choice(
            n_clients, size=k, replace=False
        )
        ids = sorted(int(i) for i in picked)
        if len(ids) != k or len(set(ids)) != k:
            raise RuntimeError("client sample is not 10 unique ids")
        return ids

    def local(model, pack, cid, round_idx, cfg):
        model.train()
        idx_all = pack.clients[int(cid)]
        n = int(idx_all.shape[0])
        batch_size = int(cfg["local"]["batch_size"])
        epochs = int(cfg["local"]["epochs"])
        opt = torch.optim.SGD(
            model.parameters(),
            lr=float(cfg["local"]["lr"]),
            momentum=train_mod.LOCAL_MOMENTUM,
            dampening=train_mod.LOCAL_DAMPENING,
            weight_decay=train_mod.LOCAL_WEIGHT_DECAY,
            nesterov=train_mod.LOCAL_NESTEROV,
        )
        if float(opt.param_groups[0]["lr"]) != float(cfg["local"]["lr"]):
            raise RuntimeError("optimizer learning rate does not match the client config")
        loss_fn = torch.nn.CrossEntropyLoss()
        device = next(model.parameters()).device
        for _epoch in range(epochs):
            order = np.random.default_rng(derive("local_order", int(round_idx), int(cid), full_seed)).permutation(n)
            chosen = idx_all[order]
            xs = pack.x_pool[torch.from_numpy(chosen)]
            ys = pack.y_pool[torch.from_numpy(chosen)]
            for xb, yb in train_mod.make_loader(xs, ys, batch_size):
                xb = xb.to(device, non_blocking=False)
                yb = yb.to(device, non_blocking=False)
                opt.zero_grad(set_to_none=False)
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
        model.zero_grad(set_to_none=True)
        return n

    train_mod.sample_clients = sample
    train_mod.local_train = local

def create_vary_model(device, full_seed):
    torch.manual_seed(int(derive("model_init", int(full_seed))))
    kind = os.environ.get("HEAD_MODEL", "smallcnn")
    if kind == "smallcnn":
        model = SmallCNN().to(device)
    elif kind == "rn8gn":
        from model import RN8GN
        model = RN8GN().to(device)
    else:
        raise RuntimeError(f"unknown HEAD_MODEL {kind}")
    if list(model.buffers()):
        raise RuntimeError("model has buffers")
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 32, 32, device=device))
    if out.shape != (2, 10):
        raise RuntimeError(f"unexpected logits shape {tuple(out.shape)}")
    return model

def restore_default_randomness():
    import importlib

    importlib.reload(train_mod)

def write_worker_record(spec, script_path, dest, status, started, outputs, note=""):
    record = {
        "run_id": spec.get("run_id"),
        "phase": "E",
        "script": str(script_path),
        "script_sha256": script_sha256(Path(script_path)),
        "config": spec.get("config"),
        "seed": spec.get("seed"),
        "round_start": spec.get("round_start"),
        "round_end": spec.get("round_end"),
        "outputs": outputs,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "start_time": started,
        "end_time": now(),
        "status": status,
        "study": spec.get("study"),
        "branch": spec.get("branch"),
        "predictions_sha256": spec.get("predictions_sha256"),
        "note": note,
    }
    append_run(record)

def worker_main(script_path):
    import sys

    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    dest = ensure_dest(ROOT / spec["dest"])
    started = now()
    try:
        digest, _payload = require_predictions()
        if spec.get("predictions_sha256") != digest:
            raise SystemExit("predictions.json sha256 does not match the value captured before training")
        configure_runtime()
        device = get_device()
        cfg = spec["config"]
        pack, _split = prepare_pack(cfg)
        model = create_initialized_model(device)
        ref = None
        if spec.get("ref"):
            ref = ref_map(ROOT / spec["ref"], range(int(spec["round_start"]), int(spec["end"]) + 1))
        if spec["kind"] == "fork":
            frame, theta, _state = run_fork(spec, cfg, pack, device, model, ref)
            snap = None
        elif spec["kind"] == "fresh":
            frame, theta, snap = run_fresh(spec, cfg, pack, device, model, ref)
        else:
            raise SystemExit(spec["kind"])
        frame.to_parquet(dest / "metrics.parquet", index=False)
        torch.save(theta, dest / "theta_final.pt")
        if snap is not None:
            torch.save(snap, dest / "snapshot.pt")
    except (SystemExit, Exception) as exc:
        write_worker_record(spec, script_path, dest, "error", started, [], str(exc))
        raise
    from phase_record import output_entry

    outputs = [output_entry(dest / "metrics.parquet"), output_entry(dest / "theta_final.pt")]
    if (dest / "snapshot.pt").exists():
        outputs.append(output_entry(dest / "snapshot.pt"))
    write_worker_record(spec, script_path, dest, "ok", started, outputs)

def make_run_cfg(tau, eps=1e-3, beta1=0.9, algo="fedadam"):
    cfg = make_cfg(eps=eps, tau=tau, beta1=beta1, rounds=500, seed=2026)
    cfg["server"]["algo"] = algo
    if algo == "fedavg":
        cfg["server"]["beta1"] = 0.0
    return cfg
