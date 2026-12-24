import copy
import json
import os
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train as train_mod
from data import ROOT, load_config, prepare_pack
from exp_c import _install_sampler
from model import create_initialized_model, flatten_params, load_params
from phase_record import assert_phase_dir, script_sha256
from server import configure_runtime, fedadam_step, initial_state
from train import evaluate, get_device, one_round

def runtime_flags():
    return {
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }

def make_cfg(eps=1e-3, tau=0.01, beta1=0.9, rounds=500, seed=2026):
    cfg = copy.deepcopy(load_config())
    cfg["seed"] = int(seed)
    cfg["server"]["eps"] = float(eps)
    cfg["server"]["tau"] = float(tau)
    cfg["server"]["beta1"] = float(beta1)
    cfg["server"]["rounds"] = int(rounds)
    return cfg

def moments(state):
    t = int(state.t)
    if t <= 0:
        return None, None, None, None
    m_hat = state.m / (1.0 - state.beta1 ** t) if state.bias_correction else state.m
    if state.bias_correction:
        v_hat = state.v / (1.0 - state.beta2 ** t)
    else:
        v_hat = state.v
    sv = torch.sqrt(v_hat).detach().float().cpu().numpy()
    med = float(np.median(sv))
    frac = float(np.mean(sv > float(state.eps)))
    rho = None if med == 0.0 else float(state.eps) / med
    norm_m = float(torch.linalg.vector_norm(m_hat).item())
    return rho, frac, med, norm_m

def fedavg_step(state, g):
    g = g.detach()
    state.t += 1
    eff = g * 1.0
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def _row(rnd, probe_loss, probe_acc, test_acc, norm_eff, state, record_moments):
    rho = frac = med = norm_m = None
    if record_moments and rnd % 10 == 0 and rnd > 0:
        rho, frac, med, norm_m = moments(state)
    return {
        "round": int(rnd),
        "probe_loss": probe_loss,
        "probe_acc": probe_acc,
        "test_acc": test_acc,
        "norm_eff": norm_eff,
        "rho": rho,
        "frac": frac,
        "median_sqrt_vhat": med,
        "norm_mhat": norm_m,
    }

def run_fresh(cfg, dest: Path, rounds: int, seed: int, algo="fedadam", script_path=None, model_fn=None):
    assert_phase_dir(dest)
    dest.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    configure_runtime()
    flags = runtime_flags()
    _install_sampler(int(seed))
    if algo == "fedavg":
        train_mod.fedadam_step = fedavg_step
    else:
        train_mod.fedadam_step = fedadam_step
    pack, _split = prepare_pack(cfg)
    device = get_device()
    model = create_initialized_model(device) if model_fn is None else model_fn(device)
    resume_path = dest / "resume.pt"
    if resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        state = initial_state(ckpt["theta"].to(device), cfg)
        state.m = ckpt["m"].to(device)
        state.v = ckpt["v"].to(device)
        state.t = int(ckpt["t"])
        rows = ckpt["rows"]
        next_round = int(ckpt["next_round"])
        load_params(model, state.theta)
    else:
        state = initial_state(flatten_params(model), cfg)
        load_params(model, state.theta)
        probe_loss, probe_acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
        rows = [_row(0, probe_loss, probe_acc, None, None, state, False)]
        next_round = 1
    test_every = int(cfg["eval"]["test_every"])
    for rnd in range(next_round, int(rounds) + 1):
        stats = one_round(model, pack, cfg, state, rnd, keep_delta=False)
        probe_loss, probe_acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
        test_acc = None
        if rnd % test_every == 0:
            _loss, test_acc = evaluate(model, pack.x_test, pack.y_test, cfg["eval"]["test_batch"])
        rows.append(_row(rnd, probe_loss, probe_acc, test_acc, stats["eff_step_norm"], state, True))
        if rnd == 300:
            torch.save(_snapshot(state, cfg, seed, algo), dest / "snapshot.pt")
        if rnd % 25 == 0:
            torch.save(
                {
                    "theta": state.theta.detach().cpu(),
                    "m": state.m.detach().cpu(),
                    "v": state.v.detach().cpu(),
                    "t": int(state.t),
                    "rows": rows,
                    "next_round": rnd + 1,
                },
                resume_path,
            )
            print(f"seed {seed} {algo} round {rnd} probe_loss={probe_loss:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_parquet(dest / "metrics.parquet", index=False)
    if resume_path.exists():
        resume_path.unlink()
    theta = flatten_params(model).detach().cpu().contiguous()
    torch.save(theta, dest / "theta_final.pt")
    ended = time.strftime("%Y-%m-%dT%H:%M:%S")
    record = {
        "run_id": dest.name,
        "phase": "B",
        "script": str(script_path) if script_path else "phaseB_lib.py",
        "script_sha256": script_sha256(Path(script_path)) if script_path else None,
        "config": cfg,
        "seed": int(seed),
        "round_start": 0,
        "round_end": int(rounds),
        "outputs": [],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_deterministic": flags["cudnn_deterministic"],
        "start_time": started,
        "end_time": ended,
        "status": "ok",
        "algo": algo,
        "runtime_flags": flags,
    }
    (dest / "run.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return frame, theta

def _snapshot(state, cfg, seed, algo):
    payload = {
        "theta": state.theta.detach().cpu().contiguous(),
        "m": state.m.detach().cpu().contiguous(),
        "v": state.v.detach().cpu().contiguous(),
        "t": int(state.t),
        "round": 300,
        "config": cfg,
        "seed": int(seed),
        "algo": algo,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "rng_note": "client sampling is derive(), not these RNG streams",
    }
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state()
    return payload

def complete(dest: Path, rounds: int) -> bool:
    path = dest / "metrics.parquet"
    if not path.exists():
        return False
    frame = pd.read_parquet(path)
    have = set(int(r) for r in frame["round"])
    need_snap = 300 <= int(rounds)
    return have == set(range(0, int(rounds) + 1)) and (not need_snap or (dest / "snapshot.pt").exists())
