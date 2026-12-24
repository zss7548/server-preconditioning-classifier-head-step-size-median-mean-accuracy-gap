import hashlib
import json
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path

import numpy as np
import pandas as pd
import torch

import exp_adam8
import train as train_mod
from aggregators import AGGREGATORS
from data import ROOT, prepare_pack
from derive import derive
from exp_adam8 import _inject_round
from model import flatten_params, load_params
from phase_record import append_record, assert_phase_dir, file_sha256, output_entry, script_sha256
from phaseB_lib import make_cfg, moments
from phaseE_lib import create_vary_model, frac_energy, install_vary_all, now
from server import configure_runtime, fedadam_step, initial_state
from train import evaluate, get_device, l2

DEST = ROOT / "out" / "phaseE3"
PRED = DEST / "predictions_e3.json"
SEEDS = (3001, 3002, 3003, 3004, 3005)
T_CRIT_4 = 2.7764451051977987
LATE = list(range(410, 501, 10))
C_VALUE = 0.33111882805824283

def ensure_dest(path: Path):
    assert_phase_dir(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def require_predictions():
    if not PRED.exists():
        raise SystemExit("predictions_e3.json is missing; refusing to train")
    payload = json.loads(PRED.read_text(encoding="utf-8"))
    for key in ("C-1", "C-2", "C-2b", "B-1", "B-2", "B-3", "B-4", "B-5", "C-3"):
        if key not in payload:
            raise SystemExit(f"predictions_e3.json is missing {key}")
    return file_sha256(PRED), payload

def install_e3(full_seed):
    install_vary_all(full_seed)
    exp_adam8.local_train = train_mod.local_train

def _cfg(spec):
    cfg = make_cfg(
        eps=float(spec["eps"]),
        tau=float(spec["tau"]),
        beta1=0.9,
        rounds=int(spec["end"]),
        seed=2026,
    )
    cfg["server"]["algo"] = "fedadam"
    cfg["server"]["beta2"] = 0.999
    cfg["server"]["bias_correction"] = True
    return cfg

def _snapshot(state, cfg, full_seed, algo):
    return {
        "theta": state.theta.detach().cpu().contiguous(),
        "m": state.m.detach().cpu().contiguous(),
        "v": state.v.detach().cpu().contiguous(),
        "t": int(state.t),
        "round": int(state.t),
        "config": cfg,
        "seed": int(full_seed),
        "algo": algo,
        "vary_all": True,
    }

def _load_snap(path, device):
    snap = torch.load(path, map_location="cpu", weights_only=False)
    from server import ServerState

    server = snap["config"]["server"]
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
    return state

def _clients(model, pack, cfg, state, round_idx):
    ids = train_mod.sample_clients(round_idx, cfg)
    parts = []
    for cid in ids:
        load_params(model, state.theta)
        n_j = train_mod.local_train(model, pack, cid, round_idx, cfg)
        delta = (flatten_params(model) - state.theta).detach()
        parts.append((int(cid), int(n_j), delta))
    return parts

def _step_clean(spec, model, pack, cfg, state, round_idx):
    state.tau = float(spec["tau"])
    state.eps = float(spec["eps"])
    parts = _clients(model, pack, cfg, state, round_idx)
    g = AGGREGATORS[spec["agg"]](parts, spec.get("cap"))
    eff, theta_before = fedadam_step(state, g)
    err = abs(l2(eff) - l2(state.theta - theta_before))
    if not err < 1e-6:
        raise AssertionError(f"A2 failed at round {round_idx}: err={err}")
    load_params(model, state.theta)
    return g, eff

def _step_j10(spec, model, pack, cfg, state, round_idx, store):
    state.tau = float(spec["tau"])
    state.eps = float(spec["eps"])
    captured = {}

    def step(state, g):
        eff, before = fedadam_step(state, g)
        captured["g"] = g
        captured["eff"] = eff
        return eff, before

    _inject_round(
        model,
        pack,
        cfg,
        state,
        round_idx,
        step,
        store,
        float(spec["cap"]),
        float(spec["budget"]),
        int(spec["full_seed"]),
        False,
    )
    return captured["g"], captured["eff"]

def _row(rnd, probe, test_acc, norm_g, norm_eff, state, eff):
    rho = frac = med = norm_m = energy = None
    if rnd > 0 and rnd % 10 == 0:
        rho, frac, med, norm_m = moments(state)
        energy = frac_energy(state, eff)
    test_value = float("nan") if test_acc is None else float(test_acc)
    return {
        "round": int(rnd),
        "probe_loss": float(probe),
        "test_acc": test_value,
        "norm_g": None if norm_g is None else float(norm_g),
        "norm_eff": None if norm_eff is None else float(norm_eff),
        "frac_energy": energy,
        "rho": rho,
        "frac": frac,
        "median_sqrt_vhat": med,
        "norm_mhat": norm_m,
    }

def _observe(model, pack, cfg, rnd):
    probe, _acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
    test_acc = None
    if rnd % 5 == 0 and rnd > 0:
        _loss, test_acc = evaluate(model, pack.x_test, pack.y_test, cfg["eval"]["test_batch"])
    return probe, test_acc

def run_spec(spec, pack, device):
    install_e3(spec["full_seed"])
    cfg = spec["config"]
    model = create_vary_model(device, spec["full_seed"])
    store = {}
    rows = []
    snap_payload = None
    if spec["kind"] == "fresh":
        state = initial_state(flatten_params(model), cfg)
        state.tau = float(spec["tau"])
        state.eps = float(spec["eps"])
        load_params(model, state.theta)
        probe, _test = _observe(model, pack, cfg, 0)
        rows.append(_row(0, probe, None, None, None, state, None))
        start = 1
    elif spec["kind"] == "fork":
        state = _load_snap(ROOT / spec["snap"], device)
        load_params(model, state.theta)
        start = 301
    else:
        raise SystemExit(spec["kind"])
    end = int(spec["end"])
    for rnd in range(start, end + 1):
        if spec["mode"] == "j10":
            g, eff = _step_j10(spec, model, pack, cfg, state, rnd, store)
        elif spec["mode"] == "clean":
            g, eff = _step_clean(spec, model, pack, cfg, state, rnd)
        else:
            raise SystemExit(spec["mode"])
        probe, test_acc = _observe(model, pack, cfg, rnd)
        rows.append(_row(rnd, probe, test_acc, l2(g), l2(eff), state, eff))
        if rnd == int(spec.get("snapshot_round") or 0):
            snap_payload = _snapshot(state, cfg, spec["full_seed"], "fedadam")
        if rnd % 25 == 0:
            print(f"{spec['run_id']} round {rnd} probe={float(probe):.4f}", flush=True)
    frame = pd.DataFrame(rows)
    theta = state.theta.detach().cpu().contiguous().clone()
    return frame, theta, snap_payload, model, cfg

def replay_round(spec, pack, device, rnd):
    install_e3(spec["full_seed"])
    model = create_vary_model(device, spec["full_seed"])
    state = _load_snap(ROOT / spec["replay_snap"], device)
    load_params(model, state.theta)
    cfg = spec["config"]
    if spec["mode"] == "j10":
        g, eff = _step_j10(spec, model, pack, cfg, state, rnd, {})
    else:
        g, eff = _step_clean(spec, model, pack, cfg, state, rnd)
    probe, _test = _observe(model, pack, cfg, rnd)
    return float(probe)

def theta_sha256(theta):
    blob = theta.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(blob).hexdigest()

def local_order(pack, round_idx, cid, full_seed):
    n = int(pack.clients[int(cid)].shape[0])
    return np.random.default_rng(derive("local_order", int(round_idx), int(cid), int(full_seed))).permutation(n)

def client_ids(cfg, round_idx, full_seed):
    install_e3(full_seed)
    return list(train_mod.sample_clients(round_idx, cfg))

def write_record(spec, script_path, dest, status, started, outputs, note=""):
    record = {
        "run_id": spec.get("run_id"),
        "phase": "E3",
        "script": str(script_path),
        "script_sha256": script_sha256(Path(script_path)),
        "config": spec.get("config"),
        "seed": spec.get("full_seed"),
        "round_start": spec.get("round_start"),
        "round_end": spec.get("round_end"),
        "outputs": outputs,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "start_time": started,
        "end_time": now(),
        "status": status,
        "study": spec.get("part"),
        "branch": spec.get("branch"),
        "predictions_sha256": spec.get("predictions_sha256"),
        "note": note,
    }
    append_record("phaseE3", record)

def complete(spec):
    dest = ROOT / spec["dest"]
    metrics = dest / "metrics.parquet"
    if not metrics.exists() or not (dest / "theta_final.pt").exists():
        return False
    if spec.get("snapshot_round") and not (dest / "snapshot.pt").exists():
        return False
    frame = pd.read_parquet(metrics)
    have = set(int(r) for r in frame["round"])
    return have == set(range(int(spec["round_start"]), int(spec["end"]) + 1))

def worker_main(script_path):
    import sys

    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    dest = ensure_dest(ROOT / spec["dest"])
    started = now()
    try:
        digest, _payload = require_predictions()
        if spec.get("predictions_sha256") != digest:
            raise SystemExit("predictions_e3.json sha256 does not match the value captured before training")
        configure_runtime()
        device = get_device()
        pack, _split = prepare_pack(spec["config"])
        frame, theta, snap, _model, _cfg = run_spec(spec, pack, device)
        if snap is not None:
            torch.save(snap, dest / "snapshot.pt")
        if spec.get("replay_snap"):
            saved = float(frame.loc[frame["round"] == int(spec["replay_round"]), "probe_loss"].iloc[0])
            again = replay_round(spec, pack, device, int(spec["replay_round"]))
            if again != saved:
                raise SystemExit(f"fork replay mismatch at {spec['replay_round']}: {again} != {saved}")
            (dest / "fork_check.json").write_text(
                json.dumps({"round": int(spec["replay_round"]), "probe_loss": saved, "match": True}),
                encoding="utf-8",
            )
        frame.to_parquet(dest / "metrics.parquet", index=False)
        torch.save(theta, dest / "theta_final.pt")
    except (SystemExit, Exception) as exc:
        write_record(spec, script_path, dest, "error", started, [], str(exc))
        raise
    outputs = [output_entry(dest / "metrics.parquet", rows=int(len(frame)))]
    outputs.append(output_entry(dest / "theta_final.pt"))
    if (dest / "snapshot.pt").exists():
        outputs.append(output_entry(dest / "snapshot.pt"))
    if (dest / "fork_check.json").exists():
        outputs.append(output_entry(dest / "fork_check.json"))
    write_record(spec, script_path, dest, "ok", started, outputs)
