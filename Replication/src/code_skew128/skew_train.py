from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import gate_lib as gate
import mechA_lib as mech
import pv_lib as pv
from aggregators import coordinate_median, umean
from m7_keys import dec_text
from m7_train import HEADS, M7Fault, _finite, _head_equal, _head_norm, _nonhead_norm, _restore_rng, _rng_blob, apply_step
from model import flatten_params, load_params
from phaseE_lib import create_vary_model, install_vary_all
from server import initial_state
from train import evaluate

EVAL_ROUNDS = tuple(range(0, 501, 10))
FULL_ROUNDS = tuple(range(0, 501, 50))

def _clone_state(state):
    return {
        "theta": state.theta.detach().clone(),
        "m": state.m.detach().clone(),
        "v": state.v.detach().clone(),
        "t": int(state.t),
    }

def _restore_state(state, snap):
    state.theta = snap["theta"]
    state.m = snap["m"]
    state.v = snap["v"]
    state.t = int(snap["t"])

def _atomic_save(path, blob):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)

def _state_digest(model, state):
    flat = flatten_params(model).detach().cpu()
    theta = state.theta.detach().cpu()
    if not torch.equal(flat, theta):
        raise RuntimeError("state_dict does not match theta")
    raw = flat.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()

def save_full(dest, model, state, spec, rnd, init_theta, init_named):
    digest = _state_digest(model, state)
    payload = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    blob = {
        "kind": "full",
        "state_dict": payload,
        "theta": state.theta.detach().cpu().clone(),
        "m": state.m.detach().cpu().clone(),
        "v": state.v.detach().cpu().clone(),
        "t": int(state.t),
        "init_theta": init_theta.detach().cpu().clone(),
        "init_named": {name: tensor.detach().cpu().clone() for name, tensor in init_named.items()},
        "rng": _rng_blob(),
        "round": int(rnd),
        "run_id": spec["run_id"],
        "full_seed": int(spec["full_seed"]),
        "partition": spec["partition"],
        "method_key": spec["method_key"],
        "agg": spec["agg"],
        "eta": spec["eta"],
        "gamma": spec["gamma"],
        "partition_digest": spec.get("partition_digest"),
        "sha256": digest,
    }
    path = Path(dest) / "checkpoints" / f"round_{int(rnd):04d}.pt"
    _atomic_save(path, blob)
    path.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    return path

def save_eval_state(dest, model, state, spec, rnd):
    digest = _state_digest(model, state)
    payload = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    blob = {
        "kind": "eval",
        "state_dict": payload,
        "theta": state.theta.detach().cpu().clone(),
        "round": int(rnd),
        "run_id": spec["run_id"],
        "full_seed": int(spec["full_seed"]),
        "partition": spec["partition"],
        "sha256": digest,
    }
    path = Path(dest) / "eval_states" / f"round_{int(rnd):04d}.pt"
    _atomic_save(path, blob)
    path.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    return path

def _guard(fn):
    rng = _rng_blob()
    try:
        return fn()
    finally:
        _restore_rng(rng)

def _observe_val(model, pack, rnd):
    if getattr(pack, "test_loaded", False):
        raise RuntimeError("training pack loaded the test split")
    probe, _acc = _guard(lambda: evaluate(model, pack.x_probe, pack.y_probe, 500))
    val_loss = val_acc = val_correct = None
    if rnd == 0 or rnd % 10 == 0:
        val_loss, val_acc = _guard(lambda: evaluate(model, pack.x_val, pack.y_val, 500))
        val_correct = int(round(float(val_acc) * int(pack.y_val.shape[0])))
    return {
        "round": int(rnd),
        "probe_loss": float(probe),
        "val_loss": None if val_loss is None else float(val_loss),
        "val_acc": None if val_acc is None else float(val_acc),
        "val_correct": val_correct,
        "val_n": None if val_correct is None else int(pack.y_val.shape[0]),
    }

def _pre_gamma_norms(state, g, step, slices, method, gamma, rnd, head):
    snap = _clone_state(state)
    try:
        if gamma == "1.00":
            eff, _before = apply_step(state, g, step, slices, method, "1.00", rnd, "normal", None, head)
            return _head_norm(eff, slices, head), _nonhead_norm(eff, slices, head)
        eff, _before = apply_step(state, g, step, slices, method, "1.00", rnd, "normal", None, head)
        return _head_norm(eff, slices, head), _nonhead_norm(eff, slices, head)
    finally:
        _restore_state(state, snap)

def run_train(spec, pack, device, on_round=None, resume_path=None):
    phase = spec["phase"]
    if phase not in ("formal", "smoke", "check"):
        raise RuntimeError(phase)
    if spec.get("eval_test"):
        raise RuntimeError("training entry refuses eval_test")
    if getattr(pack, "test_loaded", False):
        raise RuntimeError("training entry refuses test_loaded")
    if os.environ.get("M7_CONFIRM_TEST") == "1":
        raise RuntimeError("training entry refuses the confirm test lock")
    model_name = spec["model"]
    if model_name != "smallcnn":
        raise RuntimeError(model_name)
    head = HEADS[model_name]
    os.environ["HEAD_MODEL"] = model_name
    os.environ["HEAD_FORBID_TEST"] = "1"
    full_seed = int(spec["full_seed"])
    install_vary_all(full_seed)
    cfg = pv.make_cfg(float(dec_text(spec["eta"])), int(spec["end"]))
    cfg["local"]["lr"] = float(dec_text(spec["local_lr"]))
    cfg["server"]["beta1"] = 0.0
    gamma = spec["gamma"]
    freeze_mode = spec["freeze_mode"]
    if freeze_mode != "normal" or spec["rho"] != "1" or spec["server"] != "L":
        raise RuntimeError("this round only trains L with normal clients")
    rows, clients, diags, traces = [], [], [], []
    dest = spec.get("dest")
    end = int(spec["end"])
    eval_rounds = set(spec.get("eval_rounds") or [rnd for rnd in EVAL_ROUNDS if rnd <= end])
    full_rounds = set(spec.get("full_rounds") or [rnd for rnd in FULL_ROUNDS if rnd <= end] + [end])

    if resume_path:
        blob = torch.load(resume_path, map_location="cpu", weights_only=False)
        if blob.get("kind") != "full":
            raise RuntimeError("resume needs a full checkpoint")
        if int(blob["round"]) != int(spec["start_round"]):
            raise RuntimeError("resume round does not match the plan")
        if int(blob["t"]) != int(blob["round"]):
            raise RuntimeError("resume step count does not match the round")
        if blob.get("partition") != spec["partition"] or int(blob["full_seed"]) != full_seed:
            raise RuntimeError("resume partition or seed mismatch")
        model = create_vary_model(device, full_seed)
        model.load_state_dict(blob["state_dict"])
        state = initial_state(flatten_params(model), cfg)
        state.theta = blob["theta"].to(device)
        state.m = blob["m"].to(device)
        state.v = blob["v"].to(device)
        state.t = int(blob["t"])
        state.eps = pv.EPS
        state.beta1 = 0.0
        load_params(model, state.theta)
        init_theta = blob["init_theta"].to(device)
        init_named = {name: tensor.clone() for name, tensor in blob["init_named"].items()}
        _restore_rng(blob.get("rng"))
        start = int(blob["round"])
    else:
        model = create_vary_model(device, full_seed)
        state = initial_state(flatten_params(model), cfg)
        state.eps = pv.EPS
        state.beta1 = 0.0
        load_params(model, state.theta)
        init_theta = state.theta.detach().clone()
        init_named = {name: param.detach().cpu().clone() for name, param in model.named_parameters() if name in head}
        start = 0
    slices = gate.param_slices(model)
    if dest and start == 0:
        if 0 in full_rounds:
            save_full(dest, model, state, spec, 0, init_theta, init_named)
        if 0 in eval_rounds:
            save_eval_state(dest, model, state, spec, 0)

    def _emit(rnd):
        if on_round is not None:
            on_round(rnd, state, rows, clients, diags, traces)

    if start == 0:
        row = _observe_val(model, pack, 0)
        if not all(mech._finite(row[key]) for key in ("probe_loss", "val_loss", "val_acc")):
            raise M7Fault(0, "NONFINITE_EVAL", "round 0")
        rows.append(row)
        _emit(0)
    for rnd in range(start + 1, end + 1):
        try:
            parts, records, steps = pv._one_round(model, pack, cfg, state, rnd, full_seed, "E", None)
        except RuntimeError as exc:
            if str(exc).startswith("NONFINITE_LOCAL_LOSS"):
                raise M7Fault(rnd, "NONFINITE_LOCAL_LOSS", str(exc)) from exc
            raise
        client_heads = []
        for item, part in zip(records, parts):
            if item["norm_delta"] != item["norm_delta"] or item["norm_delta"] in (float("inf"), float("-inf")):
                raise M7Fault(rnd, "NONFINITE_LOCAL_DELTA", f"client {item['client_id']}")
            client_heads.append(_head_norm(part[2], slices, head))
            item["head_disp_norm"] = client_heads[-1]
        if spec["agg"] == "cwmed":
            g = coordinate_median(parts)
        elif spec["agg"] == "umean":
            g = umean(parts)
        else:
            raise RuntimeError(spec["agg"])
        pre_head, pre_backbone = _pre_gamma_norms(
            state, g, cfg["server"]["tau"], slices, spec["server"], gamma, rnd, head
        )
        eff, _before = apply_step(
            state, g, cfg["server"]["tau"], slices, spec["server"], gamma, rnd, freeze_mode, init_theta, head
        )
        load_params(model, state.theta)
        row = _observe_val(model, pack, rnd)
        finite_keys = ["probe_loss"]
        if row["val_acc"] is not None:
            finite_keys.extend(["val_loss", "val_acc"])
        if not all(mech._finite(row[key]) for key in finite_keys):
            raise M7Fault(rnd, "NONFINITE_EVAL", "evaluation is not finite")
        rows.append(row)
        traces.append(
            {
                "round": int(rnd),
                "norm_g_head": _head_norm(g, slices, head),
                "norm_head_update_pre_gamma": pre_head,
                "norm_head_update": _head_norm(eff, slices, head),
                "norm_backbone": _nonhead_norm(eff, slices, head),
                "norm_backbone_pre_gamma": pre_backbone,
                "head_equal_init": bool(_head_equal(state.theta, init_theta, slices, head)),
                "max_client_head_disp": max(client_heads),
                "gamma": gamma,
                "finite": True,
            }
        )
        new_clients = mech.client_rows(rnd, records, steps, cfg["local"]["lr"])
        for item, head_value, record in zip(new_clients, client_heads, records):
            item["head_disp_norm"] = head_value
            item["n_i"] = int(record["n_i"])
            if abs(float(item["cum_lr"]) - float(cfg["local"]["lr"]) * int(record["K_i"])) > 1e-8:
                raise M7Fault(rnd, "LR_STEPS", "K_i times local lr does not match")
            if int(record["K_i"]) != int(pv.k_of(record["n_i"])):
                raise M7Fault(rnd, "STEPS", "local steps are not ceil(n/32)")
        clients.extend(new_clients)
        if rnd % 10 == 0 or rnd == end:
            diags.append(
                {
                    "round": int(rnd),
                    "gamma": gamma,
                    "eta": spec["eta"],
                    "t": int(state.t),
                    "norm_head_update_pre_gamma": pre_head,
                    "norm_head_update": traces[-1]["norm_head_update"],
                    "norm_backbone": traces[-1]["norm_backbone"],
                    "finite": True,
                }
            )
        if dest and rnd in eval_rounds:
            save_eval_state(dest, model, state, spec, rnd)
        if dest and rnd in full_rounds:
            save_full(dest, model, state, spec, rnd, init_theta, init_named)
        _emit(rnd)
        if rnd % 50 == 0:
            print(f"progress {spec['run_id']} round {rnd}", flush=True)
    return rows, clients, diags, traces
