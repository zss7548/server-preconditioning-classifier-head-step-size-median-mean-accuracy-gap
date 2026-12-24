import torch

import gate_lib as gate
import mechA_lib as mech
import pv_lib as pv
from aggregators import coordinate_median, umean
from model import flatten_params, load_params
from phaseE_lib import create_vary_model, install_vary_all
from server import initial_state
from train import evaluate

HEAD = frozenset({"fc2.weight", "fc2.bias"})

class HeadLRFault(RuntimeError):
    def __init__(self, round_idx, stage, detail):
        super().__init__(f"{stage} at round {int(round_idx)}: {detail}")
        self.round_idx = int(round_idx)
        self.stage = stage
        self.detail = detail

def _finite_tensor(tensor):
    return bool(torch.isfinite(tensor).all().item())

def _snapshot_state(state):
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

def candidate_update(m_hat, v_hat, tau, eps, slices, method, gamma):
    method = str(method)
    if method not in ("L", "H"):
        raise RuntimeError(method)
    gamma = float(gamma)
    eff = torch.zeros_like(m_hat)
    for name, start, end in slices:
        piece_m = m_hat[start:end]
        piece_v = v_hat[start:end]
        if method == "L" or name not in HEAD:
            denom = torch.sqrt(piece_v.mean()) + float(eps)
        else:
            denom = torch.sqrt(piece_v) + float(eps)
        update = float(tau) * piece_m / denom
        if name in HEAD and gamma != 1.0:
            update = (gamma * update.detach().to(dtype=torch.float64)).to(dtype=update.dtype)
        eff[start:end] = update
    return eff

def apply_headlr_step(state, g, step, slices, method, gamma, rnd):
    if not _finite_tensor(g) or not _finite_tensor(g * g):
        raise HeadLRFault(rnd, "NONFINITE_G", "g or g^2 is not finite")
    snap = _snapshot_state(state)
    state.beta1 = 0.0
    state.tau = float(step)
    state.eps = pv.EPS
    try:
        if float(gamma) == 1.0 and method == "L":
            eff, theta_before = mech.layer_rms_step(state, g, step, slices)
        elif float(gamma) == 1.0 and method == "H":
            eff, theta_before = mech.hybrid_rms_step(state, g, step, slices, HEAD)
        else:
            m_hat, v_hat = mech.adam_beta1_zero(state, g)
            if not (_finite_tensor(state.v) and _finite_tensor(v_hat)):
                raise HeadLRFault(rnd, "NONFINITE_MOMENT", "v or vhat is not finite")
            eff = candidate_update(m_hat, v_hat, step, state.eps, slices, method, gamma)
            if not _finite_tensor(eff):
                raise HeadLRFault(rnd, "NONFINITE_EFF", "server update is not finite")
            theta_before = state.theta.detach().clone()
            state.theta = theta_before + eff
        if not (_finite_tensor(eff) and _finite_tensor(state.theta)):
            raise HeadLRFault(rnd, "NONFINITE_THETA", "theta or update is not finite")
    except HeadLRFault:
        _restore_state(state, snap)
        raise
    return eff, theta_before

def _diag_row(eff, slices, gamma, step, state, rnd):
    spans = {name: (start, end) for name, start, end in slices}
    ws, we = spans["fc2.weight"]
    bs, be = spans["fc2.bias"]
    head = torch.zeros_like(eff)
    head[ws:we] = eff[ws:we]
    head[bs:be] = eff[bs:be]
    nonhead = eff - head
    return {
        "round": int(rnd),
        "gamma": float(gamma),
        "eta": float(step),
        "t": int(state.t),
        "norm_head_w": float(torch.linalg.vector_norm(eff[ws:we]).item()),
        "norm_head_b": float(torch.linalg.vector_norm(eff[bs:be]).item()),
        "norm_nonhead": float(torch.linalg.vector_norm(nonhead).item()),
        "finite": bool(_finite_tensor(eff) and _finite_tensor(state.theta) and _finite_tensor(state.v)),
    }

def _observe(model, pack, rnd, phase):
    probe, _probe_acc = evaluate(model, pack.x_probe, pack.y_probe, 500)
    val_loss = val_acc = None
    test_loss = test_acc = None
    if rnd == 0 or (rnd > 0 and rnd % 10 == 0):
        val_loss, val_acc = evaluate(model, pack.x_val, pack.y_val, 500)
        if phase == "confirm":
            test_loss, test_acc = evaluate(model, pack.x_test, pack.y_test, 500)
    return probe, val_loss, val_acc, test_loss, test_acc

def run_headlr(spec, pack, device, resume=None, on_round=None):
    phase = spec["phase"]
    if phase in ("dev", "smoke") and getattr(pack, "test_loaded", True):
        raise RuntimeError(f"{phase} loaded the test set")
    if phase == "confirm" and not getattr(pack, "test_loaded", False):
        raise RuntimeError("confirm pack has no test split")
    full_seed = int(spec["full_seed"])
    install_vary_all(full_seed)
    cfg = pv.make_cfg(spec["step"], spec["end"])
    cfg["local"]["lr"] = float(spec["local_lr"])
    cfg["server"]["beta1"] = 0.0
    model = create_vary_model(device, full_seed)
    state = initial_state(flatten_params(model), cfg)
    state.eps = pv.EPS
    state.beta1 = 0.0
    slices = gate.param_slices(model)
    named = dict(model.named_parameters())
    if tuple(named["fc2.weight"].shape) != (10, 128) or tuple(named["fc2.bias"].shape) != (10,):
        raise RuntimeError("classification head is not fc2 [10, 128] and [10]")
    start_rnd = 0
    if resume is not None:
        state.theta = resume["theta"].to(device=device, dtype=torch.float32)
        state.m = resume["m"].to(device=device, dtype=torch.float32)
        state.v = resume["v"].to(device=device, dtype=torch.float32)
        state.t = int(resume["t"])
        start_rnd = int(resume["round"])
        if state.t != start_rnd:
            raise RuntimeError(f"checkpoint t {state.t} does not match round {start_rnd}")
    load_params(model, state.theta)
    rows = []
    clients = []
    diags = []
    if resume is None:
        observed = _observe(model, pack, 0, phase)
        if not all(mech._finite(v) for v in observed):
            raise HeadLRFault(0, "NONFINITE_EVAL", "round 0 evaluation is not finite")
        probe, val_loss, val_acc, test_loss, test_acc = observed
        row = {
            "round": 0,
            "probe_loss": float(probe),
            "val_loss": None if val_loss is None else float(val_loss),
            "val_acc": None if val_acc is None else float(val_acc),
        }
        if phase == "confirm":
            row["test_loss"] = None if test_loss is None else float(test_loss)
            row["test_acc"] = None if test_acc is None else float(test_acc)
        rows.append(row)
        if on_round is not None:
            on_round(0, state, rows, clients, diags)
    for rnd in range(start_rnd + 1, int(spec["end"]) + 1):
        parts, records, steps = pv._one_round(model, pack, cfg, state, rnd, full_seed, "E", None)
        if spec["agg"] == "cwmed":
            g = coordinate_median(parts)
        elif spec["agg"] == "umean":
            g = umean(parts)
        else:
            raise RuntimeError(spec["agg"])
        eff, _theta_before = apply_headlr_step(
            state, g, spec["step"], slices, spec["method"], spec["gamma"], rnd
        )
        load_params(model, state.theta)
        observed = _observe(model, pack, rnd, phase)
        if not all(mech._finite(v) for v in observed):
            raise HeadLRFault(rnd, "NONFINITE_EVAL", "evaluation is not finite")
        probe, val_loss, val_acc, test_loss, test_acc = observed
        row = {
            "round": int(rnd),
            "probe_loss": float(probe),
            "val_loss": None if val_loss is None else float(val_loss),
            "val_acc": None if val_acc is None else float(val_acc),
        }
        if phase == "confirm":
            row["test_loss"] = None if test_loss is None else float(test_loss)
            row["test_acc"] = None if test_acc is None else float(test_acc)
        rows.append(row)
        clients.extend(mech.client_rows(rnd, records, steps, cfg["local"]["lr"]))
        record_round = rnd % 10 == 0 or (phase == "smoke" and rnd == int(spec["end"]))
        if spec.get("record_diag") and record_round:
            diags.append(_diag_row(eff, slices, spec["gamma"], spec["step"], state, rnd))
        if on_round is not None:
            on_round(rnd, state, rows, clients, diags)
        if rnd % 50 == 0 and phase != "smoke":
            print(f"progress {spec['run_id']} round {rnd}", flush=True)
    return rows, clients, diags
