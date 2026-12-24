import torch

import gate_lib as gate
import mechA_lib as mech
import pv_lib as pv
from aggregators import coordinate_median, umean
from m5_keys import gamma_float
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

def _range_text(tensor):
    finite = tensor[torch.isfinite(tensor)]
    if finite.numel() == 0:
        return "no finite values"
    return f"min={float(finite.min().item())} max={float(finite.max().item())}"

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

def candidate_update(m_hat, v_hat, tau, eps, slices, method, gamma, rnd):
    if method not in ("L", "H"):
        raise RuntimeError(method)
    if not isinstance(gamma, str):
        raise RuntimeError("gamma must be a whitelist string")
    factor = gamma_float(gamma)
    eff = torch.zeros_like(m_hat)
    for name, start, end in slices:
        piece_m = m_hat[start:end]
        piece_v = v_hat[start:end]
        if method == "L" or name not in HEAD:
            denom = torch.sqrt(piece_v.mean()) + float(eps)
        else:
            denom = torch.sqrt(piece_v) + float(eps)
        if not _finite_tensor(denom):
            raise HeadLRFault(rnd, "NONFINITE_DENOM", f"{name} {_range_text(denom)}")
        update = float(tau) * piece_m / denom
        if name in HEAD and gamma != "1.00":
            update = (factor * update.detach().to(dtype=torch.float64)).to(dtype=update.dtype)
        eff[start:end] = update
    return eff

def apply_headlr_step(state, g, step, slices, method, gamma, rnd):
    if not _finite_tensor(g) or not _finite_tensor(g * g):
        raise HeadLRFault(rnd, "NONFINITE_G", f"g or g^2 is not finite; g {_range_text(g)}")
    snap = _snapshot_state(state)
    state.beta1 = 0.0
    state.tau = float(step)
    state.eps = pv.EPS
    try:
        if gamma == "1.00" and method == "L":
            eff, theta_before = mech.layer_rms_step(state, g, step, slices)
        elif gamma == "1.00" and method == "H":
            eff, theta_before = mech.hybrid_rms_step(state, g, step, slices, HEAD)
        else:
            m_hat, v_hat = mech.adam_beta1_zero(state, g)
            if not (_finite_tensor(state.v) and _finite_tensor(v_hat)):
                raise HeadLRFault(rnd, "NONFINITE_MOMENT", f"v {_range_text(state.v)}")
            eff = candidate_update(m_hat, v_hat, step, state.eps, slices, method, gamma, rnd)
            if not _finite_tensor(eff):
                raise HeadLRFault(rnd, "NONFINITE_EFF", f"server update {_range_text(eff)}")
            theta_before = state.theta.detach().clone()
            state.theta = theta_before + eff
        if int(state.t) != int(snap["t"]) + 1:
            raise HeadLRFault(rnd, "MOMENT_COUNT", f"t moved from {snap['t']} to {state.t}")
        if not (_finite_tensor(eff) and _finite_tensor(state.theta)):
            raise HeadLRFault(rnd, "NONFINITE_THETA", f"theta {_range_text(state.theta)}")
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
        "gamma": gamma,
        "eta": step if isinstance(step, str) else float(step),
        "t": int(state.t),
        "norm_head_w": float(torch.linalg.vector_norm(eff[ws:we]).item()),
        "norm_head_b": float(torch.linalg.vector_norm(eff[bs:be]).item()),
        "norm_nonhead": float(torch.linalg.vector_norm(nonhead).item()),
        "finite": bool(_finite_tensor(eff) and _finite_tensor(state.theta) and _finite_tensor(state.v)),
    }

def _observe(model, pack, rnd):
    probe, _probe_acc = evaluate(model, pack.x_probe, pack.y_probe, 500)
    val_loss = val_acc = None
    if rnd == 0 or (rnd > 0 and rnd % 10 == 0):
        val_loss, val_acc = evaluate(model, pack.x_val, pack.y_val, 500)
    return probe, val_loss, val_acc

def run_headlr(spec, pack, device, on_round=None):
    phase = spec["phase"]
    if phase not in ("dev", "smoke"):
        raise RuntimeError(f"{phase} is not a dev or smoke run")
    if getattr(pack, "test_loaded", True):
        raise RuntimeError(f"{phase} loaded the test set")
    gamma = spec["gamma"]
    if not isinstance(gamma, str):
        raise RuntimeError("gamma must stay a whitelist string inside the trainer")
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
    load_params(model, state.theta)
    rows = []
    clients = []
    diags = []
    observed = _observe(model, pack, 0)
    if not all(mech._finite(v) for v in observed):
        raise HeadLRFault(0, "NONFINITE_EVAL", "round 0 evaluation is not finite")
    probe, val_loss, val_acc = observed
    rows.append({
        "round": 0,
        "probe_loss": float(probe),
        "val_loss": None if val_loss is None else float(val_loss),
        "val_acc": None if val_acc is None else float(val_acc),
    })
    if on_round is not None:
        on_round(0, state, rows, clients, diags)
    for rnd in range(1, int(spec["end"]) + 1):
        try:
            parts, records, steps = pv._one_round(model, pack, cfg, state, rnd, full_seed, "E", None)
        except RuntimeError as exc:
            if str(exc).startswith("NONFINITE_LOCAL_LOSS"):
                raise HeadLRFault(rnd, "NONFINITE_LOCAL_LOSS", str(exc)) from exc
            raise
        for item in records:
            if item["norm_delta"] != item["norm_delta"] or item["norm_delta"] in (float("inf"), float("-inf")):
                raise HeadLRFault(rnd, "NONFINITE_LOCAL_DELTA", f"client {item['client_id']}")
        if spec["agg"] == "cwmed":
            g = coordinate_median(parts)
        elif spec["agg"] == "umean":
            g = umean(parts)
        else:
            raise RuntimeError(spec["agg"])
        eff, _theta_before = apply_headlr_step(
            state, g, spec["step"], slices, spec["method"], gamma, rnd
        )
        load_params(model, state.theta)
        observed = _observe(model, pack, rnd)
        if not all(mech._finite(v) for v in observed):
            raise HeadLRFault(rnd, "NONFINITE_EVAL", "evaluation is not finite")
        probe, val_loss, val_acc = observed
        rows.append({
            "round": int(rnd),
            "probe_loss": float(probe),
            "val_loss": None if val_loss is None else float(val_loss),
            "val_acc": None if val_acc is None else float(val_acc),
        })
        clients.extend(mech.client_rows(rnd, records, steps, cfg["local"]["lr"]))
        record_round = rnd % 10 == 0 or (phase == "smoke" and rnd == int(spec["end"]) and rnd % 10 != 0)
        if spec.get("record_diag") and record_round:
            diags.append(_diag_row(eff, slices, gamma, spec["step"], state, rnd))
        if on_round is not None:
            on_round(rnd, state, rows, clients, diags)
        if rnd % 50 == 0 and phase != "smoke":
            print(f"progress {spec['run_id']} round {rnd}", flush=True)
    return rows, clients, diags
