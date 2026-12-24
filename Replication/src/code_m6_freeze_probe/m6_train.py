import hashlib
from pathlib import Path

import torch

import gate_lib as gate
import mechA_lib as mech
import pv_lib as pv
from aggregators import coordinate_median, umean
from m6_keys import ZERO, gamma_float
from model import flatten_params, load_params
from phaseE_lib import create_vary_model, install_vary_all
from server import initial_state
from train import evaluate

HEAD = frozenset({"fc2.weight", "fc2.bias"})
SNAP_ROUNDS = {0, 100, 300, 500}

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

def _head_span(slices):
    spans = {name: (start, end) for name, start, end in slices}
    return spans["fc2.weight"], spans["fc2.bias"]

def _head_norm(vector, slices):
    total = vector.new_zeros(())
    for name, start, end in slices:
        if name in HEAD:
            piece = vector[start:end]
            total = total + torch.sum(piece * piece)
    return float(torch.sqrt(total).item())

def _zero_head(eff, theta, init_theta, slices):
    for name, start, end in slices:
        if name in HEAD:
            eff[start:end] = 0
            theta[start:end].copy_(init_theta[start:end])

def _head_equal(theta, init_theta, slices):
    for name, start, end in slices:
        if name in HEAD and not torch.equal(theta[start:end], init_theta[start:end]):
            return False
    return True

def candidate_update(m_hat, v_hat, tau, eps, slices, method, gamma, rnd):
    if method not in ("L", "H"):
        raise RuntimeError(method)
    if not isinstance(gamma, str):
        raise RuntimeError("gamma must be a whitelist string")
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
        if name in HEAD and gamma == ZERO:
            update = torch.zeros_like(update)
        elif name in HEAD and gamma != "1.00":
            factor = gamma_float(gamma)
            update = (factor * update.detach().to(dtype=torch.float64)).to(dtype=update.dtype)
        eff[start:end] = update
    return eff

def apply_headlr_step(state, g, step, slices, method, gamma, rnd, freeze_mode="normal", init_theta=None):
    if not isinstance(gamma, str):
        raise RuntimeError("gamma must be a whitelist string")
    if gamma == ZERO and freeze_mode not in ("normal", "sf", "ff"):
        raise RuntimeError(freeze_mode)
    if not _finite_tensor(g) or not _finite_tensor(g * g):
        raise HeadLRFault(rnd, "NONFINITE_G", f"g or g^2 is not finite; g {_range_text(g)}")
    snap = {
        "theta": state.theta.detach().clone(),
        "m": state.m.detach().clone(),
        "v": state.v.detach().clone(),
        "t": int(state.t),
    }
    state.beta1 = 0.0
    state.tau = float(step)
    state.eps = pv.EPS
    try:
        if gamma == "1.00" and freeze_mode == "normal" and method == "L":
            eff, theta_before = mech.layer_rms_step(state, g, step, slices)
        elif gamma == "1.00" and freeze_mode == "normal" and method == "H":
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
        if freeze_mode in ("sf", "ff") or gamma == ZERO:
            if init_theta is None:
                raise RuntimeError("frozen head update needs the initialization")
            _zero_head(eff, state.theta, init_theta, slices)
        if int(state.t) != int(snap["t"]) + 1:
            raise HeadLRFault(rnd, "MOMENT_COUNT", f"t moved from {snap['t']} to {state.t}")
        if not (_finite_tensor(eff) and _finite_tensor(state.theta)):
            raise HeadLRFault(rnd, "NONFINITE_THETA", f"theta {_range_text(state.theta)}")
        if freeze_mode in ("sf", "ff") and not _head_equal(state.theta, init_theta, slices):
            raise HeadLRFault(rnd, "HEAD_MOVED", "frozen classification head left initialization")
    except HeadLRFault:
        state.theta = snap["theta"]
        state.m = snap["m"]
        state.v = snap["v"]
        state.t = int(snap["t"])
        raise
    return eff, theta_before

def _install_ff(init_named):
    import train as train_mod

    inner = train_mod.local_train

    def local(model, pack, cid, round_idx, cfg):
        for name, param in model.named_parameters():
            if name in HEAD:
                param.requires_grad_(False)
                param.data.copy_(init_named[name].to(device=param.device, dtype=param.dtype))
        n_done = inner(model, pack, cid, round_idx, cfg)
        for name, param in model.named_parameters():
            if name in HEAD:
                param.data.copy_(init_named[name].to(device=param.device, dtype=param.dtype))
                param.requires_grad_(True)
        return n_done

    train_mod.local_train = local

def _snapshot(dest, model, spec, rnd):
    payload = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    raw = b"".join(payload[name].numpy().tobytes() for name in payload)
    blob = {
        "state_dict": payload,
        "names": list(payload),
        "round": int(rnd),
        "run_id": spec["run_id"],
        "full_seed": int(spec["full_seed"]),
        "method": spec["method"],
        "agg": spec["agg"],
        "gamma": spec["gamma"],
        "freeze_mode": spec["freeze_mode"],
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    path = Path(dest) / "checkpoints" / f"round_{int(rnd):04d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, path)
    (path.with_suffix(".sha256")).write_text(blob["sha256"] + "\n", encoding="utf-8")

def _nonhead_norm(vector, slices):
    kept = vector.detach().clone()
    for name, start, end in slices:
        if name in HEAD:
            kept[start:end] = 0
    return float(torch.linalg.vector_norm(kept).item())

def _trace_row(rnd, g, eff, theta, init_theta, slices, client_heads, freeze_mode):
    theta_cpu = theta.detach().cpu().contiguous()
    return {
        "round": int(rnd),
        "norm_g_head": _head_norm(g, slices),
        "norm_head_update": _head_norm(eff, slices),
        "norm_backbone": _nonhead_norm(eff, slices),
        "head_disp_init": _head_norm(theta - init_theta, slices),
        "head_equal_init": bool(_head_equal(theta, init_theta, slices)),
        "max_client_head_disp": max(client_heads) if client_heads else 0.0,
        "mean_client_head_disp": (sum(client_heads) / len(client_heads)) if client_heads else 0.0,
        "theta_sha256": hashlib.sha256(theta_cpu.numpy().tobytes()).hexdigest(),
        "freeze_mode": freeze_mode,
    }

def _diag_row(eff, slices, gamma, step, state, rnd, theta, init_theta):
    (ws, we), (bs, be) = _head_span(slices)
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
        "head_disp_init": _head_norm(theta - init_theta, slices),
        "finite": bool(_finite_tensor(eff) and _finite_tensor(state.theta) and _finite_tensor(state.v)),
    }

def _observe(model, pack, rnd):
    probe, _probe_acc = evaluate(model, pack.x_probe, pack.y_probe, 500)
    val_loss = val_acc = None
    if rnd == 0 or (rnd > 0 and rnd % 10 == 0):
        val_loss, val_acc = evaluate(model, pack.x_val, pack.y_val, 500)
    return probe, val_loss, val_acc

def run_m6(spec, pack, device, on_round=None):
    phase = spec["phase"]
    if phase not in ("dev", "smoke", "replay"):
        raise RuntimeError(f"{phase} is not authorized")
    if getattr(pack, "test_loaded", True):
        raise RuntimeError(f"{phase} loaded the test set")
    gamma = spec["gamma"]
    freeze_mode = spec["freeze_mode"]
    if not isinstance(gamma, str) or freeze_mode not in ("normal", "sf", "ff"):
        raise RuntimeError("gamma string or freeze_mode is invalid")
    full_seed = int(spec["full_seed"])
    install_vary_all(full_seed)
    cfg = pv.make_cfg(float(spec["step"]) if not isinstance(spec["step"], str) else float(__import__("decimal").Decimal(spec["step"])), spec["end"])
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
    if sum(param.numel() for param in model.parameters()) != 268746:
        raise RuntimeError("parameter count left 268746")
    load_params(model, state.theta)
    init_theta = state.theta.detach().clone()
    init_named = {name: param.detach().cpu().clone() for name, param in model.named_parameters() if name in HEAD}
    if freeze_mode == "ff":
        _install_ff(init_named)
    rows, clients, diags, traces = [], [], [], []
    dest = spec.get("dest")
    if dest and (0 in SNAP_ROUNDS or phase == "smoke"):
        _snapshot(dest, model, spec, 0)

    def _emit(rnd):
        if on_round is not None:
            on_round(rnd, state, rows, clients, diags, traces)

    observed = _observe(model, pack, 0)
    if not all(mech._finite(value) for value in observed):
        raise HeadLRFault(0, "NONFINITE_EVAL", "round 0 evaluation is not finite")
    probe, val_loss, val_acc = observed
    rows.append({
        "round": 0,
        "probe_loss": float(probe),
        "val_loss": None if val_loss is None else float(val_loss),
        "val_acc": None if val_acc is None else float(val_acc),
    })
    _emit(0)
    for rnd in range(1, int(spec["end"]) + 1):
        try:
            parts, records, steps = pv._one_round(model, pack, cfg, state, rnd, full_seed, "E", None)
        except RuntimeError as exc:
            if str(exc).startswith("NONFINITE_LOCAL_LOSS"):
                raise HeadLRFault(rnd, "NONFINITE_LOCAL_LOSS", str(exc)) from exc
            raise
        client_heads = []
        for item, part in zip(records, parts):
            if item["norm_delta"] != item["norm_delta"] or item["norm_delta"] in (float("inf"), float("-inf")):
                raise HeadLRFault(rnd, "NONFINITE_LOCAL_DELTA", f"client {item['client_id']}")
            client_heads.append(_head_norm(part[2], slices))
            item["head_disp_norm"] = client_heads[-1]
        if freeze_mode == "ff" and any(value != 0.0 for value in client_heads):
            raise HeadLRFault(rnd, "FF_HEAD_MOVED", "a frozen client head displacement is not zero")
        if spec["agg"] == "cwmed":
            g = coordinate_median(parts)
        elif spec["agg"] == "umean":
            g = umean(parts)
        else:
            raise RuntimeError(spec["agg"])
        eff, _theta_before = apply_headlr_step(
            state, g, cfg["server"]["tau"], slices, spec["method"], gamma, rnd, freeze_mode, init_theta
        )
        load_params(model, state.theta)
        observed = _observe(model, pack, rnd)
        if not all(mech._finite(value) for value in observed):
            raise HeadLRFault(rnd, "NONFINITE_EVAL", "evaluation is not finite")
        probe, val_loss, val_acc = observed
        rows.append({
            "round": int(rnd),
            "probe_loss": float(probe),
            "val_loss": None if val_loss is None else float(val_loss),
            "val_acc": None if val_acc is None else float(val_acc),
        })
        traces.append(_trace_row(rnd, g, eff, state.theta, init_theta, slices, client_heads, freeze_mode))
        clients.extend(mech.client_rows(rnd, records, steps, cfg["local"]["lr"]))
        for row, head_value in zip(clients[-len(records):], client_heads):
            row["head_disp_norm"] = head_value
        record_diag = rnd % 10 == 0 or (phase == "smoke" and rnd == int(spec["end"]) and rnd % 10 != 0)
        if spec.get("record_diag") and record_diag:
            diags.append(_diag_row(eff, slices, gamma, spec["step"], state, rnd, state.theta, init_theta))
        if dest and (rnd in SNAP_ROUNDS or (phase == "smoke" and rnd == int(spec["end"]))):
            _snapshot(dest, model, spec, rnd)
        _emit(rnd)
        if rnd % 50 == 0 and phase != "smoke":
            print(f"progress {spec['run_id']} round {rnd}", flush=True)
    return rows, clients, diags, traces
