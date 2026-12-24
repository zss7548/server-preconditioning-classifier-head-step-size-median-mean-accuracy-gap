import hashlib
import os
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import gate_lib as gate
import mechA_lib as mech
import pv_lib as pv
from aggregators import coordinate_median, umean
from derive import derive
from m7_keys import dec_text
from model import flatten_params, load_params
from phaseE_lib import create_vary_model, install_vary_all
from server import initial_state
from train import evaluate

HEADS = {
    "smallcnn": frozenset({"fc2.weight", "fc2.bias"}),
    "rn8gn": frozenset({"fc.weight", "fc.bias"}),
}

class M7Fault(RuntimeError):
    def __init__(self, round_idx, stage, detail):
        super().__init__(f"{stage} at round {int(round_idx)}: {detail}")
        self.round_idx = int(round_idx)
        self.stage = stage
        self.detail = detail

def _finite(tensor):
    return bool(torch.isfinite(tensor).all().item())

def _head_norm(vector, slices, head):
    total = vector.new_zeros(())
    for name, start, end in slices:
        if name in head:
            piece = vector[start:end]
            total = total + torch.sum(piece * piece)
    return float(torch.sqrt(total).item())

def _nonhead_norm(vector, slices, head):
    kept = vector.detach().clone()
    for name, start, end in slices:
        if name in head:
            kept[start:end] = 0
    return float(torch.linalg.vector_norm(kept).item())

def _zero_head(eff, theta, init_theta, slices, head):
    for name, start, end in slices:
        if name in head:
            eff[start:end] = 0
            theta[start:end].copy_(init_theta[start:end])

def _head_equal(theta, init_theta, slices, head):
    for name, start, end in slices:
        if name in head and not torch.equal(theta[start:end], init_theta[start:end]):
            return False
    return True

def candidate_update(m_hat, v_hat, tau, eps, slices, method, gamma, rnd, head):
    if method not in ("L", "H") or not isinstance(gamma, str):
        raise RuntimeError("bad candidate")
    eff = torch.zeros_like(m_hat)
    for name, start, end in slices:
        piece_m = m_hat[start:end]
        piece_v = v_hat[start:end]
        if method == "L" or name not in head:
            denom = torch.sqrt(piece_v.mean()) + float(eps)
        else:
            denom = torch.sqrt(piece_v) + float(eps)
        if not _finite(denom):
            raise M7Fault(rnd, "NONFINITE_DENOM", name)
        update = float(tau) * piece_m / denom
        if name in head and gamma == "0":
            update = torch.zeros_like(update)
        elif name in head and gamma != "1.00":
            factor = float(dec_text(gamma))
            update = (factor * update.detach().to(dtype=torch.float64)).to(dtype=update.dtype)
        eff[start:end] = update
    return eff

def apply_step(state, g, step, slices, method, gamma, rnd, freeze_mode, init_theta, head):
    if not isinstance(gamma, str):
        raise RuntimeError("gamma must be a string")
    if not _finite(g) or not _finite(g * g):
        raise M7Fault(rnd, "NONFINITE_G", "aggregate is not finite")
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
            if "fc.weight" in head:
                state.beta1 = 0.0
                state.tau = float(step)
                state.eps = pv.EPS
                eff, theta_before = mech.partition_hybrid_step(state, g, step, slices, head)
            else:
                eff, theta_before = mech.hybrid_rms_step(state, g, step, slices, head)
        else:
            m_hat, v_hat = mech.adam_beta1_zero(state, g)
            if not (_finite(state.v) and _finite(v_hat)):
                raise M7Fault(rnd, "NONFINITE_MOMENT", "moment is not finite")
            eff = candidate_update(m_hat, v_hat, step, state.eps, slices, method, gamma, rnd, head)
            if not _finite(eff):
                raise M7Fault(rnd, "NONFINITE_EFF", "update is not finite")
            theta_before = state.theta.detach().clone()
            state.theta = theta_before + eff
        if freeze_mode in ("sf", "ff") or gamma == "0":
            if init_theta is None:
                raise RuntimeError("frozen head needs the initialization")
            _zero_head(eff, state.theta, init_theta, slices, head)
        if int(state.t) != int(snap["t"]) + 1:
            raise M7Fault(rnd, "MOMENT_COUNT", f"t {snap['t']} -> {state.t}")
        if not (_finite(eff) and _finite(state.theta)):
            raise M7Fault(rnd, "NONFINITE_THETA", "theta is not finite")
        if freeze_mode in ("sf", "ff") and not _head_equal(state.theta, init_theta, slices, head):
            raise M7Fault(rnd, "HEAD_MOVED", "global head left initialization")
    except M7Fault:
        state.theta = snap["theta"]
        state.m = snap["m"]
        state.v = snap["v"]
        state.t = int(snap["t"])
        raise
    return eff, theta_before

def _install_ff(init_named, head):
    import train as train_mod

    inner = train_mod.local_train

    def local(model, pack, cid, round_idx, cfg):
        for name, param in model.named_parameters():
            if name in head:
                param.requires_grad_(False)
                param.data.copy_(init_named[name].to(device=param.device, dtype=param.dtype))
        n_done = inner(model, pack, cid, round_idx, cfg)
        for name, param in model.named_parameters():
            if name in head:
                param.data.copy_(init_named[name].to(device=param.device, dtype=param.dtype))
                param.requires_grad_(True)
        return n_done

    train_mod.local_train = local

def _install_rho(rho, head, full_seed):
    import train as train_mod

    factor = float(dec_text(rho))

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
                if not torch.isfinite(loss.detach()):
                    raise RuntimeError(f"NONFINITE_LOCAL_LOSS round={int(round_idx)} client={int(cid)}")
                loss.backward()
                for name, param in model.named_parameters():
                    if name in head and param.grad is not None:
                        param.grad.mul_(factor)
                opt.step()
        model.zero_grad(set_to_none=True)
        return n

    train_mod.local_train = local

def _rng_blob():
    blob = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        blob["cuda"] = torch.cuda.get_rng_state_all()
    return blob

def _restore_rng(blob):
    if not blob:
        return
    torch.set_rng_state(blob["torch"])
    np.random.set_state(blob["numpy"])
    if blob.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(blob["cuda"])

def save_checkpoint(dest, model, state, spec, rnd, init_theta, init_named):
    payload = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    raw = b"".join(payload[name].numpy().tobytes() for name in payload)
    blob = {
        "state_dict": payload,
        "names": list(payload),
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
        "method_key": spec["method_key"],
        "agg": spec["agg"],
        "eta": spec["eta"],
        "gamma": spec["gamma"],
        "rho": spec["rho"],
        "freeze_mode": spec["freeze_mode"],
        "model": spec["model"],
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    path = Path(dest) / "checkpoints" / f"round_{int(rnd):04d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, path)
    path.with_suffix(".sha256").write_text(blob["sha256"] + "\n", encoding="utf-8")
    return path

def _guard_eval(fn):
    rng = _rng_blob()
    try:
        return fn()
    finally:
        _restore_rng(rng)

def _observe(model, pack, rnd, want_test):
    probe, _acc = _guard_eval(lambda: evaluate(model, pack.x_probe, pack.y_probe, 500))
    val_loss = val_acc = test_loss = test_acc = None
    if rnd == 0 or rnd % 10 == 0:
        val_loss, val_acc = _guard_eval(lambda: evaluate(model, pack.x_val, pack.y_val, 500))
        if want_test:
            test_loss, test_acc = _guard_eval(lambda: evaluate(model, pack.x_test, pack.y_test, 500))
    return probe, val_loss, val_acc, test_loss, test_acc

def _metric(rnd, observed, want_test):
    probe, val_loss, val_acc, test_loss, test_acc = observed
    row = {
        "round": int(rnd),
        "probe_loss": float(probe),
        "val_loss": None if val_loss is None else float(val_loss),
        "val_acc": None if val_acc is None else float(val_acc),
    }
    if want_test:
        row["test_loss"] = None if test_loss is None else float(test_loss)
        row["test_acc"] = None if test_acc is None else float(test_acc)
    return row

def run_m7(spec, pack, device, on_round=None, resume_path=None):
    phase = spec["phase"]
    if phase not in ("confirm", "smoke", "check"):
        raise RuntimeError(phase)
    want_test = phase == "confirm" or bool(spec.get("eval_test"))
    if want_test and os.environ.get("M7_CONFIRM_TEST") != "1":
        raise RuntimeError("test evaluation needs the explicit M7 lock")
    if want_test and not getattr(pack, "test_loaded", False):
        raise RuntimeError("confirm pack did not load the test split")
    if not want_test and getattr(pack, "test_loaded", False):
        raise RuntimeError("non-confirm pack loaded the test split")
    model_name = spec["model"]
    head = HEADS[model_name]
    os.environ["HEAD_MODEL"] = model_name
    full_seed = int(spec["full_seed"])
    install_vary_all(full_seed)
    cfg = pv.make_cfg(float(dec_text(spec["eta"])), int(spec["end"]))
    cfg["local"]["lr"] = float(dec_text(spec["local_lr"]))
    cfg["server"]["beta1"] = 0.0
    gamma = spec["gamma"]
    freeze_mode = spec["freeze_mode"]
    rho = spec["rho"]
    if rho == "0" and freeze_mode != "ff":
        raise RuntimeError("rho 0 must use the FF local path")
    if rho == "1" and freeze_mode == "ff":
        raise RuntimeError("rho 1 cannot use the FF local path")
    rows, clients, diags, traces = [], [], [], []
    dest = spec.get("dest")
    snap_rounds = set(spec.get("snap_rounds") or [0, 500])

    if resume_path:
        blob = torch.load(resume_path, map_location="cpu", weights_only=False)
        if int(blob["round"]) != int(spec["start_round"]):
            raise RuntimeError("resume round does not match the plan")
        if int(blob["t"]) != int(blob["round"]):
            raise RuntimeError("resume step count does not match the round")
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
    named = dict(model.named_parameters())
    missing = [name for name in head if name not in named]
    if missing:
        raise RuntimeError(f"missing head parameters {missing}")
    slices = gate.param_slices(model)
    if freeze_mode == "ff" or rho == "0":
        _install_ff(init_named, head)
    elif rho != "1":
        _install_rho(rho, head, full_seed)
    if dest and start == 0 and 0 in snap_rounds:
        save_checkpoint(dest, model, state, spec, 0, init_theta, init_named)

    def _emit(rnd):
        if on_round is not None:
            on_round(rnd, state, rows, clients, diags, traces)

    if start == 0:
        observed = _observe(model, pack, 0, want_test)
        if not all(mech._finite(value) for value in observed):
            raise M7Fault(0, "NONFINITE_EVAL", "round 0")
        rows.append(_metric(0, observed, want_test))
        _emit(0)
    for rnd in range(start + 1, int(spec["end"]) + 1):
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
        if (freeze_mode == "ff" or rho == "0") and any(value != 0.0 for value in client_heads):
            raise M7Fault(rnd, "FF_HEAD_MOVED", "client head displacement is not zero")
        if spec["agg"] == "cwmed":
            g = coordinate_median(parts)
        elif spec["agg"] == "umean":
            g = umean(parts)
        else:
            raise RuntimeError(spec["agg"])
        eff, _before = apply_step(
            state, g, cfg["server"]["tau"], slices, spec["server"], gamma, rnd, freeze_mode, init_theta, head
        )
        load_params(model, state.theta)
        observed = _observe(model, pack, rnd, want_test)
        if not all(mech._finite(value) for value in observed):
            raise M7Fault(rnd, "NONFINITE_EVAL", "evaluation is not finite")
        rows.append(_metric(rnd, observed, want_test))
        traces.append({
            "round": int(rnd),
            "norm_g_head": _head_norm(g, slices, head),
            "norm_head_update": _head_norm(eff, slices, head),
            "norm_backbone": _nonhead_norm(eff, slices, head),
            "head_equal_init": bool(_head_equal(state.theta, init_theta, slices, head)),
            "max_client_head_disp": max(client_heads),
            "seconds": None,
            "freeze_mode": freeze_mode,
            "rho": rho,
        })
        new_clients = mech.client_rows(rnd, records, steps, cfg["local"]["lr"])
        for row, head_value, record in zip(new_clients, client_heads, records):
            row["head_disp_norm"] = head_value
            if abs(float(row["cum_lr"]) - float(cfg["local"]["lr"]) * int(record["K_i"])) > 1e-8:
                raise M7Fault(rnd, "LR_STEPS", "K_i times local lr does not match")
        clients.extend(new_clients)
        if spec.get("record_diag", True) and (rnd % 10 == 0 or (phase != "confirm" and rnd == int(spec["end"]) and rnd % 10 != 0)):
            diags.append({
                "round": int(rnd),
                "gamma": gamma,
                "rho": rho,
                "eta": spec["eta"],
                "t": int(state.t),
                "norm_head_update": traces[-1]["norm_head_update"],
                "norm_backbone": traces[-1]["norm_backbone"],
                "finite": True,
            })
        if dest and rnd in snap_rounds:
            save_checkpoint(dest, model, state, spec, rnd, init_theta, init_named)
        _emit(rnd)
        if rnd % 50 == 0 and phase == "confirm":
            print(f"progress {spec['run_id']} round {rnd}", flush=True)
    return rows, clients, diags, traces
