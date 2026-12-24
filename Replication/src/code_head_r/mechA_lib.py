import json
import math
import os
import time
from pathlib import Path

import torch

import gate_lib as gate
import pv_lib as pv
from aggregators import coordinate_median, umean
from derive import derive
from model import flatten_params, load_params
from phaseE_lib import create_vary_model, install_vary_all
from server import fedadam_step, initial_state
from train import evaluate

class MechNan(RuntimeError):
    def __init__(self, round_idx):
        super().__init__(f"nan or inf at round {int(round_idx)}")
        self.round_idx = int(round_idx)

def adam_beta1_zero(state, g):
    g = g.detach()
    if g.shape != state.theta.shape or g.ndim != 1:
        raise RuntimeError("update shape does not match theta")
    state.t += 1
    t = int(state.t)
    b1 = 0.0
    b2 = state.beta2
    state.m = b1 * state.m + (1.0 - b1) * g
    state.v = b2 * state.v + (1.0 - b2) * (g * g)
    m_hat = state.m / (1.0 - b1 ** t)
    v_hat = state.v / (1.0 - b2 ** t)
    return m_hat, v_hat

def layer_rms_step(state, g, tau, slices):
    m_hat, v_hat = adam_beta1_zero(state, g)
    eff = torch.zeros_like(m_hat)
    for _name, start, end in slices:
        piece = v_hat[start:end]
        denom = torch.sqrt(piece.mean()) + state.eps
        eff[start:end] = float(tau) * m_hat[start:end] / denom
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

HYBRID_COORD = {
    "H_fc2": frozenset({"fc2.weight", "fc2.bias"}),
    "H_fc1": frozenset({"fc1.weight", "fc1.bias"}),
    "H_conv": frozenset({
        "conv1.weight", "conv1.bias", "gn1.weight", "gn1.bias",
        "conv2.weight", "conv2.bias", "gn2.weight", "gn2.bias",
    }),
}
HYBRID_SERVERS = frozenset(HYBRID_COORD)
ADAM_DIAG = frozenset({"C", "L", "G", "S3"}) | HYBRID_SERVERS

HEAD_CNN = frozenset({"fc2.weight", "fc2.bias"})
HEAD_RN = frozenset({"fc.weight", "fc.bias"})
NEW_SERVERS = frozenset({"N_head_tensornorm", "H_head_rn", "F_head_centerednorm", "R_nonhead_coord"})

class HeadStop(RuntimeError):
    def __init__(self, round_idx, detail, kind="STOP"):
        super().__init__(detail)
        self.round_idx = int(round_idx)
        self.detail = detail
        self.kind = kind

def _beta1_zero(server):
    return server in ("C", "L", "G") or server in HYBRID_SERVERS or server in NEW_SERVERS

def _partition_update(m_hat, v_hat, tau, eps, slices, coord_names):
    names = {name for name, _start, _end in slices}
    unknown = set(coord_names) - names
    if unknown:
        raise RuntimeError(f"unknown tensors: {sorted(unknown)}")
    eff = torch.zeros_like(m_hat)
    for name, start, end in slices:
        piece_v = v_hat[start:end]
        if name in coord_names:
            denom = torch.sqrt(piece_v) + eps
        else:
            denom = torch.sqrt(piece_v.mean()) + eps
        eff[start:end] = float(tau) * m_hat[start:end] / denom
    return eff

def partition_hybrid_step(state, g, tau, slices, coord_names):
    m_hat, v_hat = adam_beta1_zero(state, g)
    eff = _partition_update(m_hat, v_hat, tau, state.eps, slices, set(coord_names))
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def nonhead_coord_names(slices):
    names = [name for name, _start, _end in slices]
    if len(names) != len(set(names)):
        raise RuntimeError("duplicate parameter names")
    present = set(names)
    head = set(HEAD_CNN)
    if head != HEAD_CNN or not head <= present:
        raise RuntimeError(f"classification head is not exactly fc2, got {sorted(head & present)}")
    coord = present - head
    if head & coord or head | coord != present:
        raise RuntimeError("head and non-head do not partition the parameters")
    return coord

def nonhead_coord_step(state, g, tau, slices):
    return partition_hybrid_step(state, g, tau, slices, nonhead_coord_names(slices))

def head_norm_match_step(state, g, tau, slices, head_names):
    names = {name for name, _start, _end in slices}
    head = set(head_names)
    if not head or not head <= names:
        raise RuntimeError(f"head tensors are not a subset of the model: {sorted(head)}")
    m_hat, v_hat = adam_beta1_zero(state, g)
    eff = torch.zeros_like(m_hat)
    for name, start, end in slices:
        piece_m = m_hat[start:end]
        piece_v = v_hat[start:end]
        u_c = float(tau) * piece_m / (torch.sqrt(piece_v) + state.eps)
        u_l = float(tau) * piece_m / (torch.sqrt(piece_v.mean()) + state.eps)
        if name not in head:
            eff[start:end] = u_l
            continue
        a = torch.linalg.vector_norm(u_l.detach().to(dtype=torch.float64))
        b = torch.linalg.vector_norm(u_c.detach().to(dtype=torch.float64))
        if float(a) > 0.0:
            eff[start:end] = u_l * (float(b) / float(a))
        elif float(b) == 0.0:
            eff[start:end] = torch.zeros_like(u_l)
        else:
            raise HeadStop(int(state.t), f"{name}: layer update is 0 while coordinate update is not")
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def _rows_identical(name, flat64):
    if name == "fc2.weight":
        image = flat64.view(10, 128)
        return bool(torch.equal(image, image[:1].expand_as(image)))
    if name == "fc2.bias":
        return bool(torch.equal(flat64, flat64[:1].expand_as(flat64)))
    return False

def _project_head(name, flat64):
    if name == "fc2.weight":
        if int(flat64.numel()) != 1280:
            raise RuntimeError("fc2.weight is not [10, 128]")
        image = flat64.view(10, 128)
        q = image - image.mean(dim=0, keepdim=True)
        n = image - q
        return q.reshape(-1), n.reshape(-1)
    if name == "fc2.bias":
        if int(flat64.numel()) != 10:
            raise RuntimeError("fc2.bias is not [10]")
        q = flat64 - flat64.mean()
        return q, flat64 - q
    raise RuntimeError(f"not a classification head tensor: {name}")

def centered_norm_update(m_hat, v_hat, tau, eps, slices, head_names):
    names = {name for name, _start, _end in slices}
    head = set(head_names)
    if head != HEAD_CNN or not head <= names:
        raise RuntimeError(f"F head must be exactly fc2.weight and fc2.bias, got {sorted(head)}")
    eff = torch.zeros_like(m_hat)
    marks = []
    for name, start, end in slices:
        piece_m = m_hat[start:end]
        piece_v = v_hat[start:end]
        u_c = float(tau) * piece_m / (torch.sqrt(piece_v) + eps)
        u_l = float(tau) * piece_m / (torch.sqrt(piece_v.mean()) + eps)
        if name not in head:
            eff[start:end] = u_l
            continue
        u_c64 = u_c.detach().to(dtype=torch.float64)
        u_l64 = u_l.detach().to(dtype=torch.float64)
        q_c, n_c = _project_head(name, u_c64)
        q_l, _n_l = _project_head(name, u_l64)
        a = torch.linalg.vector_norm(q_l)
        b = torch.linalg.vector_norm(q_c)
        norm_l = torch.linalg.vector_norm(u_l64)
        ratio = float(a / max(float(norm_l), 1e-300))
        exact_common = _rows_identical(name, u_l64)
        if float(b) == 0.0:
            u_f = n_c
        elif exact_common or float(a) == 0.0:
            raise HeadStop(0, f"{name}: DEGENERATE_DIRECTION", "DEGENERATE_DIRECTION")
        elif ratio < 1e-12:
            raise HeadStop(0, f"{name}: NEAR_DEGENERATE_DIRECTION", "NEAR_DEGENERATE_DIRECTION")
        else:
            u_f = n_c + float(b) * (q_l / float(a))
        eff[start:end] = u_f.to(dtype=u_l.dtype)
        marks.append({"name": name, "a": float(a), "b": float(b), "ratio": ratio})
    return eff, marks

def head_centered_norm_step(state, g, tau, slices, head_names):
    m_hat, v_hat = adam_beta1_zero(state, g)
    try:
        eff, _marks = centered_norm_update(m_hat, v_hat, tau, state.eps, slices, head_names)
    except HeadStop as exc:
        raise HeadStop(int(state.t), exc.detail, exc.kind) from exc
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def client_rows(rnd, records, steps, local_lr):
    n_total = int(sum(item["n_i"] for item in records))
    rows = []
    lr = float(local_lr)
    for item in records:
        p_i = float(item["n_i"]) / float(n_total)
        rows.append({
            "round": int(rnd),
            "client_id": int(item["client_id"]),
            "n_i": int(item["n_i"]),
            "K_i": int(item["K_i"]),
            "last_batch": int(item["last_batch"]),
            "local_lr": lr,
            "cum_lr": lr * int(item["K_i"]),
            "norm_delta": float(item["norm_delta"]),
            "p_i": p_i,
            "a_i": float(steps[int(item["client_id"])]),
        })
    return rows

def hybrid_rms_step(state, g, tau, slices, coord_names):
    names = {name for name, _start, _end in slices}
    expected = set().union(*HYBRID_COORD.values())
    if names != expected:
        raise RuntimeError("hybrid groups do not match the parameter tensors")
    unknown = set(coord_names) - names
    if unknown:
        raise RuntimeError(f"unknown hybrid tensors: {sorted(unknown)}")
    m_hat, v_hat = adam_beta1_zero(state, g)
    eff = torch.zeros_like(m_hat)
    chosen = set(coord_names)
    for name, start, end in slices:
        piece_v = v_hat[start:end]
        if name in chosen:
            denom = torch.sqrt(piece_v) + state.eps
        else:
            denom = torch.sqrt(piece_v.mean()) + state.eps
        eff[start:end] = float(tau) * m_hat[start:end] / denom
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def global_rms_step(state, g, tau):
    m_hat, v_hat = adam_beta1_zero(state, g)
    denom = torch.sqrt(v_hat.mean()) + state.eps
    eff = float(tau) * m_hat / denom
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def _finite(value):
    if value is None:
        return True
    return math.isfinite(float(value))

def _finite_tensor(tensor):
    return bool(torch.isfinite(tensor).all().item())

def _as64(tensor):
    return tensor.detach().to(dtype=torch.float64, device="cpu").reshape(-1)

def _cos(a, b):
    a64 = _as64(a)
    b64 = _as64(b)
    na = torch.linalg.vector_norm(a64)
    nb = torch.linalg.vector_norm(b64)
    if float(na) == 0.0 or float(nb) == 0.0:
        return None
    return float(torch.dot(a64, b64) / (na * nb))

def _norm(tensor):
    return float(torch.linalg.vector_norm(_as64(tensor)))

def candidate_updates(numer, v_hat, eps, tau, slices):
    num = _as64(numer)
    vhat = _as64(v_hat)
    coord = float(tau) * num / (torch.sqrt(vhat) + float(eps))
    layer = torch.empty_like(coord)
    for _name, start, end in slices:
        piece = vhat[start:end]
        denom = torch.sqrt(piece.mean()) + float(eps)
        layer[start:end] = float(tau) * num[start:end] / denom
    glob = float(tau) * num / (torch.sqrt(vhat.mean()) + float(eps))
    return coord, layer, glob

def graft_updates(u_coord, g, slices):
    coord = _as64(u_coord)
    base = _as64(g)
    n_g = torch.linalg.vector_norm(base)
    n_c = torch.linalg.vector_norm(coord)
    if float(n_g) == 0.0:
        glob = torch.zeros_like(base)
    else:
        glob = n_c * base / n_g
    layer = torch.zeros_like(base)
    for _name, start, end in slices:
        n_slice = torch.linalg.vector_norm(base[start:end])
        if float(n_slice) == 0.0:
            continue
        layer[start:end] = torch.linalg.vector_norm(coord[start:end]) * base[start:end] / n_slice
    return glob, layer

def _vhat(state):
    t = int(state.t)
    if t <= 0:
        return None
    if state.bias_correction:
        return state.v / (1.0 - float(state.beta2) ** t)
    return state.v

def _mhat(state):
    t = int(state.t)
    if t <= 0:
        return None
    if state.bias_correction:
        return state.m / (1.0 - float(state.beta1) ** t)
    return state.m

def _quantiles(values, full_seed, rnd):
    flat = _as64(values)
    n = int(flat.numel())
    if n > 1000000:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(derive("gate_q", int(full_seed), int(rnd))))
        flat = flat[torch.randperm(n, generator=gen)[:1000000]]
    levels = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=flat.dtype, device=flat.device)
    qs = torch.quantile(flat, levels)
    return [float(v) for v in qs]

def _observe_tune(model, pack, rnd):
    probe, _probe_acc = evaluate(model, pack.x_probe, pack.y_probe, 500)
    val_loss = val_acc = None
    if rnd > 0 and rnd % 10 == 0:
        val_loss, val_acc = evaluate(model, pack.x_val, pack.y_val, 500)
    return probe, val_loss, val_acc

def _observe_confirm(model, pack, rnd):
    probe, val_loss, val_acc = _observe_tune(model, pack, rnd)
    test_loss = test_acc = None
    if rnd > 0 and rnd % 10 == 0:
        test_loss, test_acc = evaluate(model, pack.x_test, pack.y_test, 500)
    return probe, val_loss, val_acc, test_loss, test_acc

def _apply(server, state, g, step, slices):
    if server == "S0":
        return pv.server_sgd_step(state, g, step)
    if server == "S1":
        return gate.heavy_ball_step(state, g, step)
    if server == "C":
        state.beta1 = 0.0
        state.tau = float(step)
        state.eps = pv.EPS
        return fedadam_step(state, g)
    if server == "S3":
        state.tau = float(step)
        state.eps = pv.EPS
        return fedadam_step(state, g)
    if server == "L":
        state.beta1 = 0.0
        state.tau = float(step)
        state.eps = pv.EPS
        return layer_rms_step(state, g, step, slices)
    if server == "G":
        state.beta1 = 0.0
        state.tau = float(step)
        state.eps = pv.EPS
        return global_rms_step(state, g, step)
    if server in HYBRID_SERVERS:
        state.beta1 = 0.0
        state.tau = float(step)
        state.eps = pv.EPS
        return hybrid_rms_step(state, g, step, slices, HYBRID_COORD[server])
    if server == "N_head_tensornorm":
        state.beta1 = 0.0
        state.tau = float(step)
        state.eps = pv.EPS
        return head_norm_match_step(state, g, step, slices, HEAD_CNN)
    if server == "H_head_rn":
        state.beta1 = 0.0
        state.tau = float(step)
        state.eps = pv.EPS
        return partition_hybrid_step(state, g, step, slices, HEAD_RN)
    if server == "F_head_centerednorm":
        state.beta1 = 0.0
        state.tau = float(step)
        state.eps = pv.EPS
        return head_centered_norm_step(state, g, step, slices, HEAD_CNN)
    if server == "R_nonhead_coord":
        state.beta1 = 0.0
        state.tau = float(step)
        state.eps = pv.EPS
        return nonhead_coord_step(state, g, step, slices)
    raise RuntimeError(server)

def _parallel(e, gu):
    e64 = _as64(e)
    g64 = _as64(gu)
    denom = torch.dot(g64, g64)
    if float(denom) == 0.0:
        return None, None, None
    coef = float(torch.dot(e64, g64) / denom)
    perp = e64 - coef * g64
    rel = float(torch.linalg.vector_norm(perp) / torch.linalg.vector_norm(g64))
    return coef, rel, perp

def run_mecha(spec, pack, device, record_diag=False):
    phase = spec["phase"]
    if phase not in ("tune", "confirm"):
        raise RuntimeError(phase)
    if phase == "tune":
        if getattr(pack, "test_loaded", True):
            raise RuntimeError("tune loaded the test set")
    full_seed = int(spec["full_seed"])
    install_vary_all(full_seed)
    cfg = pv.make_cfg(spec["step"], spec["end"])
    if spec.get("local_lr") is not None:
        cfg["local"]["lr"] = float(spec["local_lr"])
    os.environ["HEAD_MODEL"] = str(spec.get("model", "smallcnn"))
    if _beta1_zero(spec["server"]):
        cfg["server"]["beta1"] = 0.0
    model = create_vary_model(device, full_seed)
    state = initial_state(flatten_params(model), cfg)
    state.eps = pv.EPS
    if _beta1_zero(spec["server"]):
        state.beta1 = 0.0
    slices = gate.param_slices(model)
    if spec["server"] in ("F_head_centerednorm", "R_nonhead_coord"):
        named = dict(model.named_parameters())
        if tuple(named["fc2.weight"].shape) != (10, 128) or tuple(named["fc2.bias"].shape) != (10,):
            raise RuntimeError("classification head shape is not fc2 [10,128] and [10]")
        nonhead_coord_names(slices)
    rows = []
    clients = []
    rounds = []
    denoms = []
    layers = []
    ties = []
    e_perp_prev = None
    e_prev = None
    g_prev = None
    load_params(model, state.theta)
    if phase == "tune":
        probe, val_loss, val_acc = _observe_tune(model, pack, 0)
        test_loss = test_acc = None
    else:
        probe, val_loss, val_acc, test_loss, test_acc = _observe_confirm(model, pack, 0)
    if not _finite(probe):
        raise MechNan(0)
    row = {"round": 0, "probe_loss": float(probe), "val_loss": val_loss, "val_acc": val_acc}
    if phase == "confirm":
        row["test_loss"] = test_loss
        row["test_acc"] = test_acc
    rows.append(row)
    for rnd in range(1, int(spec["end"]) + 1):
        parts, records, steps = pv._one_round(model, pack, cfg, state, rnd, full_seed, "E", None)
        if spec["agg"] not in ("umean", "cwmed"):
            raise RuntimeError(spec["agg"])
        if record_diag:
            g_u = umean(parts)
            g_c = coordinate_median(parts)
            g = g_u if spec["agg"] == "umean" else g_c
            if not (_finite_tensor(g_u) and _finite_tensor(g_c)):
                raise MechNan(rnd)
        else:
            g_u = g_c = None
            g = pv._aggregate(spec["agg"], parts, steps)
        if not _finite_tensor(g):
            raise MechNan(rnd)
        g_keep = g.detach().clone()
        eff, theta_before = _apply(spec["server"], state, g, spec["step"], slices)
        if not _finite_tensor(eff):
            raise MechNan(rnd)
        load_params(model, state.theta)
        if phase == "tune":
            probe, val_loss, val_acc = _observe_tune(model, pack, rnd)
            test_loss = test_acc = None
            observed = (probe, val_loss, val_acc)
        else:
            probe, val_loss, val_acc, test_loss, test_acc = _observe_confirm(model, pack, rnd)
            observed = (probe, val_loss, val_acc, test_loss, test_acc)
        if not all(_finite(v) for v in observed):
            raise MechNan(rnd)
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
        if phase == "confirm":
            clients.extend(client_rows(rnd, records, steps, cfg["local"]["lr"]))
        if record_diag:
            e = (g_c - g_u).detach()
            coef, rel, perp = _parallel(e, g_u)
            norm_gu = _norm(g_u)
            rounds.append({
                "round": int(rnd),
                "norm_gu": norm_gu,
                "norm_gc": _norm(g_c),
                "cos_gc_gu": _cos(g_c, g_u),
                "rel_e": None if norm_gu == 0.0 else _norm(e) / norm_gu,
                "cos_e_gu": _cos(e, g_u),
                "cos_e_prev": None if e_prev is None else _cos(e, e_prev),
                "norm_u": _norm(eff),
                "e_par_coef": coef,
                "e_perp_rel": rel,
                "cos_eperp_prev": None if e_perp_prev is None or perp is None else _cos(perp, e_perp_prev),
            })
            e_prev = e.detach().clone()
            e_perp_prev = None if perp is None else perp.detach().clone()
            if spec["server"] in ADAM_DIAG:
                vhat = _vhat(state)
                numer = _mhat(state) if spec["server"] == "S3" else g_keep
                u_coord, u_layer, u_glob = candidate_updates(numer, vhat, state.eps, spec["step"], slices)
                _glob_graft, layer_graft = graft_updates(u_coord, g_keep, slices)
                denoms.append({
                    "round": int(rnd),
                    "norm_coord": _norm(u_coord),
                    "norm_layer": _norm(u_layer),
                    "norm_glob": _norm(u_glob),
                    "cos_coord_g": _cos(u_coord, g_keep),
                    "cos_coord_layergraft": _cos(u_coord, layer_graft),
                    "cos_layer_g": _cos(u_layer, g_keep),
                })
            if rnd % 10 == 0:
                layers.extend(_layer_rows(spec, state, slices, g_u, g_c, g_keep, eff, theta_before, rnd, g_prev))
                if spec["server"] in ("N_head_tensornorm", "H_head_rn"):
                    head_names = HEAD_CNN if spec["server"] == "N_head_tensornorm" else HEAD_RN
                    layers.extend(_head_diag_rows(state, g_keep, spec["step"], slices, head_names, eff, rnd, model))
                if spec["server"] == "F_head_centerednorm":
                    layers.extend(_f_diag_rows(state, g_keep, spec["step"], slices, eff, rnd, model))
                    if rnd in (100, 300, 500) and spec.get("snapshot_dir"):
                        _f_snapshot(state, g_keep, spec["step"], slices, eff, rnd, spec["snapshot_dir"])
                if spec["server"] == "R_nonhead_coord":
                    layers.extend(_r_diag_rows(state, g_keep, spec["step"], slices, eff, rnd, model))
                    if rnd in (100, 300, 500) and spec.get("snapshot_dir"):
                        _r_snapshot(state, g_keep, spec["step"], slices, eff, rnd, spec["snapshot_dir"])
                ties.append(gate._tie_row(parts, rnd))
            g_prev = g_keep.detach().clone()
        progress = spec.get("progress_path")
        if progress and rnd % 10 == 0:
            Path(progress).write_text(json.dumps({"round": int(rnd), "time": time.time()}) + "\n", encoding="utf-8")
        if rnd % 50 == 0:
            print(f"{spec['run_id']} round {rnd}", flush=True)
    return rows, clients, rounds, denoms, layers, ties

def _layer_rows(spec, state, slices, g_u, g_c, g_applied, eff, theta_before, rnd, g_prev):
    total_u = float(torch.sum(_as64(g_u) ** 2))
    total_c = float(torch.sum(_as64(g_c) ** 2))
    total_eff = float(torch.sum(_as64(eff) ** 2))
    root = None
    u_coord = None
    if spec["server"] in ADAM_DIAG:
        vhat = _vhat(state)
        root = torch.sqrt(_as64(vhat))
        numer = _mhat(state) if spec["server"] == "S3" else g_applied
        u_coord, _layer, _glob = candidate_updates(numer, vhat, state.eps, spec["step"], slices)
    coord_total = 0.0 if u_coord is None else float(torch.sum(u_coord ** 2))
    rows = []
    gu = _as64(g_u)
    gc = _as64(g_c)
    gap = _as64(g_applied)
    uu = _as64(eff)
    th = _as64(theta_before)
    prev = None if g_prev is None else _as64(g_prev)
    for name, start, end in slices:
        gu_s, gc_s, g_s = gu[start:end], gc[start:end], gap[start:end]
        both = (gu_s != 0) & (gc_s != 0)
        if int(both.sum().item()) == 0:
            disagree = None
        else:
            disagree = float(((gu_s[both] * gc_s[both]) < 0).to(dtype=torch.float64).mean().item())
        coef, rel, _perp = _parallel(gc_s - gu_s, gu_s)
        theta_norm = float(torch.linalg.vector_norm(th[start:end]))
        row = {
            "round": int(rnd),
            "layer": name,
            "numel": int(end - start),
            "energy_gu": None if total_u == 0.0 else float(torch.sum(gu_s ** 2)) / total_u,
            "energy_gc": None if total_c == 0.0 else float(torch.sum(gc_s ** 2)) / total_c,
            "energy_u": None if total_eff == 0.0 else float(torch.sum(uu[start:end] ** 2)) / total_eff,
            "frac_near0_gu": float((gu_s.abs() <= 1e-8).to(dtype=torch.float64).mean().item()),
            "frac_near0_gc": float((gc_s.abs() <= 1e-8).to(dtype=torch.float64).mean().item()),
            "frac_sign_disagree": disagree,
            "q10": None, "q25": None, "q50": None, "q75": None, "q90": None,
            "frac_sqrt_v_below_eps": None, "kappa": None,
            "rel_u_theta": None if theta_norm == 0.0 else float(torch.linalg.vector_norm(uu[start:end])) / theta_norm,
            "cos_g_prev": None if prev is None else _cos(g_s, prev[start:end]),
            "e_par_coef": coef,
            "e_perp_rel": rel,
            "energy_ucoord": None,
            "cos_ucoord_g": None,
        }
        if root is not None:
            piece = root[start:end]
            q10, q25, q50, q75, q90 = _quantiles(piece, spec["full_seed"], rnd)
            row.update({"q10": q10, "q25": q25, "q50": q50, "q75": q75, "q90": q90})
            row["frac_sqrt_v_below_eps"] = float((piece < float(state.eps)).to(dtype=torch.float64).mean().item())
            weight = uu[start:end] ** 2
            denom = float(weight.sum().item())
            if denom > 0.0:
                row["kappa"] = float(torch.sum((weight / denom) * (float(state.eps) / (piece + float(state.eps)))).item())
            if coord_total > 0.0:
                row["energy_ucoord"] = float(torch.sum(u_coord[start:end] ** 2)) / coord_total
            row["cos_ucoord_g"] = _cos(u_coord[start:end], g_s)
        rows.append(row)
    return rows

def _norm64(tensor):
    return float(torch.linalg.vector_norm(tensor.detach().to(dtype=torch.float64)))

def _head_diag_rows(state, g, tau, slices, head_names, eff, rnd, model):
    v_hat = state.v / (1.0 - (float(state.beta2) ** int(state.t)))
    named = dict(model.named_parameters())
    rows = []
    for name, start, end in slices:
        if name not in head_names:
            continue
        piece_g = g[start:end]
        piece_v = v_hat[start:end]
        u_c = float(tau) * piece_g / (torch.sqrt(piece_v) + state.eps)
        u_l = float(tau) * piece_g / (torch.sqrt(piece_v.mean()) + state.eps)
        actual = eff[start:end]
        root = torch.sqrt(piece_v.detach().to(dtype=torch.float64))
        norm_c = _norm64(u_c)
        weight = named[name].detach()
        upd = actual.detach().reshape(weight.shape).to(dtype=torch.float64)
        if upd.ndim == 2:
            centered = upd - upd.mean(dim=1, keepdim=True)
        elif upd.ndim == 1:
            centered = upd - upd.mean()
        else:
            centered = upd
        rows.append({
            "round": int(rnd),
            "layer": name,
            "record_kind": "head",
            "norm_g": _norm64(piece_g),
            "norm_uC": norm_c,
            "norm_uL": _norm64(u_l),
            "norm_u_actual": _norm64(actual),
            "cos_uC_uL": _cos(u_c, u_l),
            "norm_match_error": abs(_norm64(actual) - norm_c),
            "sqrt_v_min": float(root.min()),
            "sqrt_v_median": float(root.median()),
            "sqrt_v_max": float(root.max()),
            "frac_sqrt_v_below_eps": float((root < float(state.eps)).to(dtype=torch.float64).mean()),
            "norm_centered": float(torch.linalg.vector_norm(centered)),
        })
    return rows

def _cos64(a, b):
    na = torch.linalg.vector_norm(a)
    nb = torch.linalg.vector_norm(b)
    if float(na) == 0.0 or float(nb) == 0.0:
        return None
    return float(torch.dot(a, b) / (na * nb))

def _f_pieces(state, g, tau, slices):
    v_hat = state.v / (1.0 - (float(state.beta2) ** int(state.t)))
    out = []
    for name, start, end in slices:
        piece_g = g[start:end].detach().to(dtype=torch.float64)
        piece_v = v_hat[start:end].detach().to(dtype=torch.float64)
        u_c = float(tau) * piece_g / (torch.sqrt(piece_v) + float(state.eps))
        u_l = float(tau) * piece_g / (torch.sqrt(piece_v.mean()) + float(state.eps))
        out.append((name, start, end, piece_g, piece_v, u_c, u_l))
    return out

def _f_diag_rows(state, g, tau, slices, eff, rnd, model):
    pieces = _f_pieces(state, g, tau, slices)
    nonhead = []
    for name, start, end, _g, _v, _uc, u_l in pieces:
        if name in HEAD_CNN:
            continue
        nonhead.append(eff[start:end].detach().to(dtype=torch.float64) - u_l)
    nonhead_diff = 0.0 if not nonhead else float(torch.linalg.vector_norm(torch.cat(nonhead)))
    rows = []
    named = dict(model.named_parameters())
    for name, start, end, piece_g, piece_v, u_c, u_l in pieces:
        if name not in HEAD_CNN:
            continue
        q_c, n_c = _project_head(name, u_c)
        q_l, _n_l = _project_head(name, u_l)
        actual = eff[start:end].detach().to(dtype=torch.float64)
        q_f, n_f = _project_head(name, actual)
        a = torch.linalg.vector_norm(q_l)
        b = torch.linalg.vector_norm(q_c)
        norm_l = torch.linalg.vector_norm(u_l)
        if float(norm_l) > 0.0:
            u_n = u_l * (float(torch.linalg.vector_norm(u_c)) / float(norm_l))
        else:
            u_n = torch.zeros_like(u_l)
        root = torch.sqrt(piece_v)
        qs = torch.quantile(root, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64, device=root.device))
        weight = named[name]
        rows.append({
            "round": int(rnd),
            "layer": name,
            "shape": "x".join(str(int(v)) for v in weight.shape),
            "record_kind": "F",
            "norm_g": float(torch.linalg.vector_norm(piece_g)),
            "norm_g_centered": float(torch.linalg.vector_norm(_project_head(name, piece_g)[0])),
            "norm_g_offset": float(torch.linalg.vector_norm(_project_head(name, piece_g)[1])),
            "norm_uL": float(norm_l),
            "norm_uL_centered": float(a),
            "norm_uL_offset": float(torch.linalg.vector_norm(_project_head(name, u_l)[1])),
            "norm_uC": float(torch.linalg.vector_norm(u_c)),
            "norm_uC_centered": float(b),
            "norm_uC_offset": float(torch.linalg.vector_norm(n_c)),
            "offset_sqfrac_uC": float(torch.sum(n_c ** 2) / torch.sum(u_c ** 2)) if float(torch.sum(u_c ** 2)) > 0 else None,
            "norm_uN": float(torch.linalg.vector_norm(u_n)),
            "norm_uF": float(torch.linalg.vector_norm(actual)),
            "norm_uF_centered": float(torch.linalg.vector_norm(q_f)),
            "norm_uF_offset": float(torch.linalg.vector_norm(n_f)),
            "offset_sqfrac_uF": float(torch.sum(n_f ** 2) / torch.sum(actual ** 2)) if float(torch.sum(actual ** 2)) > 0 else None,
            "cos_Pc_Pl": _cos64(q_c, q_l),
            "cos_Pf_Pl": _cos64(q_f, q_l),
            "norm_match_error": abs(float(torch.linalg.vector_norm(actual)) - float(torch.linalg.vector_norm(u_c))),
            "centered_norm_error": abs(float(torch.linalg.vector_norm(q_f)) - float(b)),
            "offset_vector_error": float(torch.linalg.vector_norm(n_f - n_c)),
            "nonhead_l_diff": nonhead_diff,
            "sqrt_v_q10": float(qs[0]),
            "sqrt_v_q50": float(qs[1]),
            "sqrt_v_q90": float(qs[2]),
            "frac_sqrt_v_below_eps": float((root < float(state.eps)).to(dtype=torch.float64).mean()),
            "a": float(a),
            "b": float(b),
            "a_over_norm_uL": float(a / max(float(norm_l), 1e-300)),
            "degenerate": "",
        })
    return rows

def _f_snapshot(state, g, tau, slices, eff, rnd, folder):
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=True)
    pieces = _f_pieces(state, g, tau, slices)
    payload = {"round": int(rnd), "t": int(state.t), "eta": float(tau), "eps": float(state.eps)}
    for name, _start, _end, piece_g, piece_v, u_c, u_l in pieces:
        if name not in HEAD_CNN:
            continue
        actual = None
        for n2, s2, e2 in ((n, s, e) for n, s, e in slices):
            if n2 == name:
                actual = eff[s2:e2].detach().to(dtype=torch.float64).cpu()
        payload[f"{name}.g"] = piece_g.cpu()
        payload[f"{name}.vhat"] = piece_v.cpu()
        payload[f"{name}.uL"] = u_l.cpu()
        payload[f"{name}.uC"] = u_c.cpu()
        payload[f"{name}.uF"] = actual
        payload[f"{name}.shape"] = torch.tensor(list(piece_g.shape))
    torch.save(payload, dest / f"head_r{int(rnd)}.pt")

def _r_same_state(state, g, tau, slices):
    v_hat = state.v / (1.0 - (float(state.beta2) ** int(state.t)))
    out = []
    for name, start, end in slices:
        piece_g = g[start:end].detach()
        piece_v = v_hat[start:end].detach()
        u_c = float(tau) * piece_g / (torch.sqrt(piece_v) + float(state.eps))
        u_l = float(tau) * piece_g / (torch.sqrt(piece_v.mean()) + float(state.eps))
        out.append((name, start, end, piece_g, piece_v, u_c, u_l))
    return out

def _r_diag_rows(state, g, tau, slices, eff, rnd, model):
    pieces = _r_same_state(state, g, tau, slices)
    actual64 = eff.detach().to(dtype=torch.float64)
    total = float(torch.sum(actual64 ** 2))
    head_energy = 0.0
    nonhead_energy = 0.0
    for name, start, end, _g, _v, _uc, _ul in pieces:
        energy = float(torch.sum(actual64[start:end] ** 2))
        if name in HEAD_CNN:
            head_energy += energy
        else:
            nonhead_energy += energy
    head_share = None if total == 0.0 else head_energy / total
    nonhead_share = None if total == 0.0 else nonhead_energy / total
    named = dict(model.named_parameters())
    rows = []
    for name, start, end, piece_g, piece_v, u_c, u_l in pieces:
        actual = actual64[start:end]
        g64 = piece_g.detach().to(dtype=torch.float64)
        root = torch.sqrt(piece_v.detach().to(dtype=torch.float64))
        levels = torch.tensor([0.1, 0.5, 0.9], dtype=root.dtype, device=root.device)
        qs = torch.quantile(root, levels)
        u_c64 = u_c.detach().to(dtype=torch.float64)
        u_l64 = u_l.detach().to(dtype=torch.float64)
        row = {
            "round": int(rnd),
            "layer": name,
            "numel": int(end - start),
            "record_kind": "R",
            "is_head": name in HEAD_CNN,
            "norm_g": float(torch.linalg.vector_norm(g64)),
            "norm_u": float(torch.linalg.vector_norm(actual)),
            "norm_uC": float(torch.linalg.vector_norm(u_c64)),
            "norm_uL": float(torch.linalg.vector_norm(u_l64)),
            "cos_u_uC": _cos64(actual, u_c64),
            "cos_u_uL": _cos64(actual, u_l64),
            "dist_u_uC": float(torch.linalg.vector_norm(actual - u_c64)),
            "dist_u_uL": float(torch.linalg.vector_norm(actual - u_l64)),
            "sqrt_v_q10": float(qs[0]),
            "sqrt_v_q50": float(qs[1]),
            "sqrt_v_q90": float(qs[2]),
            "frac_sqrt_v_below_eps": float((root < float(state.eps)).to(dtype=torch.float64).mean()),
            "energy_head": head_share,
            "energy_nonhead": nonhead_share,
            "offset_axis": "dim0_across_classes" if name in HEAD_CNN else "",
            "legacy_dim1_offset": "invalid",
            "norm_centered_dim0": None,
            "norm_offset_dim0": None,
            "offset_sqfrac_dim0": None,
        }
        if name in HEAD_CNN:
            q, n = _project_head(name, actual)
            denom = float(torch.sum(actual ** 2))
            row["norm_centered_dim0"] = float(torch.linalg.vector_norm(q))
            row["norm_offset_dim0"] = float(torch.linalg.vector_norm(n))
            row["offset_sqfrac_dim0"] = None if denom == 0.0 else float(torch.sum(n ** 2) / denom)
            row["shape"] = "x".join(str(int(v)) for v in named[name].shape)
        rows.append(row)
    return rows

def _r_snapshot(state, g, tau, slices, eff, rnd, folder):
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=True)
    pieces = _r_same_state(state, g, tau, slices)
    payload = {"round": int(rnd), "t": int(state.t), "eta": float(tau), "eps": float(state.eps)}
    for name, start, end, piece_g, piece_v, u_c, u_l in pieces:
        if name not in HEAD_CNN:
            continue
        payload[f"{name}.g"] = piece_g.detach().to(dtype=torch.float64).cpu()
        payload[f"{name}.vhat"] = piece_v.detach().to(dtype=torch.float64).cpu()
        payload[f"{name}.uR"] = eff[start:end].detach().to(dtype=torch.float64).cpu()
        payload[f"{name}.uC"] = u_c.detach().to(dtype=torch.float64).cpu()
        payload[f"{name}.uL"] = u_l.detach().to(dtype=torch.float64).cpu()
        logical = (10, 128) if name == "fc2.weight" else (10,)
        payload[f"{name}.shape"] = torch.tensor(logical)
    torch.save(payload, dest / f"head_r{int(rnd)}.pt")
