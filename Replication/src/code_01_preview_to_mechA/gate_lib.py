import math

import numpy as np
import torch

import pv_lib as pv
from aggregators import coordinate_median, umean
from derive import derive
from model import flatten_params, load_params
from phaseE_lib import create_vary_model, install_vary_all
from server import fedadam_step, initial_state
from train import evaluate, l2

def load_pack(full_seed):
    base = pv.load_base()
    val_idx = np.load(pv.ROOT / "out" / "preview" / "splits" / "val_idx.npy")
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    y_pool = base["y_numpy"][np.flatnonzero(pool).astype(np.int64)]
    gate_saved = pv.ROOT / "out" / "gate" / "splits" / f"partition_{int(full_seed)}.npz"
    preview_saved = pv.ROOT / "out" / "preview" / "splits" / f"partition_{int(full_seed)}.npz"
    moved = 0
    saved = gate_saved if gate_saved.exists() else preview_saved
    if saved.exists():
        blob = np.load(saved)
        clients = [blob[f"c{i}"] for i in range(100)]
    else:
        clients, moved = pv.build_partition(y_pool, int(full_seed))
    return pv.preview_pack(base, val_idx, clients), clients, y_pool, int(moved)

class GateNan(RuntimeError):
    def __init__(self, round_idx):
        super().__init__(f"nan or inf at round {int(round_idx)}")
        self.round_idx = int(round_idx)

def heavy_ball_step(state, g, eta):
    g = g.detach()
    if g.shape != state.theta.shape:
        raise RuntimeError("heavy-ball update shape does not match theta")
    state.m = 0.9 * state.m + g
    theta_before = state.theta.detach().clone()
    eff = float(eta) * state.m
    state.theta = theta_before + eff
    return eff, theta_before

def param_slices(model):
    rows = []
    offset = 0
    for name, param in model.named_parameters():
        n = int(param.numel())
        rows.append((name, offset, offset + n))
        offset += n
    if offset != int(flatten_params(model).numel()):
        raise RuntimeError("parameter slices do not cover theta")
    return rows

def _finite(value):
    if value is None:
        return True
    number = float(value)
    return math.isfinite(number)

def _finite_tensor(tensor):
    return bool(torch.isfinite(tensor).all().item())

def _cos(a, b):
    a64 = a.detach().to(dtype=torch.float64, device="cpu")
    b64 = b.detach().to(dtype=torch.float64, device="cpu")
    na = torch.linalg.vector_norm(a64)
    nb = torch.linalg.vector_norm(b64)
    if float(na) == 0.0 or float(nb) == 0.0:
        return None
    return float(torch.dot(a64, b64) / (na * nb))

def _quantiles(values, full_seed, rnd):
    flat = values.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    n = int(flat.numel())
    if n > 1000000:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(derive("gate_q", int(full_seed), int(rnd))))
        pick = torch.randperm(n, generator=gen)[:1000000]
        flat = flat[pick]
    qs = torch.quantile(flat, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=torch.float64))
    return [float(v) for v in qs]

def _vhat(state):
    t = int(state.t)
    if t <= 0:
        return None
    if state.bias_correction:
        return state.v / (1.0 - float(state.beta2) ** t)
    return state.v

def _observe(model, pack, rnd):
    probe, _probe_acc = evaluate(model, pack.x_probe, pack.y_probe, 500)
    val_loss = val_acc = test_loss = test_acc = None
    if rnd > 0 and rnd % 10 == 0:
        val_loss, val_acc = evaluate(model, pack.x_val, pack.y_val, 500)
        test_loss, test_acc = evaluate(model, pack.x_test, pack.y_test, 500)
    return probe, val_loss, val_acc, test_loss, test_acc

def _apply(server, state, g, step):
    if server == "S0":
        return pv.server_sgd_step(state, g, step)
    if server == "S1":
        return heavy_ball_step(state, g, step)
    if server in ("S2", "S3"):
        state.tau = float(step)
        state.eps = pv.EPS
        return fedadam_step(state, g)
    raise RuntimeError(server)

def run_gate(spec, pack, device, record_diag=False):
    full_seed = int(spec["full_seed"])
    install_vary_all(full_seed)
    cfg = pv.make_cfg(spec["step"], spec["end"])
    if spec["server"] == "S2":
        cfg["server"]["beta1"] = 0.0
    model = create_vary_model(device, full_seed)
    state = initial_state(flatten_params(model), cfg)
    state.eps = pv.EPS
    if spec["server"] == "S2":
        state.beta1 = 0.0
    slices = param_slices(model)
    rows = []
    clients = []
    rounds = []
    layers = []
    ties = []
    e_prev = None
    load_params(model, state.theta)
    probe, val_loss, val_acc, test_loss, test_acc = _observe(model, pack, 0)
    if not _finite(probe):
        raise GateNan(0)
    rows.append({
        "round": 0, "probe_loss": float(probe),
        "val_loss": val_loss, "val_acc": val_acc,
        "test_loss": test_loss, "test_acc": test_acc,
    })
    for rnd in range(1, int(spec["end"]) + 1):
        parts, records, steps = pv._one_round(
            model, pack, cfg, state, rnd, full_seed, "E", None,
        )
        if spec["agg"] not in ("umean", "cwmed"):
            raise RuntimeError(spec["agg"])
        if record_diag:
            g_u = umean(parts)
            g_c = coordinate_median(parts)
            g = g_u if spec["agg"] == "umean" else g_c
            if not (_finite_tensor(g_u) and _finite_tensor(g_c)):
                raise GateNan(rnd)
        else:
            g_u = g_c = None
            g = pv._aggregate(spec["agg"], parts, steps)
        if not _finite_tensor(g):
            raise GateNan(rnd)
        eff, _before = _apply(spec["server"], state, g, spec["step"])
        if not _finite_tensor(eff):
            raise GateNan(rnd)
        load_params(model, state.theta)
        probe, val_loss, val_acc, test_loss, test_acc = _observe(model, pack, rnd)
        if not all(_finite(v) for v in (probe, val_loss, val_acc, test_loss, test_acc)):
            raise GateNan(rnd)
        rows.append({
            "round": int(rnd),
            "probe_loss": float(probe),
            "val_loss": None if val_loss is None else float(val_loss),
            "val_acc": None if val_acc is None else float(val_acc),
            "test_loss": None if test_loss is None else float(test_loss),
            "test_acc": None if test_acc is None else float(test_acc),
        })
        clients.extend(pv._client_rows(rnd, records, steps))
        if record_diag:
            e = (g_c - g_u).detach()
            norm_gu = l2(g_u)
            row = {
                "round": int(rnd),
                "norm_gu": norm_gu,
                "norm_gc": l2(g_c),
                "cos_gc_gu": _cos(g_c, g_u),
                "rel_e": None if norm_gu == 0.0 else l2(e) / norm_gu,
                "cos_e_gu": _cos(e, g_u),
                "cos_e_prev": None if e_prev is None else _cos(e, e_prev),
                "norm_u": l2(eff),
            }
            rounds.append(row)
            e_prev = e.detach().clone()
            if rnd % 10 == 0:
                layers.extend(_layer_rows(spec, state, slices, g_u, g_c, eff, rnd))
                ties.append(_tie_row(parts, rnd))
        if rnd % 50 == 0:
            print(f"{spec['run_id']} round {rnd}", flush=True)
    return rows, clients, rounds, layers, ties

def _layer_rows(spec, state, slices, g_u, g_c, eff, rnd):
    total_u = float(torch.sum(g_u.detach().to(dtype=torch.float64) ** 2).item())
    total_c = float(torch.sum(g_c.detach().to(dtype=torch.float64) ** 2).item())
    total_eff = float(torch.sum(eff.detach().to(dtype=torch.float64) ** 2).item())
    root = None
    if spec["server"] in ("S2", "S3"):
        vhat = _vhat(state)
        root = torch.sqrt(vhat.detach().to(dtype=torch.float64))
    rows = []
    for name, start, end in slices:
        gu = g_u[start:end]
        gc = g_c[start:end]
        uu = eff[start:end]
        gu64 = gu.detach().to(dtype=torch.float64)
        gc64 = gc.detach().to(dtype=torch.float64)
        uu64 = uu.detach().to(dtype=torch.float64)
        both = (gu != 0) & (gc != 0)
        if int(both.sum().item()) == 0:
            disagree = None
        else:
            disagree = float(((gu64[both] * gc64[both]) < 0).to(dtype=torch.float64).mean().item())
        row = {
            "round": int(rnd),
            "layer": name,
            "numel": int(end - start),
            "energy_gu": None if total_u == 0.0 else float(torch.sum(gu64 ** 2).item()) / total_u,
            "energy_gc": None if total_c == 0.0 else float(torch.sum(gc64 ** 2).item()) / total_c,
            "energy_u": None if total_eff == 0.0 else float(torch.sum(uu64 ** 2).item()) / total_eff,
            "frac_near0_gu": float((gu64.abs() <= 1e-8).to(dtype=torch.float64).mean().item()),
            "frac_near0_gc": float((gc64.abs() <= 1e-8).to(dtype=torch.float64).mean().item()),
            "frac_sign_disagree": disagree,
            "q10": None, "q25": None, "q50": None, "q75": None, "q90": None,
            "frac_sqrt_v_below_eps": None, "kappa": None,
        }
        if root is not None:
            piece = root[start:end]
            q10, q25, q50, q75, q90 = _quantiles(piece, spec["full_seed"], rnd)
            row.update({"q10": q10, "q25": q25, "q50": q50, "q75": q75, "q90": q90})
            row["frac_sqrt_v_below_eps"] = float((piece < float(state.eps)).to(dtype=torch.float64).mean().item())
            weight = uu64 ** 2
            denom = float(weight.sum().item())
            if denom > 0.0:
                row["kappa"] = float(torch.sum((weight / denom) * (float(state.eps) / (piece + float(state.eps)))).item())
        rows.append(row)
    return rows

def _tie_row(parts, rnd):
    ordered = sorted(parts, key=lambda item: int(item[0]))
    values = torch.stack([item[2] for item in ordered], dim=0)
    vals, _idx = torch.sort(values, dim=0)
    lo_tie = vals[0] == vals[1]
    hi_tie = vals[-1] == vals[-2]
    lo_zero = lo_tie & (vals[0] == 0)
    hi_zero = hi_tie & (vals[-1] == 0)
    n_lo = int(lo_tie.sum().item())
    n_hi = int(hi_tie.sum().item())
    return {
        "round": int(rnd),
        "frac_min_tie": float(lo_tie.to(dtype=torch.float64).mean().item()),
        "frac_max_tie": float(hi_tie.to(dtype=torch.float64).mean().item()),
        "frac_min_tie_zero": None if n_lo == 0 else float(lo_zero.to(dtype=torch.float64).sum().item()) / n_lo,
        "frac_max_tie_zero": None if n_hi == 0 else float(hi_zero.to(dtype=torch.float64).sum().item()) / n_hi,
    }
