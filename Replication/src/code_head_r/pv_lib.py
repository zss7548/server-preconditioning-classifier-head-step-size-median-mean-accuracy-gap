import math
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path

import numpy as np
import torch

import train as train_mod
from aggregators import (
    coordinate_median,
    ctwmean,
    mean,
    ncwmed,
    nctwmean,
    nova,
    ntrmean,
    trimmed_mean,
    umean,
    wcwmed,
    wtrmean,
)
from data import Pack, ROOT, largest_remainder, load_cifar, load_config, normalize_uint8, prepare_pack, split_hash
from data import _repair_min_samples
from derive import derive
from model import flatten_params, load_params
from phaseE_lib import create_vary_model, install_vary_all
from phaseE3_lib import _load_snap
from pilot_lib import (
    adam_on_clone,
    align_residual,
    momentum_dilution,
    ratio_cos,
    state_layer,
    tensor_sha,
)
from server import fedadam_step, initial_state
from train import LOCAL_LR, evaluate, l2

OUT = ROOT / "out" / "preview"
SEEDS_PV1 = (7001, 7002)
SEEDS_PV3 = (7101, 7102, 7103, 7104, 7105)
PARTITION_SEEDS = SEEDS_PV1 + SEEDS_PV3
ADAM_STEPS = (0.000625, 0.00125, 0.0025, 0.005)
SGD_STEPS = (0.25, 0.5, 1.0, 2.0)
E_AGGS = ("wmean", "umean", "nova", "trmean", "cwmed", "wtrmean", "wcwmed", "ntrmean", "ncwmed")
F_AGGS = ("wmean", "umean", "trmean", "cwmed", "wtrmean", "wcwmed")
FIX_AGGS = ("ctwmean", "nctwmean")
PVS_SEEDS = (3001, 3002, 3003, 3004, 3005)
EPS = 1e-3
BETA1 = 0.9
BETA2 = 0.999

class StopBranch(RuntimeError):
    def __init__(self, message, fork_check=None):
        super().__init__(message)
        self.fork_check = fork_check

def step_token(value):
    return format(float(value), ".10g")

def same_step(left, right):
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-15)

def k_of(n_i):
    return int(math.ceil(int(n_i) / 32))

def k_f_from_counts(counts):
    ks = sorted(k_of(n) for n in counts)
    if len(ks) != 100:
        raise RuntimeError(f"K_F expects 100 clients, got {len(ks)}")
    median = 0.5 * (ks[49] + ks[50])
    return int(math.floor(median))

def label_entropy(labels):
    _values, counts = np.unique(np.asarray(labels), return_counts=True)
    p = counts.astype(np.float64) / float(counts.sum())
    return float(-(p * np.log2(p)).sum())

def build_val_idx(y_train):
    y_train = np.asarray(y_train)
    rng = np.random.default_rng(derive("pv_valsplit", 20261201))
    chosen = []
    for k in range(10):
        idx = np.flatnonzero(y_train == k)
        if idx.shape[0] < 500:
            raise RuntimeError(f"class {k} has {idx.shape[0]} images, need 500")
        take = idx[rng.permutation(idx.shape[0])[:500]]
        chosen.append(take)
    val = np.concatenate(chosen).astype(np.int64)
    if val.shape[0] != 5000 or len(set(val.tolist())) != 5000:
        raise RuntimeError("validation split is not 5000 distinct images")
    return np.sort(val)

def build_partition(y_pool, full_seed):
    y_pool = np.asarray(y_pool)
    n_clients = 100
    alpha = 0.1
    min_samples = 10
    clients = [[] for _ in range(n_clients)]
    rng = np.random.default_rng(derive("pv_partition", int(full_seed)))
    for k in range(10):
        idx_k = np.flatnonzero(y_pool == k)
        idx_k = idx_k[rng.permutation(idx_k.shape[0])]
        p = rng.dirichlet(np.full(n_clients, alpha))
        counts = largest_remainder(p * len(idx_k), len(idx_k))
        start = 0
        for cid, c in enumerate(counts.tolist()):
            if c:
                clients[cid].extend(idx_k[start : start + c].tolist())
            start += c
    moved = _repair_min_samples(clients, min_samples)
    arrays = [np.asarray(c, dtype=np.int64) for c in clients]
    sizes = [int(a.shape[0]) for a in arrays]
    if min(sizes) < min_samples or sum(sizes) != len(y_pool):
        raise RuntimeError(f"partition failed min={min(sizes)} sum={sum(sizes)}")
    return arrays, int(moved)

class ForbiddenTest:

    def __getattribute__(self, name):
        raise RuntimeError("tune touched the test set")

def load_base(include_test=True):
    cfg = load_config()
    x_train, y_train, x_test, y_test = load_cifar(cfg, include_test=include_test)
    mean = cfg["data"]["normalize_mean"]
    std = cfg["data"]["normalize_std"]
    if include_test:
        x_te = normalize_uint8(x_test, mean, std)
        y_te = torch.from_numpy(y_test.astype(np.int64))
    else:
        x_te = ForbiddenTest()
        y_te = ForbiddenTest()
    return {
        "x_all": normalize_uint8(x_train, mean, std),
        "y_all": torch.from_numpy(y_train.astype(np.int64)),
        "x_test": x_te,
        "y_test": y_te,
        "y_numpy": y_train.astype(np.int64),
        "test_loaded": bool(include_test),
    }

def preview_pack(base, val_idx, clients):
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    pool_idx = np.flatnonzero(pool).astype(np.int64)
    if pool_idx.shape[0] != 45000:
        raise RuntimeError(f"client pool has {pool_idx.shape[0]} images")
    if len(set(pool_idx.tolist()) & set(val_idx.tolist())) != 0:
        raise RuntimeError("validation indices overlap the client pool")
    pack = Pack(
        x_pool=base["x_all"][torch.from_numpy(pool_idx)],
        y_pool=base["y_all"][torch.from_numpy(pool_idx)],
        x_probe=base["x_all"][48000:50000],
        y_probe=base["y_all"][48000:50000],
        x_test=base["x_test"],
        y_test=base["y_test"],
        clients=clients,
    )
    pack.test_loaded = bool(base.get("test_loaded", True))
    pack.x_val = base["x_all"][torch.from_numpy(val_idx.astype(np.int64))]
    pack.y_val = base["y_all"][torch.from_numpy(val_idx.astype(np.int64))]
    pack.pool_idx = pool_idx
    pack.val_idx = val_idx
    return pack

def legacy_pack():
    cfg = load_config()
    cfg["server"]["rounds"] = 3
    pack, _split = prepare_pack(cfg)
    return pack

def make_cfg(step, end):
    return {
        "split": {"n_clients": 100, "alpha": 0.1, "min_samples_per_client": 10},
        "local": {"epochs": 1, "batch_size": 32, "lr": LOCAL_LR},
        "server": {
            "algo": "fedadam",
            "clients_per_round": 10,
            "beta1": BETA1,
            "beta2": BETA2,
            "tau": float(step),
            "eps": EPS,
            "bias_correction": True,
            "rounds": int(end),
        },
        "eval": {"probe_batch": 500, "test_batch": 500, "test_every": 10},
    }

def local_fixed(model, pack, cid, round_idx, full_seed, k_f, trace=None):
    model.train()
    idx_all = pack.clients[int(cid)]
    n = int(idx_all.shape[0])
    if n <= 0:
        raise RuntimeError(f"client {cid} is empty")
    opt = torch.optim.SGD(
        model.parameters(),
        lr=train_mod.LOCAL_LR,
        momentum=train_mod.LOCAL_MOMENTUM,
        dampening=train_mod.LOCAL_DAMPENING,
        weight_decay=train_mod.LOCAL_WEIGHT_DECAY,
        nesterov=train_mod.LOCAL_NESTEROV,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    device = next(model.parameters()).device
    order = np.random.default_rng(derive("local_order", int(round_idx), int(cid), int(full_seed))).permutation(n)
    pos = 0
    pass_i = 0
    steps = 0
    last_batch = 0
    while steps < int(k_f):
        batch = []
        while len(batch) < 32:
            if pos >= n:
                pass_i += 1
                order = np.random.default_rng(
                    derive("local_order", int(round_idx), int(cid), int(full_seed), pass_i)
                ).permutation(n)
                pos = 0
            batch.append(int(order[pos]))
            pos += 1
        chosen = idx_all[np.asarray(batch, dtype=np.int64)]
        if trace is not None:
            trace.append(chosen.copy())
        xs = pack.x_pool[torch.from_numpy(np.ascontiguousarray(chosen))]
        ys = pack.y_pool[torch.from_numpy(np.ascontiguousarray(chosen))]
        xb = xs.to(device, non_blocking=False)
        yb = ys.to(device, non_blocking=False)
        opt.zero_grad(set_to_none=False)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        steps += 1
        last_batch = int(yb.shape[0])
    model.zero_grad(set_to_none=True)
    return n, steps, last_batch

def _aggregate(name, parts, steps):
    if name == "wmean":
        return mean(parts)
    if name == "umean":
        return umean(parts)
    if name == "trmean":
        return trimmed_mean(parts)
    if name == "cwmed":
        return coordinate_median(parts)
    if name == "wtrmean":
        return wtrmean(parts)
    if name == "wcwmed":
        return wcwmed(parts)
    if name == "nova":
        return nova(parts, steps=steps)
    if name == "ntrmean":
        return ntrmean(parts, steps=steps)
    if name == "ncwmed":
        return ncwmed(parts, steps=steps)
    if name == "ctwmean":
        return ctwmean(parts)
    if name == "nctwmean":
        return nctwmean(parts, steps=steps)
    raise RuntimeError(f"unknown aggregator {name}")

def server_sgd_step(state, g, eta):
    g = g.detach()
    if g.shape != state.theta.shape:
        raise RuntimeError("sgd update shape does not match theta")
    theta_before = state.theta.detach().clone()
    eff = float(eta) * g
    state.theta = theta_before + eff
    return eff, theta_before

def _observe(model, pack, rnd):
    probe, _acc = evaluate(model, pack.x_probe, pack.y_probe, 500)
    val_acc = None
    test_acc = None
    if rnd > 0 and rnd % 10 == 0:
        if getattr(pack, "x_val", None) is not None:
            _loss, val_acc = evaluate(model, pack.x_val, pack.y_val, 500)
        _loss, test_acc = evaluate(model, pack.x_test, pack.y_test, 500)
    return probe, val_acc, test_acc

def _client_rows(rnd, records, steps):
    n_total = int(sum(item["n_i"] for item in records))
    rows = []
    for item in records:
        p_i = float(item["n_i"]) / float(n_total)
        rows.append({
            "round": int(rnd),
            "client_id": int(item["client_id"]),
            "n_i": int(item["n_i"]),
            "K_i": int(item["K_i"]),
            "last_batch": int(item["last_batch"]),
            "local_lr": float(LOCAL_LR),
            "cum_lr": float(LOCAL_LR) * int(item["K_i"]),
            "norm_delta": float(item["norm_delta"]),
            "p_i": p_i,
            "a_i": float(steps[int(item["client_id"])]),
        })
    return rows

def _one_round(model, pack, cfg, state, rnd, full_seed, mode, k_f):
    ids = train_mod.sample_clients(rnd, cfg)
    parts = []
    records = []
    steps = {}
    for cid in ids:
        load_params(model, state.theta)
        if mode == "E":
            n_j = train_mod.local_train(model, pack, cid, rnd, cfg)
            k_i = k_of(n_j)
            last_batch = int(n_j) % 32 or 32
        elif mode == "F":
            n_j, k_i, last_batch = local_fixed(model, pack, cid, rnd, full_seed, k_f)
            if k_i != int(k_f) or last_batch != 32:
                raise RuntimeError(f"fixed-step client {cid} ran {k_i} steps, last batch {last_batch}")
        else:
            raise RuntimeError(mode)
        delta = (flatten_params(model) - state.theta).detach()
        parts.append((int(cid), int(n_j), delta))
        records.append({
            "client_id": int(cid),
            "n_i": int(n_j),
            "K_i": int(k_i),
            "last_batch": int(last_batch),
            "norm_delta": l2(delta),
        })
        steps[int(cid)] = float(k_i)
    return parts, records, steps

def run_fresh(spec, pack, device, k_f=None):
    full_seed = int(spec["full_seed"])
    install_vary_all(full_seed)
    cfg = make_cfg(spec["step"], spec["end"])
    model = create_vary_model(device, full_seed)
    state = initial_state(flatten_params(model), cfg)
    state.eps = EPS
    rows = []
    clients = []
    load_params(model, state.theta)
    probe, val_acc, test_acc = _observe(model, pack, 0)
    rows.append({
        "round": 0, "probe_loss": float(probe), "val_acc": val_acc, "test_acc": test_acc,
        "norm_g": None, "tau": None,
    })
    for rnd in range(1, int(spec["end"]) + 1):
        parts, records, steps = _one_round(
            model, pack, cfg, state, rnd, full_seed, spec["mode"], k_f,
        )
        g = _aggregate(spec["agg"], parts, steps)
        if spec["server"] == "fedadam":
            state.tau = float(spec["step"])
            state.eps = EPS
            eff, _before = fedadam_step(state, g)
        elif spec["server"] == "sgd":
            eff, _before = server_sgd_step(state, g, spec["step"])
        else:
            raise RuntimeError(spec["server"])
        load_params(model, state.theta)
        probe, val_acc, test_acc = _observe(model, pack, rnd)
        rows.append({
            "round": int(rnd),
            "probe_loss": float(probe),
            "val_acc": None if val_acc is None else float(val_acc),
            "test_acc": None if test_acc is None else float(test_acc),
            "norm_g": l2(g),
            "tau": float(spec["step"]),
        })
        clients.extend(_client_rows(rnd, records, steps))
        if rnd % 50 == 0:
            print(f"{spec['run_id']} round {rnd}", flush=True)
    return rows, clients

def rotc_generator(op_name, round_idx, full_seed):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(derive(f"pv_{op_name}", int(round_idx), int(full_seed))))
    return gen

def rotc_draw(g, rho, phi, u_prev, gen):
    g64 = g.detach().to(dtype=torch.float64, device="cpu")
    xi = torch.randn(g64.numel(), generator=gen, dtype=torch.float64)
    u = float(phi) * u_prev + math.sqrt(max(0.0, 1.0 - float(phi) ** 2)) * xi
    norm = torch.linalg.vector_norm(g64)
    if float(norm) == 0.0:
        return g.detach(), u, None
    ghat = g64 / norm
    z = u - torch.dot(u, ghat) * ghat
    zn = torch.linalg.vector_norm(z)
    if float(zn) == 0.0:
        raise RuntimeError("ROTC orthogonal component is zero")
    zhat = z / zn
    direction = ghat * float(rho) + zhat * math.sqrt(max(0.0, 1.0 - float(rho) ** 2))
    out = (direction * norm).to(dtype=g.dtype, device=g.device)
    return out, u, zhat

def run_pvs(spec, pack, device, end_round=500, detail=None):
    full_seed = int(spec["full_seed"])
    install_vary_all(full_seed)
    cfg = make_cfg(0.01, int(end_round))
    model = create_vary_model(device, full_seed)
    snap = ROOT / f"out/phaseE3/a/def_0_300_s{full_seed}/snapshot.pt"
    state = _load_snap(snap, device)
    op = spec["op"]
    shadow = None
    if str(op).startswith("RST"):
        shadow = state.clone()
    if op == "RST_mv":
        state.m = torch.zeros_like(state.m)
        state.v = torch.zeros_like(state.v)
    elif op == "RST_t":
        state.t = 0
    rho = phi = None
    u = None
    if op.startswith("ROTC"):
        rho = 0.4
        phi = 0.9 if op.endswith("p090") else 0.99
        gen0 = rotc_generator(op, 300, full_seed)
        u = torch.randn(int(state.theta.numel()), generator=gen0, dtype=torch.float64)
    ref_path = ROOT / "out" / "pilot" / "ref" / f"g0_s{full_seed}.sha"
    ref = ref_path.read_text(encoding="utf-8").strip()
    rows = []
    diags = []
    z_prev = None
    fork_check = None
    load_params(model, state.theta)
    for rnd in range(301, int(end_round) + 1):
        parts, _records, _steps = _one_round(model, pack, cfg, state, rnd, full_seed, "E", None)
        g0 = mean(parts)
        if rnd == 301:
            digest = tensor_sha(g0)
            fork_check = {"round": 301, "g0": digest, "ref": ref, "match": digest == ref}
            if digest != ref:
                raise StopBranch(
                    f"g0 hash mismatch at round 301: {digest} != {ref}",
                    fork_check,
                )
        pre = state.clone()
        m_prev = state.m.detach().clone()
        g_a = g0
        zhat = None
        if u is not None:
            gen = rotc_generator(op, rnd, full_seed)
            g_a, u, zhat = rotc_draw(g0, rho, phi, u, gen)
        u0, _clone = adam_on_clone(pre, g0, tau=0.01)
        state.tau = 0.01
        state.eps = EPS
        eff, _before = fedadam_step(state, g_a)
        load_params(model, state.theta)
        probe, val_acc, test_acc = _observe(model, pack, rnd)
        ref_u = u0
        if shadow is not None:
            u_shadow, shadow = adam_on_clone(shadow, g0, tau=0.01)
            ref_u = u_shadow
        rows.append({
            "round": int(rnd),
            "probe_loss": float(probe),
            "val_acc": None if val_acc is None else float(val_acc),
            "test_acc": None if test_acc is None else float(test_acc),
            "norm_g": l2(g_a),
            "tau": 0.01,
        })
        ratio_g, cos_g = ratio_cos(g_a, g0)
        _ag, r_g, r2_g, _vz, _rz = align_residual(g_a, g0)
        ratio_u, cos_u = ratio_cos(eff, ref_u)
        astar, r, r2, ua_zero, u0_zero = align_residual(eff, ref_u)
        q_over_h, cos_qh, cancel = momentum_dilution(m_prev, g_a, state.beta1)
        layer = state_layer(state)
        cos_z = None
        if zhat is not None and z_prev is not None:
            _ratio, cos_z = ratio_cos(zhat, z_prev)
        if zhat is not None:
            z_prev = zhat.detach().clone()
        diags.append({
            "round": int(rnd),
            "ratio_g": ratio_g, "cos_g": cos_g, "r_g": r_g, "r2_g": r2_g,
            "ratio_u": ratio_u, "cos_u": cos_u, "a_star": astar, "r": r, "r2": r2,
            "q_over_h": q_over_h, "cos_qh": cos_qh, "cancel": cancel,
            "norm_m": layer[0], "median_sqrt_vhat": layer[1], "kappa": layer[2], "frac_energy": layer[3],
            "u0_zero": u0_zero, "ua_zero": ua_zero, "cos_z": cos_z,
        })
        if shadow is not None:
            u_self = u0
            diags[-1]["eff_equals_u_self"] = bool(torch.equal(eff, u_self))
            if detail is not None:
                eff64 = eff.detach().to(dtype=torch.float64, device="cpu")
                sh64 = ref_u.detach().to(dtype=torch.float64, device="cpu")
                ne = torch.linalg.vector_norm(eff64)
                ns = torch.linalg.vector_norm(sh64)
                dot = torch.dot(eff64, sh64)
                c_star = float(dot / (ns * ns))
                resid = torch.linalg.vector_norm(eff64 - c_star * sh64)
                layer_reset = state_layer(state)
                layer_shadow = state_layer(shadow)
                detail.append({
                    "round": int(rnd),
                    "ratio": float(ne / ns),
                    "cos": float(dot / (ne * ns)),
                    "c": c_star,
                    "r": float(resid / ne),
                    "r2": float((resid / ne) ** 2),
                    "eff_equals_u_self": bool(torch.equal(eff, u_self)),
                    "t_reset": int(state.t),
                    "t_shadow": int(shadow.t),
                    "median_sqrt_vhat_reset": layer_reset[1],
                    "median_sqrt_vhat_shadow": layer_shadow[1],
                    "probe_loss": float(probe),
                })
        if rnd % 50 == 0:
            print(f"{spec['run_id']} round {rnd}", flush=True)
    return rows, diags, fork_check

def touch_rotc(g, op_name, round_idx, full_seed, u_prev):
    gen = rotc_generator(op_name, round_idx, full_seed)
    _out, u, _z = rotc_draw(g, 0.4, 0.9, u_prev, gen)
    return u

def replay_clean(pack, device, full_seed, start, end, touch):
    full_seed = int(full_seed)
    install_vary_all(full_seed)
    cfg = make_cfg(0.01, end)
    model = create_vary_model(device, full_seed)
    state = _load_snap(ROOT / f"out/phaseE3/a/def_0_300_s{full_seed}/snapshot.pt", device)
    u = torch.zeros(int(state.theta.numel()), dtype=torch.float64)
    if touch:
        u = torch.randn(
            int(state.theta.numel()),
            generator=rotc_generator("ROTC_r040_p090", 300, full_seed),
            dtype=torch.float64,
        )
    probes = []
    load_params(model, state.theta)
    for rnd in range(int(start), int(end) + 1):
        parts, _records, _steps = _one_round(model, pack, cfg, state, rnd, full_seed, "E", None)
        g0 = mean(parts)
        if touch:
            u = touch_rotc(g0, "ROTC_r040_p090", rnd, full_seed, u)
        state.tau = 0.01
        state.eps = EPS
        fedadam_step(state, g0)
        load_params(model, state.theta)
        probe, _val, _test = _observe(model, pack, rnd)
        probes.append(float(probe))
    return probes

def student_sf(t_stat, df):
    from scipy.stats import t as student_t

    return float(student_t.sf(float(t_stat), int(df)))

def one_sided_greater(values):
    x = np.asarray(values, dtype=np.float64)
    n = int(x.size)
    mean = float(x.mean())
    if n < 2:
        raise RuntimeError("t test needs at least two seeds")
    sd = float(x.std(ddof=1))
    if sd == 0.0:
        t_stat = math.inf if mean > 0.0 else (-math.inf if mean < 0.0 else 0.0)
        p = 0.0 if mean > 0.0 else 1.0
    else:
        t_stat = mean / (sd / math.sqrt(n))
        p = student_sf(t_stat, n - 1)
    return {"n": n, "mean": mean, "sd": sd, "t": t_stat, "df": n - 1, "p": p}

def holm(pvalues):
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: (pvalues[i], i))
    adjusted = [None] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(pvalues[i])))
        adjusted[i] = running
    return adjusted
