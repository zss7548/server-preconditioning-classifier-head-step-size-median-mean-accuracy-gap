import hashlib
import math

import numpy as np
import torch

import exp_adam8
import train as train_mod
from aggregators import mean
from canon.aggregate import aggregate
from derive import derive
from exp_j10 import _alpha
from server import fedadam_step

T95 = 2.7764451051977987
T90 = 2.131846786326649
WINDOW = list(range(410, 501, 10))
THETA_K = (10, 50, 100, 200)
MD_L089 = 0.8 / 0.9

class StopBranch(RuntimeError):
    pass

class Requeue(RuntimeError):
    pass

def tensor_sha(t):
    arr = t.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()

def state_sha(theta, m, v, step):
    h = hashlib.sha256()
    for name, tensor in (("theta", theta), ("m", m), ("v", v)):
        h.update(name.encode())
        h.update(tensor.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy().tobytes())
    h.update(str(int(step)).encode())
    return h.hexdigest()

def pilot_generator(op_name, round_idx, full_seed):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(derive(f"pilot_{op_name}", int(round_idx), int(full_seed))))
    return gen

def op_in(g, c):
    return g.detach() * float(c)

def op_rot(g, rho, gen):
    rho = float(rho)
    g64 = g.detach().to(dtype=torch.float64, device="cpu")
    norm = torch.linalg.vector_norm(g64)
    if float(norm) == 0.0:
        return g.detach()
    z = torch.randn(g64.numel(), generator=gen, dtype=torch.float64)
    ghat = g64 / norm
    z = z - torch.dot(z, ghat) * ghat
    z = z / torch.linalg.vector_norm(z)
    direction = ghat * rho + z * math.sqrt(1.0 - rho * rho)
    return (direction * norm).to(dtype=g.dtype, device=g.device)

def op_noi(g, s, gen):
    s = float(s)
    d = int(g.numel())
    sigma = s * torch.linalg.vector_norm(g.detach()) / math.sqrt(d)
    xi = torch.randn(d, generator=gen, dtype=torch.float32) * float(sigma)
    return g.detach() + xi.to(device=g.device, dtype=g.dtype)

def noise_only(g, s, gen):
    s = float(s)
    d = int(g.numel())
    sigma = s * torch.linalg.vector_norm(g.detach()) / math.sqrt(d)
    xi = torch.randn(d, generator=gen, dtype=torch.float32) * float(sigma)
    return xi

def spatial_sigma(parts):
    ordered = sorted(parts, key=lambda item: int(item[0]))
    n_total = int(sum(int(item[1]) for item in ordered))
    if n_total <= 0:
        raise RuntimeError("spatial variance got no samples")
    g = torch.zeros_like(ordered[0][2])
    weights = []
    for _cid, n_j, delta in ordered:
        w = float(n_j) / float(n_total)
        weights.append(w)
        g = g + delta * w
    sigma = torch.zeros_like(g)
    wsum = 0.0
    for w, (_cid, _n, delta) in zip(weights, ordered):
        diff = delta - g
        sigma = sigma + (diff * diff) * w
        wsum += w
    return g, sigma / wsum

def fedhst_step(state, g, gamma, sigma):
    if float(gamma) == 0.0:
        return fedadam_step(state, g)
    g = g.detach()
    sigma = sigma.detach()
    if g.shape != state.theta.shape or g.ndim != 1:
        raise RuntimeError(f"HST g shape {tuple(g.shape)} vs theta {tuple(state.theta.shape)}")
    if sigma.shape != g.shape:
        raise RuntimeError("HST sigma shape drifted from g")
    state.t += 1
    t = state.t
    b1 = state.beta1
    b2 = state.beta2
    state.m = b1 * state.m + (1.0 - b1) * g
    state.v = b2 * state.v + (1.0 - b2) * (g * g)
    if state.bias_correction:
        m_hat = state.m / (1.0 - b1 ** t)
        v_hat = state.v / (1.0 - b2 ** t)
    else:
        m_hat = state.m
        v_hat = state.v
    eff = state.tau * m_hat / (torch.sqrt(v_hat + float(gamma) * sigma) + state.eps)
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before

def _cpu64(t):
    return t.detach().to(dtype=torch.float64, device="cpu").contiguous()

def ratio_cos(a, b):
    a64, b64 = _cpu64(a), _cpu64(b)
    na = torch.linalg.vector_norm(a64)
    nb = torch.linalg.vector_norm(b64)
    ratio = None if float(nb) == 0.0 else float(na / nb)
    if float(na) == 0.0 or float(nb) == 0.0:
        cos = None
    else:
        cos = float(torch.dot(a64, b64) / (na * nb))
    return ratio, cos

def align_residual(vector, reference):
    v = _cpu64(vector)
    ref = _cpu64(reference)
    nv = torch.linalg.vector_norm(v)
    nr = torch.linalg.vector_norm(ref)
    v_zero = float(nv) == 0.0
    r_zero = float(nr) == 0.0
    if v_zero or r_zero:
        return None, None, None, v_zero, r_zero
    astar = max(0.0, float(torch.dot(v, ref) / (nr * nr)))
    resid = torch.linalg.vector_norm(v - astar * ref)
    r = float(resid / nv)
    return astar, r, r * r, False, False

def momentum_dilution(m_prev, g_a, beta1):
    h = float(beta1) * _cpu64(m_prev)
    q = (1.0 - float(beta1)) * _cpu64(g_a)
    nh = torch.linalg.vector_norm(h)
    nq = torch.linalg.vector_norm(q)
    ratio = None if float(nh) == 0.0 else float(nq / nh)
    if float(nh) == 0.0 or float(nq) == 0.0:
        cos = None
    else:
        cos = float(torch.dot(q, h) / (nq * nh))
    denom = float(nh) + float(nq)
    cancel = None if denom == 0.0 else float(torch.linalg.vector_norm(h + q) / denom)
    return ratio, cos, cancel

def v_hat_of(state):
    t = int(state.t)
    if t <= 0:
        return None
    if state.bias_correction:
        return state.v / (1.0 - state.beta2 ** t)
    return state.v

def state_layer(state):
    t = int(state.t)
    if t <= 0:
        return None, None, None, None
    m = _cpu64(state.m)
    v = _cpu64(state.v)
    eps = float(state.eps)
    tau = float(state.tau)
    if state.bias_correction:
        m_hat = m / (1.0 - state.beta1 ** t)
        v_hat = v / (1.0 - state.beta2 ** t)
    else:
        m_hat = m
        v_hat = v
    root = torch.sqrt(v_hat)
    u = tau * m_hat / (root + eps)
    energy = u * u
    total = torch.sum(energy)
    mask = root > eps
    frac_energy = None if float(total) == 0.0 else float(torch.sum(energy * mask) / total)
    kappa = None if float(total) == 0.0 else float(torch.sum((energy / total) * (eps / (root + eps))))
    med = float(np.median(root.numpy()))
    norm_m = float(torch.linalg.vector_norm(m))
    return norm_m, med, kappa, frac_energy

def weighted_quantile(values, weights, qs):
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    total = float(w.sum())
    if total == 0.0 or v.size == 0:
        return {float(q): None for q in qs}
    order = np.argsort(v, kind="mergesort")
    v = v[order]
    c = np.cumsum(w[order]) / total
    out = {}
    for q in qs:
        idx = int(np.searchsorted(c, float(q), side="left"))
        idx = min(idx, v.size - 1)
        out[float(q)] = float(v[idx])
    return out

def shrink_factors(v_hat, eps, gamma, sigma, u0):
    v = _cpu64(v_hat)
    sig = _cpu64(sigma)
    u = _cpu64(u0)
    root0 = torch.sqrt(v)
    root1 = torch.sqrt(v + float(gamma) * sig)
    f = (root0 + float(eps)) / (root1 + float(eps))
    w = (u * u).numpy()
    f_np = f.numpy()
    wsum = float(w.sum())
    wmean = None if wsum == 0.0 else float(np.dot(w, f_np) / wsum)
    wq = weighted_quantile(f_np, w, (0.1, 0.5, 0.9))
    uq = [float(x) for x in np.quantile(f_np, [0.1, 0.5, 0.9])]
    return wmean, wq, uq

def adam_on_clone(state, g, tau=None, eps=None):
    clone = state.clone()
    if tau is not None:
        clone.tau = float(tau)
    if eps is not None:
        clone.eps = float(eps)
    eff, _before = fedadam_step(clone, g)
    return eff, clone

def hst_on_clone(state, g, gamma, sigma, tau=None):
    clone = state.clone()
    if tau is not None:
        clone.tau = float(tau)
    eff, _before = fedhst_step(clone, g, gamma, sigma)
    return eff, clone

def mix_aggregate(kind, g_u, g_md):
    nu = torch.linalg.vector_norm(g_u)
    nd = torch.linalg.vector_norm(g_md)
    if float(nu) == 0.0 or float(nd) == 0.0:
        return g_u, True
    if kind == "dirmed":
        return nu * (g_md / nd), False
    if kind == "normmed":
        return nd * (g_u / nu), False
    raise RuntimeError(f"unknown mix {kind}")

def class_accuracy(model, x, y, n_class, batch):
    was = model.training
    model.eval()
    device = next(model.parameters()).device
    correct = np.zeros(n_class, dtype=np.float64)
    total = np.zeros(n_class, dtype=np.float64)
    seen = 0
    with torch.no_grad():
        for xb, yb in train_mod.make_loader(x, y, batch):
            xb = xb.to(device, non_blocking=False)
            yb = yb.to(device, non_blocking=False)
            pred = model(xb).argmax(dim=1)
            y_np = yb.detach().cpu().numpy().astype(np.int64, copy=False)
            hit = (pred == yb).detach().cpu().numpy()
            for k in range(n_class):
                mask = y_np == k
                total[k] += float(mask.sum())
                correct[k] += float(hit[mask].sum())
            seen += int(y_np.shape[0])
    if was:
        model.train()
    if seen != int(y.shape[0]):
        raise RuntimeError(f"class eval saw {seen} rows, expected {int(y.shape[0])}")
    acc = np.full(n_class, np.nan, dtype=np.float64)
    live = total > 0
    acc[live] = correct[live] / total[live]
    return acc

def label_props(y_pool, clients, n_class):
    y = y_pool.detach().cpu().numpy() if torch.is_tensor(y_pool) else np.asarray(y_pool)
    n = len(clients)
    props = np.zeros((n, n_class), dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    for i, idx in enumerate(clients):
        labels = y[np.asarray(idx)].astype(np.int64, copy=False)
        counts[i] = float(labels.shape[0])
        if labels.shape[0] == 0:
            continue
        bc = np.bincount(labels, minlength=n_class).astype(np.float64)
        props[i] = bc / counts[i]
    return props, counts

def client_scores(acc, props, counts):
    a = props @ np.asarray(acc, dtype=np.float64)
    a_client = float(np.mean(a))
    denom = float(counts.sum())
    a_sample = float(np.dot(counts, a) / denom)
    p10 = float(np.quantile(a, 0.1))
    return a_client, a_sample, p10

def inject_capture(model, pack, cfg, state, round_idx, store, cap, budget, seed):
    ids = train_mod.sample_clients(round_idx, cfg)
    raw = []
    for cid in ids:
        train_mod.load_params(model, state.theta)
        n_j = exp_adam8.local_train(model, pack, cid, round_idx, cfg)
        delta = (train_mod.flatten_params(model) - state.theta).detach()
        m, k = store.get(cid, (None, 0))
        if m is None:
            m = torch.zeros_like(delta)
        b1 = state.beta1
        m = b1 * m + (1.0 - b1) * delta
        k = k + 1
        store[cid] = (m.detach(), k)
        raw.append((n_j, delta, -(m / (1.0 - b1 ** k))))
    n_total = float(sum(item[0] for item in raw))
    clipped = []
    for n_j, delta, e in raw:
        alpha = _alpha(delta, e, cap)
        clipped.append((n_j / n_total, delta, e * alpha))
    acc = torch.zeros_like(state.theta)
    clean = torch.zeros_like(state.theta)
    for weight, delta, e in clipped:
        acc = acc + weight * e
        clean = clean + weight * delta
    n2 = float(torch.dot(acc, acc))
    scale = 1.0
    if n2 > budget:
        scale = math.sqrt(budget / n2)
    injection = scale * acc
    g = clean + injection
    eff, theta_before = fedadam_step(state, g)
    err = abs(train_mod.l2(eff) - train_mod.l2(state.theta - theta_before))
    if not err < 1e-6:
        raise AssertionError(f"A2 failed at round {round_idx}: err={err}")
    train_mod.load_params(model, state.theta)
    return clean, g, eff

def apply_server_input(g, op, round_idx, full_seed):
    if not op:
        return g
    if "in" in op or "hom" in op or "rst" in op:
        c = op.get("in", op.get("hom", op.get("rst")))
        return op_in(g, c)
    if "rot" in op:
        gen = pilot_generator("ROT", round_idx, full_seed)
        return op_rot(g, op["rot"], gen)
    if "noi" in op:
        gen = pilot_generator("NOI", round_idx, full_seed)
        return op_noi(g, op["noi"], gen)
    return g

def touch_rot_noi(g, round_idx, full_seed):
    op_rot(g, 0.7, pilot_generator("ROT", round_idx, full_seed))
    op_noi(g, 0.5, pilot_generator("NOI", round_idx, full_seed))

def paired_summary(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return {"n": n, "mean": None, "sd": None, "lo95": None, "hi95": None, "lo90": None, "hi90": None}
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half95 = T95 * sd / math.sqrt(n)
    half90 = T90 * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "lo95": mean - half95,
        "hi95": mean + half95,
        "lo90": mean - half90,
        "hi90": mean + half90,
    }

def tost_pass(summary, delta):
    if summary["lo90"] is None:
        return False
    return summary["lo90"] >= -float(delta) and summary["hi90"] <= float(delta)

def window_mean(frame):
    rows = frame[frame["round"].isin(WINDOW)]
    if len(rows) != len(WINDOW):
        return None
    return float(rows["test_acc"].mean())

def clean_mean(parts):
    return aggregate(parts)

def weighted_mean_matches(parts):
    return mean(parts)
