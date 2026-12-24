import torch

from model import HEAD

class FiniteFault(RuntimeError):
    def __init__(self, stage, detail, snapshot=None):
        super().__init__(stage)
        self.stage = stage
        self.detail = detail
        self.snapshot = snapshot or {}

class State:
    def __init__(self, theta):
        self.theta = theta.detach().clone()
        self.m = torch.zeros_like(self.theta)
        self.v = torch.zeros_like(self.theta)
        self.t = 0
        self.beta2 = 0.999
        self.eps = 1e-3

def assign_theta(model, theta):
    if theta.ndim != 1:
        raise RuntimeError("theta is not a vector")
    with torch.no_grad():
        offset = 0
        for param in model.parameters():
            count = int(param.numel())
            param.copy_(theta[offset:offset + count].view_as(param))
            offset += count
            if param.untyped_storage().data_ptr() == theta.untyped_storage().data_ptr():
                raise RuntimeError("parameter storage aliases the server vector")
        if offset != int(theta.numel()):
            raise RuntimeError("theta does not match the model")

def flatten(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach()

def _coord_names(mode, slices):
    names = [name for name, _s, _e, _shape in slices]
    present = set(names)
    head = set(HEAD)
    if not head <= present:
        raise RuntimeError("head tensors are not in the live model")
    if mode == "L":
        return set()
    if mode == "C":
        return present
    if mode == "H":
        return head
    if mode == "R":
        return present - head
    raise RuntimeError(mode)

def _stats(name, tensor):
    x = tensor.detach()
    finite = torch.isfinite(x)
    kept = x[finite]
    return {
        "name": name,
        "shape": list(x.shape),
        "dtype": str(x.dtype).replace("torch.", ""),
        "nan": int(torch.isnan(x).sum().item()),
        "inf": int(torch.isinf(x).sum().item()),
        "finite_min": None if kept.numel() == 0 else float(kept.min().to(dtype=torch.float64)),
        "finite_max": None if kept.numel() == 0 else float(kept.max().to(dtype=torch.float64)),
    }

def _fault(stage, tensor, name, extra=None, also=None):
    detail = _stats(name, tensor)
    if extra:
        detail.update(extra)
    snap = {name: tensor.detach().to(device="cpu").clone()}
    for key, value in (also or {}).items():
        snap[key] = value.detach().to(device="cpu").clone()
    raise FiniteFault(stage, detail, snap)

def _summary(v_next, v_hat, eff, theta_next, denom_min, denom_max):
    eff64 = eff.detach().to(dtype=torch.float64)
    return {
        "g2_finite": True,
        "v_finite": True,
        "v_nonnegative": True,
        "vhat_finite": True,
        "vhat_nonnegative": True,
        "v_max": float(v_next.detach().to(dtype=torch.float64).max()),
        "vhat_max": float(v_hat.detach().to(dtype=torch.float64).max()),
        "denom_min": float(denom_min),
        "denom_max": float(denom_max),
        "eff_finite": True,
        "theta_finite": True,
        "zero_frac": float((eff64 == 0).to(dtype=torch.float64).mean()),
        "norm_eff": float(torch.linalg.vector_norm(eff64)),
        "norm_theta": float(torch.linalg.vector_norm(theta_next.detach().to(dtype=torch.float64))),
    }

def server_step(state, g, eta, slices, mode):
    g = g.detach()
    if g.shape != state.theta.shape:
        raise RuntimeError("update shape does not match theta")
    if not torch.isfinite(state.theta).all():
        _fault("THETA", state.theta, "theta", {"where": "current"})
    if not torch.isfinite(state.m).all():
        _fault("V", state.m, "m", {"where": "current"})
    if not torch.isfinite(state.v).all() or not bool((state.v >= 0).all()):
        _fault("V", state.v, "v", {"where": "current"})
    if not torch.isfinite(g).all():
        _fault("AGG_G", g, "g")
    if mode == "SGD":
        eff = g * float(eta)
        theta_next = state.theta + eff
        if not torch.isfinite(eff).all():
            _fault("EFF", eff, "eff")
        if not torch.isfinite(theta_next).all():
            _fault("THETA", theta_next, "theta_next")
        state.theta = theta_next
        empty = torch.zeros((), dtype=torch.float64)
        return eff, _summary(state.v, state.v, eff, theta_next, empty, empty)
    b2 = float(state.beta2)
    eps = float(state.eps)
    t_next = int(state.t) + 1
    g2 = g * g
    if not torch.isfinite(g2).all():
        _fault("G_SQUARE", g2, "g2", {"g_finite_max": _stats("g", g)["finite_max"]}, also={"g": g})
    v_next = b2 * state.v + (1.0 - b2) * g2
    if not torch.isfinite(v_next).all() or not bool((v_next >= 0).all()):
        _fault("V", v_next, "v_next")
    v_hat = v_next / (1.0 - (b2 ** t_next))
    if not torch.isfinite(v_hat).all() or not bool((v_hat >= 0).all()):
        _fault("VHAT", v_hat, "vhat_next")
    chosen = _coord_names(mode, slices)
    m_next = g.detach().clone()
    eff = torch.zeros_like(m_next)
    denom_min = None
    denom_max = None
    for name, start, end, _shape in slices:
        piece = v_hat[start:end]
        if name in chosen:
            denom = torch.sqrt(piece) + eps
        else:
            reduced = piece.mean()
            if not torch.isfinite(reduced) or not bool(reduced >= 0):
                _fault("L_REDUCE", reduced, name, {"where": "mean(vhat)"})
            denom = torch.sqrt(reduced) + eps
        if not torch.isfinite(denom).all() or not bool((denom > 0).all()):
            _fault("DENOM", denom, name)
        eff[start:end] = float(eta) * m_next[start:end] / denom
        dmin = denom.detach().to(dtype=torch.float64).min()
        dmax = denom.detach().to(dtype=torch.float64).max()
        denom_min = dmin if denom_min is None else torch.minimum(denom_min, dmin)
        denom_max = dmax if denom_max is None else torch.maximum(denom_max, dmax)
    if not torch.isfinite(eff).all():
        _fault("EFF", eff, "eff")
    theta_next = state.theta + eff
    if not torch.isfinite(theta_next).all():
        _fault("THETA", theta_next, "theta_next")
    state.t = t_next
    state.m = m_next
    state.v = v_next
    state.theta = theta_next
    return eff, _summary(v_next, v_hat, eff, theta_next, denom_min, denom_max)
