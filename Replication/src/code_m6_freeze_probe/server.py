import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

def configure_runtime():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

class ServerState:
    def __init__(self, theta, m, v, t, tau, beta1, beta2, eps, bias_correction):
        self.theta = theta
        self.m = m
        self.v = v
        self.t = int(t)
        self.tau = float(tau)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.bias_correction = bool(bias_correction)

    def clone(self):
        return ServerState(
            self.theta.clone(),
            self.m.clone(),
            self.v.clone(),
            self.t,
            self.tau,
            self.beta1,
            self.beta2,
            self.eps,
            self.bias_correction,
        )

def initial_state(theta, cfg):
    server = cfg["server"]
    return ServerState(
        theta=theta.detach().clone(),
        m=torch.zeros_like(theta),
        v=torch.zeros_like(theta),
        t=0,
        tau=server["tau"],
        beta1=server["beta1"],
        beta2=server["beta2"],
        eps=server["eps"],
        bias_correction=server["bias_correction"],
    )

def fedadam_step(state, g):
    g = g.detach()
    if g.shape != state.theta.shape or g.ndim != 1:
        raise RuntimeError(f"A3/g shape {tuple(g.shape)} vs theta {tuple(state.theta.shape)}")
    if state.m.shape != state.theta.shape or state.v.shape != state.theta.shape:
        raise RuntimeError("A3: m/v shape drifted from theta")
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
    eff = state.tau * m_hat / (torch.sqrt(v_hat) + state.eps)
    theta_before = state.theta.detach().clone()
    state.theta = theta_before + eff
    return eff, theta_before
