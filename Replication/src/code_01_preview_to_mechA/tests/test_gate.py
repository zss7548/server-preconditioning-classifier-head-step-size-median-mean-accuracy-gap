import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch

import gate_lib as gate
import pv_lib as pv
from data import ROOT
from model import flatten_params, load_params
from phaseE_lib import create_vary_model, install_vary_all
from server import ServerState, configure_runtime, fedadam_step, initial_state
from train import evaluate, get_device

OUT = ROOT / "out" / "gate"

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    return {"name": name, "pass": bool(ok), "detail": detail}

def _rel(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = np.max(np.abs(got - ref))
    denom = np.max(np.abs(ref))
    if denom == 0.0:
        return float(diff)
    return float(diff / denom)

def _state(theta, beta1):
    return ServerState(
        theta=theta.clone(), m=torch.zeros_like(theta), v=torch.zeros_like(theta),
        t=0, tau=0.01, beta1=beta1, beta2=0.999, eps=1e-3, bias_correction=True,
    )

def _fedadam_frozen(state, g):
    g = g.detach()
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

def test_w1():
    gen = np.random.default_rng(20261202)
    theta0 = gen.standard_normal(16)
    gs = [gen.standard_normal(16) for _ in range(3)]
    eta = 0.1
    m = np.zeros(16)
    theta = theta0.copy()
    hand_m = []
    hand_theta = []
    for g in gs:
        m = 0.9 * m + g
        theta = theta + eta * m
        hand_m.append(m.copy())
        hand_theta.append(theta.copy())
    state = _state(torch.tensor(theta0, dtype=torch.float64), 0.9)
    got_m = []
    got_theta = []
    for g in gs:
        gate.heavy_ball_step(state, torch.tensor(g, dtype=torch.float64), eta)
        got_m.append(state.m.detach().numpy())
        got_theta.append(state.theta.detach().numpy())
    err = max(_rel(a, b) for a, b in list(zip(got_m, hand_m)) + list(zip(got_theta, hand_theta)))
    return check("W1", err <= 1e-6, f"最大相对差 {err:.3e}")

def test_w2():
    stream = np.random.default_rng(20261203)
    theta0 = stream.standard_normal(16)
    gs = [stream.standard_normal(16) for _ in range(3)]
    beta2 = 0.999
    eps = 1e-3
    tau = 0.01
    theta = theta0.copy()
    v = np.zeros(16)
    hand = []
    for t, g in enumerate(gs, start=1):
        v = beta2 * v + (1.0 - beta2) * (g * g)
        vhat = v / (1.0 - beta2 ** t)
        theta = theta + tau * g / (np.sqrt(vhat) + eps)
        hand.append(theta.copy())
    state = _state(torch.tensor(theta0, dtype=torch.float64), 0.0)
    state.tau = tau
    state.eps = eps
    state.beta2 = beta2
    got = []
    for g in gs:
        fedadam_step(state, torch.tensor(g, dtype=torch.float64))
        got.append(state.theta.detach().numpy().copy())
    err = max(_rel(a, b) for a, b in zip(got, hand))
    return check("W2", err <= 1e-6, f"最大相对差 {err:.3e}")

def test_w3():
    gen = torch.Generator(device="cpu")
    gen.manual_seed(4)
    theta = torch.randn(32, generator=gen, dtype=torch.float32)
    gs = [torch.randn(32, generator=gen, dtype=torch.float32) for _ in range(3)]
    live = _state(theta, 0.9)
    frozen = _state(theta, 0.9)
    same = True
    for g in gs:
        fedadam_step(live, g.clone())
        _fedadam_frozen(frozen, g.clone())
        if not (torch.equal(live.theta, frozen.theta) and torch.equal(live.m, frozen.m) and torch.equal(live.v, frozen.v)):
            same = False
            break
    return check("W3", same and live.t == frozen.t, f"逐位相同 {same}，t {live.t}")

def _replay_preview(name):
    path = ROOT / "out" / "preview" / "pv3" / name
    job = json.loads((path / "spec.json").read_text(encoding="utf-8"))
    seed = int(job["full_seed"])
    install_vary_all(seed)
    cfg = pv.make_cfg(job["step"], 1000)
    if int(cfg["server"]["rounds"]) != 1000:
        raise RuntimeError("R was not set to 1000")
    device = get_device()
    model = create_vary_model(device, seed)
    state = initial_state(flatten_params(model), cfg)
    state.eps = pv.EPS
    pack, _clients, _y, _moved = gate.load_pack(seed)
    load_params(model, state.theta)
    saved = pd.read_parquet(path / "metrics.parquet", columns=["round", "probe_loss"])
    probes = []
    for rnd in range(1, 6):
        parts, _records, steps = pv._one_round(model, pack, cfg, state, rnd, seed, "E", None)
        g = pv._aggregate(job["agg"], parts, steps)
        if job["server"] == "fedadam":
            state.tau = float(job["step"])
            state.eps = pv.EPS
            fedadam_step(state, g)
        else:
            pv.server_sgd_step(state, g, job["step"])
        load_params(model, state.theta)
        probe, _acc = evaluate(model, pack.x_probe, pack.y_probe, 500)
        saved_probe = float(saved.loc[saved["round"] == rnd, "probe_loss"].iloc[0])
        probes.append(float(probe) == saved_probe)
    return name, probes

def test_w4():
    names = ("sgd_E_umean_1_s7101", "fedadam_E_umean_0.005_s7101")
    details = []
    ok = True
    for name in names:
        actual = ROOT / "out" / "preview" / "pv3" / name
        if not actual.exists():
            return check("W4", False, f"找不到 {name}")
        label, probes = _replay_preview(name)
        good = all(probes)
        ok = ok and good
        details.append(f"{label} {all(probes)}")
    return check("W4", ok, "；".join(details))

def test_w5(device):
    spec = {
        "run_id": "sanity", "server": "S0", "agg": "umean", "step": 1.0,
        "full_seed": 7201, "end": 5,
    }
    pack, _c, _y, _m = gate.load_pack(7201)
    plain, _clients, _r, _l, _t = gate.run_gate(spec, pack, device, record_diag=False)
    diag, _c2, _r2, _l2, _t2 = gate.run_gate(spec, pack, device, record_diag=True)
    mismatches = [
        f"{a['round']}: {a['probe_loss']!r} != {b['probe_loss']!r}"
        for a, b in zip(plain, diag) if a["probe_loss"] != b["probe_loss"]
    ]
    return check("W5", not mismatches, "probe_loss 1-5 逐位相同" if not mismatches else "; ".join(mismatches))

def main():
    configure_runtime()
    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    results = [test_w1(), test_w2(), test_w3(), test_w4(), test_w5(device)]
    payload = {"results": results, "pass": all(item["pass"] for item in results)}
    (OUT / "tests_gate.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# gate 服务器检查", ""]
    for item in results:
        lines.append(f"- {item['name']}: {'通过' if item['pass'] else '不通过'}。{item['detail']}")
    lines.append("")
    (OUT / "tests_gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    if not payload["pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
