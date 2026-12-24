import importlib.util
import inspect
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

import mechA_lib as mech
from data import ROOT
from server import ServerState, configure_runtime
from train import get_device

OUT = ROOT / "out" / "mechA"
SEED = 20261202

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

def _blank(n, beta1=0.0):
    theta = torch.zeros(n, dtype=torch.float64)
    return ServerState(
        theta, torch.zeros_like(theta), torch.zeros_like(theta),
        0, 0.01, float(beta1), 0.999, 1e-3, True,
    )

def _hand_layer(theta, gs, tau, beta2, eps, slices):
    theta = np.asarray(theta, dtype=np.float64).copy()
    v = np.zeros_like(theta)
    t = 0
    outs = []
    for g in gs:
        t += 1
        g = np.asarray(g, dtype=np.float64)
        v = beta2 * v + (1.0 - beta2) * g * g
        vhat = v / (1.0 - beta2 ** t)
        u = np.zeros_like(g)
        for start, end in slices:
            denom = np.sqrt(vhat[start:end].mean()) + eps
            u[start:end] = tau * g[start:end] / denom
        theta = theta + u
        outs.append(u.copy())
    return outs

def _hand_global(theta, gs, tau, beta2, eps):
    theta = np.asarray(theta, dtype=np.float64).copy()
    v = np.zeros_like(theta)
    t = 0
    outs = []
    for g in gs:
        t += 1
        g = np.asarray(g, dtype=np.float64)
        v = beta2 * v + (1.0 - beta2) * g * g
        vhat = v / (1.0 - beta2 ** t)
        u = tau * g / (np.sqrt(vhat.mean()) + eps)
        theta = theta + u
        outs.append(u.copy())
    return outs

def test_x1():
    slices = [(0, 2), (2, 5), (5, 9)]
    named = [("a", 0, 2), ("b", 2, 5), ("c", 5, 9)]
    rng = np.random.Generator(np.random.PCG64(SEED))
    gs = []
    for scale in (1.0, 10.0, 0.1):
        g = rng.normal(size=9)
        g[:2] *= scale
        g[2:5] *= scale * 3
        g[5:] *= scale * 0.2
        gs.append(g)
    ref = _hand_layer(np.zeros(9), gs, 0.01, 0.999, 1e-3, slices)
    state = _blank(9)
    worst = 0.0
    for g, answer in zip(gs, ref):
        eff, _before = mech.layer_rms_step(state, torch.tensor(g, dtype=torch.float64), 0.01, named)
        worst = max(worst, _rel(eff.detach().cpu().numpy(), answer))
    return check("X1", worst <= 1e-6, f"最大相对差 {worst:.3e}")

def test_x2():
    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    gs = [rng.normal(size=9) * scale for scale in (1.0, 4.0, 0.3)]
    ref = _hand_global(np.zeros(9), gs, 0.01, 0.999, 1e-3)
    state = _blank(9)
    worst = 0.0
    for g, answer in zip(gs, ref):
        eff, _before = mech.global_rms_step(state, torch.tensor(g, dtype=torch.float64), 0.01)
        worst = max(worst, _rel(eff.detach().cpu().numpy(), answer))
    return check("X2", worst <= 1e-6, f"最大相对差 {worst:.3e}")

def test_x3():
    from server import fedadam_step
    g = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
    named = [("a", 0, 3), ("b", 3, 6), ("c", 6, 9)]
    states = [_blank(9) for _ in range(3)]
    for state in states:
        state.tau = 0.01
        state.eps = 1e-3
        state.beta1 = 0.0
    eff_c, _b = fedadam_step(states[0], g.clone())
    eff_l, _b = mech.layer_rms_step(states[1], g.clone(), 0.01, named)
    eff_g, _b = mech.global_rms_step(states[2], g.clone(), 0.01)
    worst = max(
        _rel(eff_l.detach().cpu().numpy(), eff_c.detach().cpu().numpy()),
        _rel(eff_g.detach().cpu().numpy(), eff_c.detach().cpu().numpy()),
    )
    return check("X3", worst <= 1e-7, f"最大相对差 {worst:.3e}")

def test_x4():
    from server import fedadam_step
    named = [("flat", 0, 4), ("varied", 4, 8)]
    g = torch.tensor([0.5, -0.5, 0.5, -0.5, 0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    left = _blank(8)
    right = _blank(8)
    for state in (left, right):
        state.v = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
        state.tau = 0.01
        state.eps = 1e-3
        state.beta1 = 0.0
    eff_c, _b = fedadam_step(left, g.clone())
    eff_l, _b = mech.layer_rms_step(right, g.clone(), 0.01, named)
    worst = _rel(eff_l[:4].detach().cpu().numpy(), eff_c[:4].detach().cpu().numpy())
    return check("X4", worst <= 1e-7, f"平坦张量最大相对差 {worst:.3e}")

def test_x5():
    rng = np.random.Generator(np.random.PCG64(SEED + 2))
    u = torch.tensor(rng.normal(size=10), dtype=torch.float64)
    g = torch.tensor(rng.normal(size=10), dtype=torch.float64)
    slices = [("a", 0, 3), ("b", 3, 7), ("c", 7, 10)]
    glob, layer = mech.graft_updates(u, g, slices)
    glob_rel = _rel(np.linalg.norm(glob.numpy()), np.linalg.norm(u.numpy()))
    glob_cos = mech._cos(glob, g)
    ok = glob_rel <= 1e-6 and glob_cos >= 1.0 - 1e-9
    details = [f"全局相对差 {glob_rel:.3e}，余弦 {glob_cos:.12f}"]
    for name, start, end in slices:
        rel = _rel(np.linalg.norm(layer[start:end].numpy()), np.linalg.norm(u[start:end].numpy()))
        cos = mech._cos(layer[start:end], g[start:end])
        ok = ok and rel <= 1e-6 and cos >= 1.0 - 1e-9
        details.append(f"{name} 相对差 {rel:.3e}，余弦 {cos:.12f}")
    g2 = g.clone()
    g2[3:7] = 0
    _glob2, layer2 = mech.graft_updates(u, g2, slices)
    ok = ok and float(torch.linalg.vector_norm(layer2[3:7])) == 0.0
    details.append(f"零切片范数 {float(torch.linalg.vector_norm(layer2[3:7])):.3e}")
    return check("X5", ok, "；".join(details))

def test_x6(device):
    source = inspect.getsource(mech._observe_tune)
    path_ok = "x_test" not in source and "y_test" not in source
    import gate_lib as gate
    pack, _c, _y, _m = gate.load_pack(7001)
    test_ptr = int(pack.x_test.data_ptr())
    seen = []
    original = mech.evaluate

    def wrapped(model, x, y, batch):
        seen.append(None if x is None else int(x.data_ptr()))
        return original(model, x, y, batch)

    spec = {
        "run_id": "x6", "server": "S0", "agg": "umean", "step": 1.0,
        "full_seed": 7001, "end": 3, "phase": "tune",
    }
    dest = OUT / "_x6"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    mech.evaluate = wrapped
    try:
        rows, _clients, _r, _d, _l, _t = mech.run_mecha(spec, pack, device, record_diag=False)
        pd.DataFrame(rows).to_parquet(dest / "metrics.parquet", index=False)
    finally:
        mech.evaluate = original
    frame = pd.read_parquet(dest / "metrics.parquet")
    banned = [name for name in frame.columns if "test" in name.lower()]
    values = " ".join(str(v) for v in frame.columns)
    ok = path_ok and not banned and "test_acc" not in values and test_ptr not in seen and pack.x_test is None
    shutil.rmtree(dest)
    return check("X6", ok, f"路径不含测试集 {path_ok}，列 {list(frame.columns)}，调用未碰到测试张量 {test_ptr not in seen}")

def test_x7(device):
    import gate_lib as gate
    spec = {
        "run_id": "x7", "server": "S0", "agg": "umean", "step": 1.0,
        "full_seed": 7301, "end": 5, "phase": "confirm",
    }
    pack, _c, _y, _m = gate.load_pack(7301)
    plain, *_rest = mech.run_mecha(spec, pack, device, record_diag=False)
    pack2, _c, _y, _m = gate.load_pack(7301)
    diag, *_rest = mech.run_mecha(spec, pack2, device, record_diag=True)
    same = all(a["probe_loss"] == b["probe_loss"] for a, b in zip(plain, diag))
    return check("X7", same, "probe_loss 1-5 逐位相同" if same else "probe_loss 不一致")

def _restore_targets():
    return [
        ROOT / "out" / "fix1" / "tests_fix1.json",
        ROOT / "out" / "fix1" / "tests_fix1_report.md",
        ROOT / "out" / "preview" / "tests_report.json",
        ROOT / "out" / "preview" / "tests_report.md",
        ROOT / "out" / "gate" / "tests_gate.json",
        ROOT / "out" / "gate" / "tests_gate.md",
    ]

def _load(name):
    path = ROOT / "tests" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_previous():
    kept = {path: path.read_bytes() for path in _restore_targets() if path.exists()}
    test_fix1 = _load("test_fix1")
    test_gate = _load("test_gate")
    try:
        test_fix1.main()
        fix = json.loads((ROOT / "out" / "fix1" / "tests_fix1.json").read_text(encoding="utf-8"))
        gate_results = [test_gate.test_w1(), test_gate.test_w2(), test_gate.test_w3(), test_gate.test_w4()]
    finally:
        for path, data in kept.items():
            path.write_bytes(data)
    return fix["results"], gate_results

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configure_runtime()
    device = get_device()
    results = [
        test_x1(), test_x2(), test_x3(), test_x4(), test_x5(),
        test_x6(device), test_x7(device),
    ]
    fix_results, gate_results = test_previous()
    results.extend(fix_results)
    results.extend(gate_results)
    payload = {"results": results, "pass": all(item["pass"] for item in results)}
    (OUT / "tests_mechA.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# mechA 测试", ""]
    for item in results:
        lines.append(f"- {item['name']}: {'通过' if item['pass'] else '不通过'}。{item['detail']}")
    lines.append("")
    (OUT / "tests_mechA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    if not payload["pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    sys.exit(main())
