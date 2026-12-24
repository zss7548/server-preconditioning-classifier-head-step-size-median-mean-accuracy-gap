import inspect
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

import mechA_lib as mech
from data import ROOT
from model import RN8GN, flatten_params
from phaseE_lib import create_vary_model
from server import ServerState, configure_runtime
from train import LOCAL_LR, LOCAL_MOMENTUM, LOCAL_DAMPENING, LOCAL_WEIGHT_DECAY, LOCAL_NESTEROV

PROJECT = ROOT.parent
OUT = PROJECT / "out" / "B"
SEED = 20261202

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    return {"name": name, "pass": bool(ok), "detail": detail}

def hand_count():
    def conv3(cin, cout):
        return cin * cout * 9

    def conv1(cin, cout):
        return cin * cout

    def gn(channels):
        return 2 * channels

    total = conv3(3, 16) + gn(16)
    total += conv3(16, 16) + gn(16) + conv3(16, 16) + gn(16)
    total += conv3(16, 32) + gn(32) + conv3(32, 32) + gn(32) + conv1(16, 32) + gn(32)
    total += conv3(32, 64) + gn(64) + conv3(64, 64) + gn(64) + conv1(32, 64) + gn(64)
    total += 64 * 10 + 10
    return total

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

def _hand_layer(gs, tau, beta2, eps, slices):
    theta = np.zeros(gs[0].shape[0], dtype=np.float64)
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

def _hand_global(gs, tau, beta2, eps):
    theta = np.zeros(gs[0].shape[0], dtype=np.float64)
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

def test_y1():
    model = RN8GN()
    batch = torch.zeros(4, 3, 32, 32)
    with torch.no_grad():
        out = model(batch)
    rows = [(name, int(param.numel())) for name, param in model.named_parameters()]
    total = sum(n for _name, n in rows)
    expected = hand_count()
    largest = max(n for _name, n in rows)
    share = largest / total
    buffers = list(model.buffers())
    lines = ["# rn8gn 参数张量", ""]
    for name, n in rows:
        lines.append(f"- {name}: {n}，占比 {n / total:.6f}")
    lines.append("")
    lines.append(f"参数总数 {total}。手算 {expected}。最大张量占比 {share:.6f}。")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "FACTS_B.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok = out.shape == (4, 10) and total == expected and not buffers and share <= 0.8
    if share > 0.8:
        (OUT / "QUESTIONS_B.md").write_text(
            "rn8gn 最大参数张量占比超过 80%，架构没有起到参数分布更均衡的作用。\n",
            encoding="utf-8",
        )
    detail = f"形状 {tuple(out.shape)}，参数 {total}，手算 {expected}，最大占比 {share:.4f}，张量 {len(rows)} 个"
    return check("Y1", ok, detail)

def test_y2():
    os.environ["B_MODEL"] = "rn8gn"
    first = flatten_params(create_vary_model(torch.device("cpu"), 7401))
    second = flatten_params(create_vary_model(torch.device("cpu"), 7401))
    same = torch.equal(first, second)
    return check("Y2", same, "同一 full_seed 两次初始化逐位相同" if same else "两次初始化不一致")

def test_y3():
    torch.manual_seed(0)
    model = RN8GN()
    opt = torch.optim.SGD(
        model.parameters(),
        lr=LOCAL_LR,
        momentum=LOCAL_MOMENTUM,
        dampening=LOCAL_DAMPENING,
        weight_decay=LOCAL_WEIGHT_DECAY,
        nesterov=LOCAL_NESTEROV,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    finite = True
    last = None
    for _step in range(2):
        xb = torch.randn(32, 3, 32, 32)
        yb = torch.randint(0, 10, (32,))
        opt.zero_grad(set_to_none=False)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        last = float(loss.detach())
        finite = finite and np.isfinite(last)
    return check("Y3", finite, f"两步之后 loss {last}")

def test_y4():
    import gate_lib as gate
    from server import fedadam_step

    os.environ["B_MODEL"] = "rn8gn"
    named = gate.param_slices(RN8GN())
    spans = [(start, end) for _name, start, end in named]
    n = spans[-1][1]
    rng = np.random.Generator(np.random.PCG64(SEED))
    gs = []
    for scale in (1.0, 10.0, 0.1):
        g = rng.normal(size=n)
        for index, (start, end) in enumerate(spans):
            g[start:end] *= scale * (0.25 + (index % 5))
        gs.append(g)
    ref = _hand_layer(gs, 0.01, 0.999, 1e-3, spans)
    state = _blank(n)
    worst = 0.0
    for g, answer in zip(gs, ref):
        eff, _before = mech.layer_rms_step(state, torch.tensor(g, dtype=torch.float64), 0.01, named)
        worst = max(worst, _rel(eff.detach().cpu().numpy(), answer))
    ok = worst <= 1e-6
    ref_g = _hand_global(gs, 0.01, 0.999, 1e-3)
    state = _blank(n)
    worst_g = 0.0
    for g, answer in zip(gs, ref_g):
        eff, _before = mech.global_rms_step(state, torch.tensor(g, dtype=torch.float64), 0.01)
        worst_g = max(worst_g, _rel(eff.detach().cpu().numpy(), answer))
    ok = ok and worst_g <= 1e-6
    g = torch.ones(n, dtype=torch.float64)
    g[1::2] = -1.0
    states = [_blank(n) for _ in range(3)]
    for item in states:
        item.tau = 0.01
        item.eps = 1e-3
        item.beta1 = 0.0
    eff_c, _b = fedadam_step(states[0], g.clone())
    eff_l, _b = mech.layer_rms_step(states[1], g.clone(), 0.01, named)
    eff_g, _b = mech.global_rms_step(states[2], g.clone(), 0.01)
    worst_c = max(
        _rel(eff_l.detach().cpu().numpy(), eff_c.detach().cpu().numpy()),
        _rel(eff_g.detach().cpu().numpy(), eff_c.detach().cpu().numpy()),
    )
    ok = ok and worst_c <= 1e-7
    start, end = spans[0]
    flat_g = torch.zeros(n, dtype=torch.float64)
    flat_g[start:end:2] = 0.5
    flat_g[start + 1:end:2] = -0.5
    flat_g[end:] = torch.linspace(0.1, 0.4, n - end)
    left = _blank(n)
    right = _blank(n)
    varied = torch.linspace(1.0, 4.0, n, dtype=torch.float64)
    varied[start:end] = 1.0
    for item in (left, right):
        item.v = varied.clone()
        item.tau = 0.01
        item.eps = 1e-3
        item.beta1 = 0.0
    eff_c, _b = fedadam_step(left, flat_g.clone())
    eff_l, _b = mech.layer_rms_step(right, flat_g.clone(), 0.01, named)
    worst_flat = _rel(eff_l[start:end].detach().cpu().numpy(), eff_c[start:end].detach().cpu().numpy())
    ok = ok and worst_flat <= 1e-7
    u = torch.tensor(rng.normal(size=n), dtype=torch.float64)
    base = torch.tensor(rng.normal(size=n), dtype=torch.float64)
    glob, layer = mech.graft_updates(u, base, named)
    glob_rel = _rel(np.linalg.norm(glob.numpy()), np.linalg.norm(u.numpy()))
    glob_cos = mech._cos(glob, base)
    ok = ok and glob_rel <= 1e-6 and glob_cos >= 1.0 - 1e-9
    zero_at = spans[len(spans) // 2]
    g2 = base.clone()
    g2[zero_at[0]:zero_at[1]] = 0
    _glob2, layer2 = mech.graft_updates(u, g2, named)
    zero_norm = float(torch.linalg.vector_norm(layer2[zero_at[0]:zero_at[1]]))
    ok = ok and zero_norm == 0.0
    detail = (
        f"逐层 {worst:.3e}，全局 {worst_g:.3e}，常值幅度 {worst_c:.3e}，"
        f"平坦张量 {worst_flat:.3e}，嫁接相对差 {glob_rel:.3e}，零切片范数 {zero_norm:.3e}"
    )
    return check("Y4", ok, detail)

def test_y5():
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
        "run_id": "y5", "server": "S0", "agg": "umean", "step": 1.0,
        "full_seed": 7001, "end": 3, "phase": "tune", "model": "rn8gn",
    }
    dest = OUT / "_y5"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    mech.evaluate = wrapped
    os.environ["B_MODEL"] = "rn8gn"
    try:
        rows, _clients, _r, _d, _l, _t = mech.run_mecha(spec, pack, torch.device("cpu"), record_diag=False)
        pd.DataFrame(rows).to_parquet(dest / "metrics.parquet", index=False)
    finally:
        mech.evaluate = original
    frame = pd.read_parquet(dest / "metrics.parquet")
    banned = [name for name in frame.columns if "test" in name.lower()]
    ok = path_ok and not banned and test_ptr not in seen and pack.x_test is None
    shutil.rmtree(dest)
    return check("Y5", ok, f"路径不含测试集 {path_ok}，列 {list(frame.columns)}，调用未碰到测试张量 {test_ptr not in seen}")

def test_y6():
    import gate_lib as gate
    from train import get_device
    device = get_device()
    spec = {
        "run_id": "y6", "server": "S0", "agg": "umean", "step": 1.0,
        "full_seed": 7401, "end": 3, "phase": "tune", "model": "rn8gn",
    }
    os.environ["B_MODEL"] = "rn8gn"
    pack, _c, _y, _m = gate.load_pack(7401)
    first, *_rest = mech.run_mecha(spec, pack, device, record_diag=False)
    pack2, _c, _y, _m = gate.load_pack(7401)
    second, *_rest = mech.run_mecha(spec, pack2, device, record_diag=False)
    same = all(a["probe_loss"] == b["probe_loss"] for a, b in zip(first, second))
    return check("Y6", same, "probe_loss 逐位相同" if same else "probe_loss 不一致")

def test_y7():
    import gate_lib as gate
    from train import get_device
    device = get_device()
    spec = {
        "run_id": "y7", "server": "S0", "agg": "umean", "step": 1.0,
        "full_seed": 7401, "end": 5, "phase": "tune", "model": "rn8gn",
    }
    os.environ["B_MODEL"] = "rn8gn"
    pack, _c, _y, _m = gate.load_pack(7401)
    plain, *_rest = mech.run_mecha(spec, pack, device, record_diag=False)
    pack2, _c, _y, _m = gate.load_pack(7401)
    diag, *_rest = mech.run_mecha(spec, pack2, device, record_diag=True)
    same = [a["probe_loss"] == b["probe_loss"] for a, b in zip(plain, diag)]
    ok = all(same[1:6]) and len(same) >= 6
    return check("Y7", ok, "第 1–5 轮 probe_loss 逐位相同" if ok else "probe_loss 不一致")

def test_y8():
    import gate_lib as gate
    from train import get_device
    device = get_device()
    saved = PROJECT / "out" / "mechA" / "confirm" / "S0_umean_1_s7301" / "metrics.parquet"
    if not saved.exists():
        return check("Y8", False, "A 的 S0 umean 种子 7301 确认记录还不存在")
    reference = pd.read_parquet(saved, columns=["round", "probe_loss"])
    spec = {
        "run_id": "y8", "server": "S0", "agg": "umean", "step": 1.0,
        "full_seed": 7301, "end": 5, "phase": "confirm", "model": "smallcnn",
    }
    os.environ["B_MODEL"] = "smallcnn"
    pack, _c, _y, _m = gate.load_pack(7301)
    rows, *_rest = mech.run_mecha(spec, pack, device, record_diag=False)
    got = {int(row["round"]): row["probe_loss"] for row in rows if int(row["round"]) <= 5}
    ref = {
        int(row.round): float(row.probe_loss)
        for row in reference.itertuples(index=False)
        if int(row.round) <= 5
    }
    same = got == ref
    return check("Y8", same, "原 CNN 第 1–5 轮 probe_loss 与 A 逐位相同" if same else "与 A 的 probe_loss 不一致")

def run_gpu():
    configure_runtime()
    results = [test_y6(), test_y7(), test_y8()]
    payload = {"pass": all(item["pass"] for item in results), "results": results}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tests_B_gpu.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not payload["pass"]:
        raise SystemExit(1)

def main():
    configure_runtime()
    results = [test_y1(), test_y2(), test_y3(), test_y4(), test_y5()]
    payload = {"pass": all(item["pass"] for item in results), "results": results}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tests_B_cpu.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# B 的 CPU 测试", ""]
    for item in results:
        lines.append(f"- {item['name']}: {'通过' if item['pass'] else '不通过'}。{item['detail']}")
    (OUT / "tests_B_cpu.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not payload["pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
