import importlib.util
import os
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import torch

import gate_lib as gate
import mechA_lib as mech
from aggregators import coordinate_median
from model import SmallCNN
from server import ServerState

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)

def _model_state(g_scale=0.2, v_mode="vary"):
    model = SmallCNN()
    slices = gate.param_slices(model)
    n = slices[-1][2]
    g = torch.linspace(-g_scale, g_scale, n, dtype=torch.float64)
    if v_mode == "vary":
        v = torch.linspace(0.05, 1.5, n, dtype=torch.float64)
    elif v_mode == "const":
        v = torch.full((n,), 0.4, dtype=torch.float64)
    else:
        v = torch.zeros(n, dtype=torch.float64)
    state = ServerState(torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64), v, 0, 0.00125, 0.0, 0.999, 1e-3, True)
    return model, slices, g, state

def _load_old():
    path = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("old_mech_f", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_projection():
    weight = torch.randn(10, 128, dtype=torch.float64)
    bias = torch.randn(10, dtype=torch.float64)
    q_w, n_w = mech._project_head("fc2.weight", weight.reshape(-1))
    q_b, n_b = mech._project_head("fc2.bias", bias)
    q_img = q_w.view(10, 128)
    col_sum = float(q_img.sum(dim=0).abs().max())
    bias_sum = abs(float(q_b.sum()))
    q2, _n2 = mech._project_head("fc2.weight", q_w)
    orth = abs(float(torch.dot(q_w, n_w)))
    idem = float((q2 - q_w).abs().max())
    check("P1", col_sum < 1e-10 and bias_sum < 1e-10 and idem < 1e-12 and orth < 1e-8,
          "投影轴、幂等与正交")

def test_softmax():
    weight = torch.randn(10, 128, dtype=torch.float64)
    bias = torch.randn(10, dtype=torch.float64)
    features = torch.randn(6, 128, dtype=torch.float64)
    shift = torch.randn(128, dtype=torch.float64)
    const = torch.randn((), dtype=torch.float64)
    first = torch.softmax(features @ weight.T + bias, dim=-1)
    second = torch.softmax(features @ (weight + shift).T + (bias + const), dim=-1)
    gap = float((first - second).abs().max())
    check("P2", gap < 1e-10, "共同类别偏移不改变 softmax")

def test_three():
    rows = torch.tensor([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]], dtype=torch.float64)
    sums = rows.sum(dim=1)
    mean = rows.mean(dim=0)
    order = torch.sort(rows, dim=0).values
    median = order[1]
    pure = float((median - median.mean()).abs().max())
    check("P3", torch.equal(sums, torch.zeros(3)) and torch.equal(mean, torch.zeros(3)) and pure == 0.0,
          "三客户端例子的均值是零、中位数是共同偏移")
    parts = [(i, 1, rows[i].to(dtype=torch.float32)) for i in range(3)]
    try:
        coordinate_median(parts)
        rejected = False
    except RuntimeError:
        rejected = True
    check("P3b", rejected, "正式中位数仍要求 10 个客户端")

def test_match():
    _model, slices, g, state = _model_state()
    other = ServerState(state.theta.clone(), state.m.clone(), state.v.clone(), 0, 0.00125, 0.0, 0.999, 1e-3, True)
    eff_f, _ = mech.head_centered_norm_step(state, g.clone(), 0.00125, slices, mech.HEAD_CNN)
    eff_l, _ = mech.layer_rms_step(other, g.clone(), 0.00125, slices)
    same_nonhead = True
    props = True
    for name, start, end in slices:
        if name not in mech.HEAD_CNN:
            same_nonhead = same_nonhead and torch.equal(eff_f[start:end], eff_l[start:end])
            continue
        u_c = 0.00125 * g[start:end] / (torch.sqrt(state.v[start:end] / (1 - 0.999 ** state.t)) + 1e-3)
        u_l = 0.00125 * g[start:end] / (torch.sqrt((state.v[start:end] / (1 - 0.999 ** state.t)).mean()) + 1e-3)
        got = eff_f[start:end]
        q_f, n_f = mech._project_head(name, got)
        q_c, n_c = mech._project_head(name, u_c)
        q_l, _n_l = mech._project_head(name, u_l)
        cos = float(torch.dot(q_f, q_l) / (torch.linalg.vector_norm(q_f) * torch.linalg.vector_norm(q_l)))
        props = props and abs(float(torch.linalg.vector_norm(got) - torch.linalg.vector_norm(u_c))) < 1e-8
        props = props and abs(float(torch.linalg.vector_norm(q_f) - torch.linalg.vector_norm(q_c))) < 1e-8
        props = props and float(torch.linalg.vector_norm(n_f - n_c)) < 1e-8
        props = props and cos > 1.0 - 1e-8
    moments = torch.equal(state.m, other.m) and torch.equal(state.v, other.v) and state.t == other.t == 1
    check("P4", same_nonhead and props and moments, "F 匹配范数与共同偏移，非头部等于 L，矩只更新一次")

def test_branches():
    _model, slices, g, state = _model_state(v_mode="const")
    eff_f, _ = mech.head_centered_norm_step(state, g.clone(), 0.00125, slices, mech.HEAD_CNN)
    other = ServerState(torch.zeros_like(state.theta), torch.zeros_like(state.theta), torch.full_like(state.v, 0.4), 0, 0.00125, 0.0, 0.999, 1e-3, True)
    eff_l, _ = mech.layer_rms_step(other, g.clone(), 0.00125, slices)
    zero = torch.zeros_like(g)
    base = ServerState(torch.zeros_like(g), torch.zeros_like(g), torch.full_like(g, 0.4), 0, 0.00125, 0.0, 0.999, 1e-3, True)
    eff_z, _ = mech.head_centered_norm_step(base, zero, 0.00125, slices, mech.HEAD_CNN)
    n = 4 + 1280 + 10
    synth = [("stem", 0, 4), ("fc2.weight", 4, 1284), ("fc2.bias", 1284, 1294)]
    v = torch.linspace(0.2, 2.0, n, dtype=torch.float64)
    m = torch.zeros(n, dtype=torch.float64)
    image = v[4:1284].view(10, 128)
    pure = torch.randn(1, 128, dtype=torch.float64).expand(10, 128)
    m[4:1284] = ((torch.sqrt(image) + 1e-3) * pure).reshape(-1)
    v[1284:] = 0.5
    m[1284:] = 0.2
    eff_b, _marks = mech.centered_norm_update(m, v, 0.00125, 1e-3, synth, mech.HEAD_CNN)
    q_b, _n_b = mech._project_head("fc2.weight", eff_b[4:1284])
    m_bad = torch.randn(n, dtype=torch.float64)
    m_bad[4:1284] = torch.randn(1, 128, dtype=torch.float64).expand(10, 128).reshape(-1)
    stopped = False
    try:
        mech.centered_norm_update(m_bad, v, 0.00125, 1e-3, synth, mech.HEAD_CNN)
    except mech.HeadStop as exc:
        stopped = exc.kind == "DEGENERATE_DIRECTION"
    m_near = m_bad.clone()
    m_near[4:1284] = m_near[4:1284] + torch.randn(10, 128, dtype=torch.float64).reshape(-1) * 1e-16
    near = False
    try:
        mech.centered_norm_update(m_near, v, 0.00125, 1e-3, synth, mech.HEAD_CNN)
    except mech.HeadStop as exc:
        near = exc.kind == "NEAR_DEGENERATE_DIRECTION"
    before = torch.random.get_rng_state()
    mech.centered_norm_update(m, v.clone(), 0.00125, 1e-3, synth, mech.HEAD_CNN)
    after = torch.random.get_rng_state()
    same = float((eff_f - eff_l).abs().max()) < 1e-10
    centered_gone = float(torch.linalg.vector_norm(q_b)) < 1e-10
    check("P5", same and torch.equal(eff_z, zero) and centered_gone and stopped and near and torch.equal(before, after),
          "常数 v、零更新、b=0、退化与近退化")

def test_old_entry():
    old = _load_old()
    _model, slices, g, _state = _model_state()
    def fresh():
        return ServerState(torch.zeros_like(g), torch.zeros_like(g), torch.linspace(0.05, 1.5, g.numel(), dtype=torch.float64), 0, 0.0025, 0.0, 0.999, 1e-3, True)
    new_n, _ = mech.head_norm_match_step(fresh(), g.clone(), 0.0025, slices, mech.HEAD_CNN)
    old_n, _ = old.head_norm_match_step(fresh(), g.clone(), 0.0025, slices, old.HEAD_CNN)
    new_h, _ = mech.hybrid_rms_step(fresh(), g.clone(), 0.0025, slices, mech.HEAD_CNN)
    old_h, _ = old.hybrid_rms_step(fresh(), g.clone(), 0.0025, slices, old.HEAD_CNN)
    check("P7", torch.equal(new_n, old_n) and torch.equal(new_h, old_h), "新入口的 N 与 H 一步和旧入口一致")

def test_loader_and_hash():
    os.environ["HEAD_FORBID_TEST"] = "1"
    import data
    import pv_lib as pv
    raised = False
    try:
        data._load_batch(data.ROOT / "data" / "cifar-10-batches-py" / "test_batch")
    except RuntimeError as exc:
        raised = "test set" in str(exc)
    _x, _y, x_te, y_te = data.load_cifar(pv.load_config(), include_test=False)
    base = pv.load_base(include_test=False)
    from head_run import _partition_path
    import numpy as np
    val_idx = np.load(CODE.parent / "out" / "preview" / "splits" / "val_idx.npy")
    saved = _partition_path(7501)
    blob = np.load(saved)
    clients = [blob[f"c{i}"] for i in range(100)]
    pack = pv.preview_pack(base, val_idx, clients)
    model = SmallCNN()
    mech._observe_tune(model, pack, 10)
    touched = False
    try:
        _ = pack.x_test.shape
    except RuntimeError:
        touched = True
    from f_run import verify_code
    rejected = False
    try:
        verify_code({"files": {"f_run.py": "0" * 64}})
    except SystemExit:
        rejected = True
    os.environ.pop("HEAD_FORBID_TEST", None)
    check("P8", raised and x_te is None and y_te is None and not base["test_loaded"] and pack.test_loaded is False and touched and rejected,
          "测试批次被拒绝，第 10 轮评估不读取测试集，错误 hash 拒绝启动")

def main():
    test_projection()
    test_softmax()
    test_three()
    test_match()
    test_branches()
    test_old_entry()
    test_loader_and_hash()
    print("CPU_OK", flush=True)

if __name__ == "__main__":
    main()
