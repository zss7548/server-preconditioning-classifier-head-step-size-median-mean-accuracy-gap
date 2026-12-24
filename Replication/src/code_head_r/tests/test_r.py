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
from model import SmallCNN
from server import ServerState

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)

def _model_state(v_mode="vary"):
    model = SmallCNN()
    slices = gate.param_slices(model)
    n = slices[-1][2]
    g = torch.linspace(-0.2, 0.2, n, dtype=torch.float64)
    if v_mode == "vary":
        v = torch.linspace(0.05, 1.5, n, dtype=torch.float64)
    elif v_mode == "const":
        v = torch.full((n,), 0.4, dtype=torch.float64)
    else:
        v = torch.zeros(n, dtype=torch.float64)
    state = ServerState(
        torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64),
        v.clone(), 0, 0.00125, 0.9, 0.999, 1e-3, True,
    )
    return model, slices, g, state, v

def _fresh(g, v, tau=0.00125, beta1=0.9):
    return ServerState(
        torch.zeros_like(g), torch.zeros_like(g), v.clone(), 0, tau, beta1, 0.999, 1e-3, True,
    )

def _load_old():
    path = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("old_mech_r", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def _reference(g, v, tau, eps, slices):
    m = g
    beta2 = 0.999
    v_next = beta2 * v + (1.0 - beta2) * (g * g)
    v_hat = v_next / (1.0 - beta2 ** 1)
    eff = torch.zeros_like(g)
    for name, start, end in slices:
        piece = v_hat[start:end]
        if name in mech.HEAD_CNN:
            denom = torch.sqrt(piece.mean()) + eps
        else:
            denom = torch.sqrt(piece) + eps
        eff[start:end] = float(tau) * m[start:end] / denom
    return eff, v_next

def test_partition_and_match():
    model, slices, g, _state, v = _model_state("vary")
    names = [name for name, _s, _e in slices]
    coord = mech.nonhead_coord_names(slices)
    head = set(mech.HEAD_CNN)
    covered = head | set(coord) == set(names) and not (head & set(coord))
    count = sum(int(p.numel()) for p in model.parameters())
    shapes = dict(model.named_parameters())
    shape_ok = tuple(shapes["fc2.weight"].shape) == (10, 128) and tuple(shapes["fc2.bias"].shape) == (10,)
    u_r, _ = mech._apply("R_nonhead_coord", _fresh(g, v), g.clone(), 0.00125, slices)
    u_l, _ = mech._apply("L", _fresh(g, v), g.clone(), 0.00125, slices)
    u_c, _ = mech._apply("C", _fresh(g, v), g.clone(), 0.00125, slices)
    head_ok = True
    other_ok = True
    differs = False
    for name, start, end in slices:
        if name in head:
            head_ok = head_ok and torch.equal(u_r[start:end], u_l[start:end])
        else:
            other_ok = other_ok and torch.equal(u_r[start:end], u_c[start:end])
            if not torch.equal(u_l[start:end], u_c[start:end]):
                differs = True
    check(
        "P1",
        covered and shape_ok and count == 268746 and head_ok and other_ok and differs,
        "参数被头与非头完整划分，头部等于 L，非头部等于 C",
    )

def test_formula_and_moments():
    _model, slices, g, _state, v = _model_state("vary")
    state = _fresh(g, v, beta1=0.9)
    v_before = state.v.clone()
    eff, _ = mech._apply("R_nonhead_coord", state, g.clone(), 0.00125, slices)
    expected, v_next = _reference(g, v_before, 0.00125, 1e-3, slices)
    once = int(state.t) == 1 and torch.equal(state.m, g) and torch.equal(state.v, v_next)
    beta = float(state.beta1) == 0.0
    vary_ok = torch.equal(eff, expected)
    _m2, slices2, g2, _s2, v2 = _model_state("const")
    eff_c, _ = mech._apply("R_nonhead_coord", _fresh(g2, v2), g2.clone(), 0.00125, slices2)
    exp_c, _vn = _reference(g2, v2, 0.00125, 1e-3, slices2)
    zero = torch.zeros_like(g)
    zstate = _fresh(g, v)
    eff_z, _ = mech._apply("R_nonhead_coord", zstate, zero.clone(), 0.00125, slices)
    check(
        "P2",
        vary_ok and torch.equal(eff_c, exp_c) and torch.equal(eff_z, zero) and once and beta and int(zstate.t) == 1,
        "独立公式、矩只更新一次、R 为 beta1=0、常数 v 与全零",
    )

def test_old_entry():
    old = _load_old()
    _model, slices, g, _state, v = _model_state("vary")

    def fresh():
        return _fresh(g, v, tau=0.0025, beta1=0.9)

    new_l, _ = mech._apply("L", fresh(), g.clone(), 0.0025, slices)
    old_l, _ = old._apply("L", fresh(), g.clone(), 0.0025, slices)
    new_h, _ = mech._apply("H_fc2", fresh(), g.clone(), 0.0025, slices)
    old_h, _ = old._apply("H_fc2", fresh(), g.clone(), 0.0025, slices)
    new_c, _ = mech._apply("C", fresh(), g.clone(), 0.0025, slices)
    old_c, _ = old._apply("C", fresh(), g.clone(), 0.0025, slices)
    check("P3", torch.equal(new_l, old_l) and torch.equal(new_h, old_h) and torch.equal(new_c, old_c),
          "新入口的 L、H、C 一步和 F 快照一致")

def test_diag_and_axis():
    model, slices, g, _state, v = _model_state("vary")
    state = _fresh(g, v)
    mech._apply("R_nonhead_coord", state, g.clone(), 0.00125, slices)
    theta = state.theta.clone()
    moments = state.v.clone()
    step_t = int(state.t)
    torch.manual_seed(1234)
    before = torch.random.get_rng_state()
    rows = mech._r_diag_rows(state, g, 0.00125, slices, theta - torch.zeros_like(theta), 10, model)
    after = torch.random.get_rng_state()
    unchanged = torch.equal(before, after) and torch.equal(state.v, moments) and int(state.t) == step_t
    keys = [(row["layer"], row["record_kind"]) for row in rows]
    unique = len(keys) == len(set(keys)) == len(slices)
    legacy = all(row["legacy_dim1_offset"] == "invalid" for row in rows)
    common = torch.arange(128, dtype=torch.float64).repeat(10)
    varying = torch.arange(10, dtype=torch.float64).repeat_interleave(128)
    q_common, _n = mech._project_head("fc2.weight", common)
    q_vary, _n2 = mech._project_head("fc2.weight", varying)
    dim1 = common.view(10, 128) - common.view(10, 128).mean(dim=1, keepdim=True)
    axis = float(torch.linalg.vector_norm(q_common)) < 1e-10
    axis = axis and float(torch.linalg.vector_norm(q_vary)) > 1.0
    axis = axis and float(torch.linalg.vector_norm(dim1)) > 1.0
    quant = all(row["sqrt_v_q10"] <= row["sqrt_v_q50"] <= row["sqrt_v_q90"] for row in rows)
    check("P4", unchanged and unique and legacy and axis and quant,
          "诊断不消耗 RNG、不改状态，dim=0 才是共同偏移轴，dim=1 标为无效")

def test_baseline_keys():
    root = CODE.parent / "out" / "cls" / "confirm"
    keys = []
    for seed in range(7501, 7509):
        for agg, step in (("umean", "0.00125"), ("cwmed", "0.0025")):
            for server in ("L", "C", "H_fc2"):
                path = root / f"{server}_{agg}_{step}_s{seed}" / "metrics.parquet"
                if not path.exists():
                    check("P5", False, f"缺少 {path.name}")
                    return
                keys.append((server, agg, seed))
    check("P5", len(keys) == len(set(keys)) == 48, "L/C/H 来源键唯一")

def test_loader_and_hash():
    os.environ["HEAD_FORBID_TEST"] = "1"
    import data
    import numpy as np
    import pv_lib as pv
    import r_run
    raised = False
    try:
        data._load_batch(data.ROOT / "data" / "cifar-10-batches-py" / "test_batch")
    except RuntimeError as exc:
        raised = "test set" in str(exc)
    _x, _y, x_te, y_te = data.load_cifar(pv.load_config(), include_test=False)
    base = pv.load_base(include_test=False)
    val_idx = np.load(CODE.parent / "out" / "preview" / "splits" / "val_idx.npy")
    saved = None
    for folder in (
        CODE.parent / "out" / "cls" / "splits",
        CODE.parent / "out" / "B" / "splits",
        CODE.parent / "out" / "preview" / "splits",
    ):
        path = folder / "partition_7501.npz"
        if path.exists():
            saved = path
            break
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
    code_rejected = False
    try:
        r_run.verify_code({"files": {"r_run.py": "0" * 64}})
    except SystemExit:
        code_rejected = True
    data_rejected = False
    try:
        r_run.verify_data({"files": {"val_idx": {"path": str(val_idx), "sha256": "0" * 64}}})
    except SystemExit:
        data_rejected = True
    os.environ.pop("HEAD_FORBID_TEST", None)
    check(
        "P6",
        raised and x_te is None and y_te is None and pack.test_loaded is False and touched and code_rejected and data_rejected,
        "测试批次被拒绝，第 10 轮评估不读取测试集，错误源码或数据 hash 拒绝启动",
    )

def main():
    test_partition_and_match()
    test_formula_and_moments()
    test_old_entry()
    test_diag_and_axis()
    test_baseline_keys()
    test_loader_and_hash()
    print("CPU_OK", flush=True)

if __name__ == "__main__":
    main()
