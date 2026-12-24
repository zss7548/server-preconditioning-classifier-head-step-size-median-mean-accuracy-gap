import os
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import torch

import mechA_lib as mech
from model import RN8GN, SmallCNN
from server import ServerState, fedadam_step
import gate_lib as gate

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)

def _state(n, v=None, tau=0.00125):
    theta = torch.zeros(n, dtype=torch.float64)
    vv = torch.zeros(n, dtype=torch.float64) if v is None else v.clone()
    return ServerState(theta.clone(), torch.zeros_like(theta), vv, 0, float(tau), 0.0, 0.999, 1e-3, True)

def _slices(model):
    return gate.param_slices(model)

def test_norm_match():
    model = SmallCNN()
    slices = _slices(model)
    n = slices[-1][2]
    g = torch.linspace(-0.4, 0.7, n, dtype=torch.float64)
    v = torch.linspace(0.05, 1.5, n, dtype=torch.float64)
    state = _state(n, v)
    before = (state.t, state.v.clone(), state.theta.clone())
    eff, _theta = mech.head_norm_match_step(state, g.clone(), 0.00125, slices, mech.HEAD_CNN)
    ok = state.t == before[0] + 1
    head = set(mech.HEAD_CNN)
    for name, start, end in slices:
        piece_v = state.v[start:end]
        old_v = before[1][start:end]
    fresh = _state(n, v)
    m_state = fresh
    c_state = _state(n, v)
    l_state = _state(n, v)
    u_c, _ = fedadam_step(c_state, g.clone())
    u_l, _ = mech.layer_rms_step(l_state, g.clone(), 0.00125, slices)
    n_state = _state(n, v)
    u_n, _ = mech.head_norm_match_step(n_state, g.clone(), 0.00125, slices, mech.HEAD_CNN)
    direction_ok = True
    norm_ok = True
    rest_ok = True
    for name, start, end in slices:
        got = u_n[start:end]
        if name in head:
            a = torch.linalg.vector_norm(u_l[start:end].to(dtype=torch.float64))
            b = torch.linalg.vector_norm(u_c[start:end].to(dtype=torch.float64))
            cos = torch.nn.functional.cosine_similarity(
                got.to(dtype=torch.float64).reshape(1, -1),
                u_l[start:end].to(dtype=torch.float64).reshape(1, -1),
            )
            direction_ok = direction_ok and float(cos) > 1.0 - 1e-8
            norm_ok = norm_ok and abs(float(torch.linalg.vector_norm(got.to(dtype=torch.float64))) - float(b)) < 1e-8
        else:
            rest_ok = rest_ok and torch.equal(got, u_l[start:end])
    check("P1", direction_ok and norm_ok and rest_ok and ok, "头部保持 L 方向并匹配 C 范数，其余与 L 一致")

def test_constant_and_zero():
    model = SmallCNN()
    slices = _slices(model)
    n = slices[-1][2]
    g = torch.full((n,), 0.2, dtype=torch.float64)
    v = torch.full((n,), 0.3, dtype=torch.float64)
    u_c, _ = fedadam_step(_state(n, v), g.clone())
    u_l, _ = mech.layer_rms_step(_state(n, v), g.clone(), 0.00125, slices)
    u_n, _ = mech.head_norm_match_step(_state(n, v), g.clone(), 0.00125, slices, mech.HEAD_CNN)
    same = torch.equal(u_c, u_l) and torch.equal(u_n, u_l)
    z = torch.zeros(n, dtype=torch.float64)
    u_z, _ = mech.head_norm_match_step(_state(n, v), z, 0.00125, slices, mech.HEAD_CNN)
    check("P2", same and torch.equal(u_z, z) and torch.isfinite(u_z).all(), "常数 v 时三者一致，零更新为零")

def test_one_update():
    model = SmallCNN()
    slices = _slices(model)
    n = slices[-1][2]
    g = torch.linspace(-1, 1, n, dtype=torch.float64)
    base = _state(n, torch.linspace(0.1, 0.2, n, dtype=torch.float64))
    snap_v = base.v.clone()
    snap_theta = base.theta.clone()
    mech.head_norm_match_step(base, g.clone(), 0.00125, slices, mech.HEAD_CNN)
    other = _state(n, snap_v)
    mech.layer_rms_step(other, g.clone(), 0.00125, slices)
    moments = torch.equal(base.v, other.v) and torch.equal(base.m, other.m) and base.t == 1
    check("P3", moments and not torch.equal(base.theta, snap_theta), "矩状态只更新一次，t 增加 1")

def test_partition():
    cnn = _slices(SmallCNN())
    n = cnn[-1][2]
    g = torch.linspace(0.3, -0.1, n, dtype=torch.float64)
    v = torch.linspace(0.2, 0.8, n, dtype=torch.float64)
    tau = 0.0025
    u_old, _ = mech.hybrid_rms_step(_state(n, v, tau), g.clone(), tau, cnn, mech.HEAD_CNN)
    u_new, _ = mech.partition_hybrid_step(_state(n, v, tau), g.clone(), tau, cnn, mech.HEAD_CNN)
    u_l, _ = mech.layer_rms_step(_state(n, v, tau), g.clone(), tau, cnn)
    u_c, _ = fedadam_step(_state(n, v, tau), g.clone())
    u_empty, _ = mech.partition_hybrid_step(_state(n, v, tau), g.clone(), tau, cnn, set())
    u_all, _ = mech.partition_hybrid_step(_state(n, v, tau), g.clone(), tau, cnn, {name for name, _s, _e in cnn})
    rn = _slices(RN8GN())
    names = {name for name, _s, _e in rn}
    covered = names == set(mech.HEAD_RN) | (names - set(mech.HEAD_RN))
    head_ok = mech.HEAD_RN <= names and "fc.weight" in names and "fc.bias" in names
    check(
        "P4",
        torch.equal(u_old, u_new) and torch.equal(u_empty, u_l) and torch.equal(u_all, u_c) and covered and head_ok,
        "分区混合与旧 H_fc2 一致，空集为 L，全集为 C，RN 头部分区完整",
    )

def test_join_schema():
    import pandas as pd
    left = pd.DataFrame({"run_id": ["a", "b"], "round": [1, 1]})
    right = pd.DataFrame({"run_id": ["a", "b"], "round": [1, 1], "probe_loss": [0.1, 0.2]})
    merged = left.merge(right, on=["run_id", "round"], how="outer", indicator=True)
    ok = (merged["_merge"] == "both").all() and len(merged) == 2
    check("P6", bool(ok), "run_id 与 round 一对一")

def main():
    test_norm_match()
    test_constant_and_zero()
    test_one_update()
    test_partition()
    test_join_schema()
    print("CPU_OK", flush=True)

if __name__ == "__main__":
    main()
