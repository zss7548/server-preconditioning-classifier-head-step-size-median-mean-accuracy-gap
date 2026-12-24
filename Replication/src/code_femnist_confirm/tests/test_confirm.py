import os
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import numpy as np
import torch

from data_fm import TestGuard
from loop import _zero_diag, eval_plan, evaluate
from model import HEAD, TinyCNN, param_slices
from server_step import FiniteFault, State, assign_theta, flatten, server_step

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)

def test_partition():
    torch.manual_seed(0)
    theta = flatten(TinyCNN()).clone()
    slices = param_slices(TinyCNN())
    g = torch.randn_like(theta) * 0.01

    def step(mode):
        state = State(theta.clone())
        eff, _summary = server_step(state, g.clone(), 0.003, slices, mode)
        return state, eff

    state_c, eff_c = step("C")
    state_l, eff_l = step("L")
    state_h, eff_h = step("H")
    state_r, eff_r = step("R")
    ok = all(state.t == 1 and torch.equal(state.m, g) for state in (state_c, state_l, state_h, state_r))
    for name, start, end, _shape in slices:
        if name in HEAD:
            ok = ok and torch.equal(eff_h[start:end], eff_c[start:end]) and torch.equal(eff_r[start:end], eff_l[start:end])
        else:
            ok = ok and torch.equal(eff_h[start:end], eff_l[start:end]) and torch.equal(eff_r[start:end], eff_c[start:end])
    state = State(theta.clone())
    try:
        server_step(state, torch.full_like(theta, 1.0e20), 0.003, slices, "H")
        overflow = False
    except FiniteFault as exc:
        overflow = exc.stage == "G_SQUARE" and state.t == 0 and torch.equal(state.theta, theta)
    check("C1", ok and overflow, "H 头部等于 C、非头部等于 L，R 相反；平方溢出不提交")

def test_synthetic_eval():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, size=(24, 28, 28), dtype=np.uint8)
    labels = rng.integers(0, 62, size=(24,), dtype=np.int64)
    users = np.array([0, 0, 0, 0, 1, 1, 1, 2] * 3, dtype=np.int32)
    bundle = {"images": images, "labels": labels, "include_test": True}
    model = TinyCNN()
    model.train()
    index = np.arange(24)
    device = torch.device("cpu")
    rng_state = torch.random.get_rng_state().clone()
    first = evaluate(model, bundle, "test", index, users, device, batch=5)
    second = evaluate(model, bundle, "test", index, users, device, batch=8)
    order = rng.permutation(24)
    third = evaluate(model, bundle, "test", index[order], users[order], device, batch=6)
    blocked = False
    try:
        evaluate(model, {"images": images, "labels": labels, "include_test": False}, "test", index, users, device)
    except TestGuard:
        blocked = True
    plan_dev = eval_plan("dev", 500, 500)
    plan_smoke = eval_plan("smoke", 410, 500)
    plan_window = eval_plan("confirm", 410, 500)
    plan_end = eval_plan("confirm", 500, 500)
    plan_gap = eval_plan("confirm", 415, 500)
    integer = abs(first["sample_acc"] * first["n"] - round(first["sample_acc"] * first["n"])) < 1e-6
    same = first["sample_acc"] == second["sample_acc"] == third["sample_acc"]
    same = same and first["user_acc"] == second["user_acc"] == third["user_acc"]
    same = same and first["n"] == second["n"] == third["n"] == 24
    same = same and abs(first["loss"] - second["loss"]) < 1e-6 and abs(first["loss"] - third["loss"]) < 1e-6
    mode_ok = model.training and torch.equal(rng_state, torch.random.get_rng_state())
    route_ok = (not plan_dev["test"]) and (not plan_smoke["test"]) and plan_window["test"] and (not plan_window["heldout"])
    route_ok = route_ok and plan_end["test"] and plan_end["heldout"] and (not plan_gap["test"])
    check("C2", blocked and integer and same and mode_ok and route_ok, "合成评估与批大小、排列无关；开发路由仍拒绝测试")

def test_diag_and_lock():
    g = torch.zeros(4)
    parts = [("a", 1, torch.tensor([0.0, 1.0, 0.0, 0.0])), ("b", 1, torch.zeros(4))]
    before = g.clone()
    rng = torch.random.get_rng_state().clone()
    rows = _zero_diag(parts, g, g, g, g, [("probe.weight", 0, 4, (4,))], 10)
    from fm_run import check_lock, verify_code
    refused_hash = False
    try:
        verify_code({"files": {"model.py": "0" * 64}})
    except SystemExit:
        refused_hash = True
    refused_lock = False
    try:
        check_lock(
            {"phase": "confirm", "local_lr": 0.1, "step": 0.003, "full_seed": 8001, "server": "L", "agg": "umean"},
            {"confirm": True, "local_lr": 0.1, "eta": 0.003, "seeds": [8101], "servers": ["L"], "aggs": ["umean"], "code_files": {}},
        )
    except SystemExit:
        refused_lock = True
    keys = [("r", 8101, "L", "umean"), ("r", 8101, "L", "cwmed")]
    unique = len(keys) == len(set(keys))
    diag_ok = torch.equal(g, before) and torch.equal(rng, torch.random.get_rng_state()) and rows[0]["g_zero_frac"] == 1.0
    check("C3", diag_ok and refused_hash and refused_lock and unique, "诊断不改输入；错误 hash 和锁冲突被拒绝")

def test_e2_match():
    import importlib.util
    path = CODE.parent / "code_femnist_stability" / "server_step.py"
    spec = importlib.util.spec_from_file_location("e2_server_step_confirm", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    torch.manual_seed(1)
    theta = flatten(TinyCNN()).clone()
    slices = param_slices(TinyCNN())
    g = torch.randn_like(theta) * 0.02
    same = True
    for mode in ("L", "C"):
        left = State(theta.clone())
        right = old.State(theta.clone())
        eff_left, _summary = server_step(left, g.clone(), 0.003, slices, mode)
        eff_right, _old_summary = old.server_step(right, g.clone(), 0.003, slices, mode)
        same = same and torch.equal(eff_left, eff_right) and torch.equal(left.theta, right.theta)
        same = same and torch.equal(left.v, right.v) and torch.equal(left.m, right.m) and left.t == right.t == 1
    kept = State(theta.clone())
    eff, _summary = server_step(kept, torch.full_like(theta, 1.0e15), 0.003, slices, "C")
    model = TinyCNN()
    vec = flatten(model).clone()
    assign_theta(model, vec)
    alias = any(param.untyped_storage().data_ptr() == vec.untyped_storage().data_ptr() for param in model.parameters())
    check("C4", same and kept.t == 1 and torch.isfinite(eff).all() and not alias, "L/C 与 E-2 逐位一致；极大有限输入保留；参数不别名")

if __name__ == "__main__":
    test_partition()
    test_synthetic_eval()
    test_diag_and_lock()
    test_e2_match()
    print("CPU_OK", flush=True)
