import importlib.util
import inspect
import os
import shutil
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import numpy as np
import pandas as pd
import torch

import mechA_lib as mech
from model import SmallCNN
from server import fedadam_step

OUT = CODE.parent / "out" / "cls"

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    return {"name": name, "pass": bool(ok), "detail": detail}

def _state(theta):
    from server import ServerState
    zeros = torch.zeros_like(theta)
    return ServerState(theta.clone(), zeros.clone(), zeros.clone(), 0, 0.01, 0.0, 0.999, 1e-3, True)

def _slices():
    import gate_lib as gate
    return gate.param_slices(SmallCNN())

def _apply_pair(server_step, g, slices):
    state = _state(torch.zeros(g.numel(), dtype=torch.float64))
    if server_step == "C":
        return fedadam_step(state, g.clone())[0]
    if server_step == "L":
        return mech.layer_rms_step(state, g.clone(), 0.01, slices)[0]
    return mech.hybrid_rms_step(state, g.clone(), 0.01, slices, server_step)[0]

def test_z1():
    slices = _slices()
    g = torch.linspace(-1.0, 1.0, slices[-1][2], dtype=torch.float64)
    ok = True
    for server, names in mech.HYBRID_COORD.items():
        hybrid = _apply_pair(names, g, slices)
        coord = _apply_pair("C", g, slices)
        layer = _apply_pair("L", g, slices)
        for name, start, end in slices:
            ref = coord if name in names else layer
            same = torch.equal(hybrid[start:end], ref[start:end])
            ok = ok and same
    return check("Z1", ok, "混合分母在指定张量上与逐坐标一致，其余与逐层一致" if ok else "逐位比较失败")

def test_z2():
    slices = _slices()
    g = torch.linspace(0.2, -0.3, slices[-1][2], dtype=torch.float64)
    all_names = {name for name, _s, _e in slices}
    both = _apply_pair(all_names, g, slices)
    none = _apply_pair(set(), g, slices)
    coord = _apply_pair("C", g, slices)
    layer = _apply_pair("L", g, slices)
    ok = torch.equal(both, coord) and torch.equal(none, layer)
    return check("Z2", ok, "全部分组与 C、L 逐位相同" if ok else "逐位比较失败")

def test_z3():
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
        "run_id": "z3", "server": "S0", "agg": "umean", "step": 1.0,
        "full_seed": 7001, "end": 3, "phase": "tune",
    }
    dest = OUT / "_z3"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    mech.evaluate = wrapped
    try:
        rows, *_rest = mech.run_mecha(spec, pack, torch.device("cpu"), record_diag=False)
        pd.DataFrame(rows).to_parquet(dest / "metrics.parquet", index=False)
    finally:
        mech.evaluate = original
    frame = pd.read_parquet(dest / "metrics.parquet")
    banned = [name for name in frame.columns if "test" in name.lower()]
    ok = path_ok and not banned and test_ptr not in seen and pack.x_test is None
    shutil.rmtree(dest)
    return check("Z3", ok, f"路径不含测试集 {path_ok}，列 {list(frame.columns)}")

def test_x():
    path = CODE / "tests" / "test_mechA.py"
    spec = importlib.util.spec_from_file_location("test_mechA_cpu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [module.test_x1(), module.test_x2(), module.test_x3(), module.test_x4(), module.test_x5()]

def main():
    results = [test_z1(), test_z2()]
    results.extend(test_x())
    if "--with-z3" in sys.argv:
        results.append(test_z3())
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"pass": all(item["pass"] for item in results), "results": results}
    import json
    (OUT / "tests_cls_cpu.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not payload["pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
