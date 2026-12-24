import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import pandas as pd
import torch

import mechA_lib as mech
from cls_run import load_pack
from server import configure_runtime

configure_runtime()

OUT = CODE.parent / "out" / "cls"
A_CONFIRM = CODE.parent / "out" / "mechA" / "confirm"

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    return {"name": name, "pass": bool(ok), "detail": detail}

def _probe(server, step, diag):
    spec = {
        "run_id": f"replay_{server}_{diag}",
        "server": server,
        "agg": "cwmed",
        "step": float(step),
        "full_seed": 7301,
        "end": 5,
        "phase": "tune",
    }
    rows, *_rest = mech.run_mecha(spec, load_pack(7301), torch.device("cuda"), record_diag=diag)
    return pd.DataFrame(rows)

def _saved(server, step):
    token = format(float(step), ".10g")
    frame = pd.read_parquet(A_CONFIRM / f"{server}_cwmed_{token}_s7301" / "metrics.parquet")
    return frame[frame["round"] <= 5]["probe_loss"].to_numpy()

def test_z4():
    ok = True
    for server, step in (("C", 0.0025), ("L", 0.0025)):
        got = _probe(server, step, False)
        if any("test" in name.lower() for name in got.columns):
            ok = False
        got_v = got["probe_loss"].to_numpy()
        saved_v = _saved(server, step)
        same = got_v.shape == saved_v.shape and bool((got_v == saved_v).all())
        if not same:
            diff = float(abs(got_v - saved_v).max()) if got_v.shape == saved_v.shape else -1.0
            print(f"Z4 {server} max_abs {diff}", flush=True)
        ok = ok and same
    return check("Z4", ok, "C 与 L 的 cwmed 第 1–5 轮 probe_loss 与 A 逐位相同" if ok else "逐位比较失败")

def test_z5():
    on = _probe("C", 0.0025, True)
    off = _probe("C", 0.0025, False)
    on_v = on["probe_loss"].to_numpy()
    off_v = off["probe_loss"].to_numpy()
    same = on_v.shape == off_v.shape and bool((on_v == off_v).all())
    if not same and on_v.shape == off_v.shape:
        print(f"Z5 max_abs {float(abs(on_v - off_v).max())}", flush=True)
    return check("Z5", same, "诊断开与关，第 1–5 轮 probe_loss 逐位相同" if same else "逐位比较失败")

def main():
    results = [test_z4(), test_z5()]
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"pass": all(item["pass"] for item in results), "results": results}
    (OUT / "tests_cls_gpu.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not payload["pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
