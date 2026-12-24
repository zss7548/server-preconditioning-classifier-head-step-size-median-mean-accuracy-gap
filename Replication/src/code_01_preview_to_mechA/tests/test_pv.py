import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch

import pv_lib as pv
from aggregators import coordinate_median, mean, trimmed_mean, wcwmed, wtrmean, nova, ntrmean, ncwmed
from data import ROOT
from model import flatten_params, load_params
from server import ServerState, configure_runtime
from train import get_device

OUT = ROOT / "out" / "preview"

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    return {"name": name, "pass": bool(ok), "detail": detail}

def _parts(gen, n_each, d, device):
    parts = []
    for i in range(10):
        delta = torch.randn(d, generator=gen, dtype=torch.float32, device="cpu").to(device)
        parts.append((i, int(n_each), delta))
    return parts

def test_u2(device):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1)
    parts = _parts(gen, 8, 128, device)
    tr = trimmed_mean(parts)
    wt = wtrmean(parts)
    med = coordinate_median(parts)
    wm = wcwmed(parts)
    err_tr = float((wt - tr).abs().max())
    err_med = float((wm - med).abs().max())
    ok = err_tr <= 1e-7 and err_med <= 1e-7
    return check("U2", ok, f"wtrmean {err_tr:.3e} wcwmed {err_med:.3e}")

def _rel(got, ref):
    denom = float(ref.abs().max())
    if denom == 0.0:
        return float((got - ref).abs().max())
    return float((got - ref).abs().max()) / denom

def test_u3(device):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2)
    parts = _parts(gen, 12, 128, device)
    steps = {i: 4.0 for i in range(10)}
    rel_n = _rel(nova(parts, steps=steps), mean(parts))
    rel_t = _rel(ntrmean(parts, steps=steps), wtrmean(parts))
    rel_m = _rel(ncwmed(parts, steps=steps), wcwmed(parts))
    ok = rel_n <= 1e-6 and rel_t <= 1e-6 and rel_m <= 1e-6
    return check("U3", ok, f"nova {rel_n:.3e} ntrmean {rel_t:.3e} ncwmed {rel_m:.3e}")

def test_u4(pack, device):
    counts = [int(idx.shape[0]) for idx in pack.clients]
    k_f = pv.k_f_from_counts(counts)
    model = pv.create_vary_model(device, 3001)
    ok = True
    detail = f"K_F={k_f}"
    for rnd in (1, 2):
        for cid in (0, 1, 2):
            trace = []
            load_params(model, flatten_params(model).detach().clone())
            _n, steps, last_batch = pv.local_fixed(model, pack, cid, rnd, 3001, k_f, trace=trace)
            owned = set(int(i) for i in pack.clients[cid])
            bad = [int(i) for batch in trace for i in batch if int(i) not in owned]
            if steps != k_f or last_batch != 32 or any(len(batch) != 32 for batch in trace) or bad:
                ok = False
                detail = f"cid {cid} round {rnd} steps {steps} last {last_batch} batches {len(trace)} foreign {len(bad)}"
                break
        if not ok:
            break
    return check("U4", ok, detail)

def test_u5(device):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(5)
    theta = torch.randn(64, generator=gen, dtype=torch.float32).to(device)
    parts = []
    acc = torch.zeros_like(theta)
    n_total = 0
    for i in range(10):
        delta = torch.randn(64, generator=gen, dtype=torch.float32).to(device)
        n_j = 10 + i
        parts.append((i, n_j, delta))
        n_total += n_j
    for cid, n_j, delta in parts:
        acc = acc + (theta + delta) * (float(n_j) / float(n_total))
    state = ServerState(
        theta=theta.clone(),
        m=torch.zeros_like(theta),
        v=torch.zeros_like(theta),
        t=0,
        tau=1.0,
        beta1=0.9,
        beta2=0.999,
        eps=1e-3,
        bias_correction=True,
    )
    pv.server_sgd_step(state, mean(parts), 1.0)
    err = float((state.theta - acc).abs().max())
    return check("U5", err <= 1e-6, f"max abs {err:.3e}")

def test_u7():
    gen = torch.Generator(device="cpu")
    gen.manual_seed(7)
    g = torch.randn(4096, generator=gen, dtype=torch.float32)
    u = torch.randn(4096, generator=gen, dtype=torch.float64)
    op_gen = pv.rotc_generator("ROTC_r040_p090", 7, 3001)
    out, _u, _z = pv.rotc_draw(g, 0.4, 0.9, u, op_gen)
    g64 = g.detach().to(dtype=torch.float64)
    out64 = out.detach().to(dtype=torch.float64, device="cpu")
    cos = float(torch.dot(out64, g64) / (torch.linalg.vector_norm(out64) * torch.linalg.vector_norm(g64)))
    rel = abs(float(torch.linalg.vector_norm(out64)) - float(torch.linalg.vector_norm(g64))) / float(torch.linalg.vector_norm(g64))
    ok = abs(cos - 0.4) <= 1e-5 and rel <= 1e-5
    return check("U7", ok, f"cos {cos:.8f} norm rel {rel:.3e}")

def test_u1(pack, device):
    spec = {
        "run_id": "u1",
        "full_seed": 3001,
        "mode": "E",
        "agg": "wmean",
        "server": "fedadam",
        "step": 0.01,
        "end": 3,
    }
    rows, _clients = pv.run_fresh(spec, pack, device)
    ref = pd.read_parquet(ROOT / "out" / "phaseE3" / "a" / "def_0_300_s3001" / "metrics.parquet")
    mismatches = []
    for rnd in (1, 2, 3):
        got = float(next(row["probe_loss"] for row in rows if row["round"] == rnd))
        saved = float(ref.loc[ref["round"] == rnd, "probe_loss"].iloc[0])
        if got != saved:
            mismatches.append(f"{rnd}: {got!r} != {saved!r}")
    return check("U1", not mismatches, "probe_loss rounds 1-3 match" if not mismatches else "; ".join(mismatches))

def test_u6(pack, device):
    plain = pv.replay_clean(pack, device, 3001, 301, 305, touch=False)
    touched = pv.replay_clean(pack, device, 3001, 301, 305, touch=True)
    mismatches = [f"{i + 301}: {a!r} != {b!r}" for i, (a, b) in enumerate(zip(plain, touched)) if a != b]
    return check("U6", not mismatches, "probe_loss 301-305 match" if not mismatches else "; ".join(mismatches))

def main():
    configure_runtime()
    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    pack = pv.legacy_pack()
    results = [
        test_u2(device),
        test_u3(device),
        test_u5(device),
        test_u7(),
        test_u4(pack, device),
        test_u1(pack, device),
        test_u6(pack, device),
    ]
    payload = {"device": str(device), "results": results, "pass": all(item["pass"] for item in results)}
    (OUT / "tests_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# PV 单元检查", "", f"设备：{device}", ""]
    for item in results:
        lines.append(f"- {item['name']}: {'通过' if item['pass'] else '未通过'}。{item['detail']}")
    lines.append("")
    lines.append("全部通过。" if payload["pass"] else "有未通过的检查，训练不启动。")
    (OUT / "tests_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not payload["pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
