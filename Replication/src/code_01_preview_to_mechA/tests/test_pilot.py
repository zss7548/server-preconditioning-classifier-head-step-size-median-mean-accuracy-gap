import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

import pilot_lib as L
import pilot_run as runner
from aggregators import mean, umean
from canon.aggregate import aggregate
from data import ROOT
from server import configure_runtime, fedadam_step

OUT = ROOT / "out" / "pilot"

def check(name, ok, detail):
    print(f"{name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    return {"name": name, "pass": bool(ok), "detail": detail}

def test_t1():
    gen = L.pilot_generator("T1", 1, 3001)
    parts = []
    for i in range(10):
        delta = torch.randn(64, generator=gen, dtype=torch.float32)
        parts.append((i, int(i + 1), delta))
    before = mean(parts).clone()
    got = umean(parts)
    ref = torch.stack([item[2] for item in sorted(parts)], dim=0).mean(dim=0)
    err = float((got - ref).abs().max())
    after = mean(parts)
    same = torch.equal(before, after) and torch.equal(before, aggregate(parts))
    return check("T1", err <= 1e-6 and same, f"max_abs={err} weighted_unchanged={same}")

def test_t2():
    gen = L.pilot_generator("T2", 1, 3001)
    g = torch.randn(128, generator=gen, dtype=torch.float32)
    c = 0.5
    got = L.op_in(g, c)
    return check("T2", torch.equal(got, g.detach() * c), "bitwise scalar scale")

def test_t3():
    worst_norm = 0.0
    worst_cos = 0.0
    for i, rho in enumerate([0.7] * 50 + [0.4] * 50):
        gen = L.pilot_generator("T3", i, 3001)
        g = torch.randn(1024, generator=gen, dtype=torch.float32)
        out = L.op_rot(g, rho, L.pilot_generator("ROT", i, 3001))
        gn = float(torch.linalg.vector_norm(g))
        on = float(torch.linalg.vector_norm(out))
        worst_norm = max(worst_norm, abs(on - gn) / gn)
        cos = float(torch.dot(out.double(), g.double()) / (torch.linalg.vector_norm(out.double()) * torch.linalg.vector_norm(g.double())))
        worst_cos = max(worst_cos, abs(cos - rho))
    return check("T3", worst_norm <= 1e-5 and worst_cos <= 1e-5, f"norm={worst_norm:.3e} cos={worst_cos:.3e}")

def test_t4():
    gen = L.pilot_generator("T4", 0, 3001)
    g = torch.randn(8192, generator=gen, dtype=torch.float32)
    s = 1.0
    noises = []
    for rnd in range(1, 1001):
        xi = L.noise_only(g, s, L.pilot_generator("NOI", rnd, 3001))
        noises.append(xi)
    stack = torch.stack(noises, dim=0)
    mean_norm = float(torch.linalg.vector_norm(stack.mean(dim=0)))
    single = torch.linalg.vector_norm(stack, dim=1).mean()
    target = s * float(torch.linalg.vector_norm(g))
    rel = abs(float(single) - target) / target
    ok = mean_norm <= 0.05 * target and rel <= 0.02
    return check("T4", ok, f"mean_noise_norm={mean_norm:.4f} bound={0.05 * target:.4f} rel={rel:.4f}")

def _base_job(**extra):
    spec = json.loads((ROOT / "out/phaseE3/a/def_V0_s3001/spec.json").read_text(encoding="utf-8"))
    job = {
        "run_id": "unit",
        "block": "unit",
        "task": "cifar10",
        "branch": "V0",
        "full_seed": 3001,
        "tau": float(spec["tau"]),
        "tau_cf": float(spec["tau"]),
        "eps": float(spec["eps"]),
        "cap": float(json.loads((ROOT / "out/phaseE3/a/def_J10_s3001/spec.json").read_text(encoding="utf-8"))["cap"]),
        "budget": float(json.loads((ROOT / "out/phaseE3/a/def_J10_s3001/spec.json").read_text(encoding="utf-8"))["budget"]),
        "kind": "replay",
        "mode": "clean",
        "agg": "mean",
        "snap": "out/phaseE3/a/def_0_300_s3001/snapshot.pt",
        "ref_metrics": "out/phaseE3/a/def_V0_s3001/metrics.parquet",
        "op": {},
        "need_g0": False,
        "publish_g0": False,
    }
    job.update(extra)
    return job

def _match(a, b):
    if len(a) != len(b):
        return False, 0
    for i, (x, y) in enumerate(zip(a, b)):
        if np.float64(x).tobytes() != np.float64(y).tobytes():
            return False, 301 + i
    return True, None

def test_gpu():
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    plain = runner.run_snapshot(_base_job(), None, device, end=305, diag=False)
    touched = runner.run_snapshot(_base_job(touch_rng=True), None, device, end=305, diag=False)
    ok, rnd = _match(plain, touched)
    results.append(check("T5", ok, "probe bitwise" if ok else f"diverged at round {rnd}"))
    diag_on = runner.run_snapshot(_base_job(hst_diag=True), None, device, end=305, diag=True)
    ok, rnd = _match(plain, diag_on)
    results.append(check("T6", ok, "probe bitwise" if ok else f"diverged at round {rnd}"))
    try:
        hst = runner.run_snapshot(_base_job(step="hst0", hst_diag=True), None, device, end=305, diag=True)
        results.append(check("T7", True, "probe matches the stored V0 record for rounds 301-305"))
        hst_ok = True
    except L.StopBranch as exc:
        hst_ok = False
        results.append(check("T7", False, str(exc)))
    import phaseE3_lib as e3
    from model import load_params
    from phaseE_lib import create_vary_model
    from data import prepare_pack

    job = _base_job()
    e3.install_e3(3001)
    cfg = e3._cfg({"eps": job["eps"], "tau": job["tau"], "end": 305})
    pack, _split = prepare_pack(cfg)
    model = create_vary_model(device, 3001)
    state = e3._load_snap(ROOT / job["snap"], device)
    load_params(model, state.theta)
    parts = e3._clients(model, pack, cfg, state, 301)
    g = L.clean_mean(parts)
    c = 0.5
    hom = state.clone()
    hom.m = hom.m * c
    hom.v = hom.v * (c * c)
    eff_h, _b = fedadam_step(hom, g * c)
    alt = state.clone()
    alt.eps = float(state.eps) / c
    eff_a, _b = fedadam_step(alt, g)
    rel = float(torch.linalg.vector_norm(eff_h - eff_a) / torch.linalg.vector_norm(eff_a))
    results.append(check("T8", rel <= 1e-5, f"||u_hom-u_eps||/||u_eps||={rel:.3e}"))
    try:
        runner.run_snapshot(_base_job(mode="j10", branch="J10", ref_metrics="out/phaseE3/a/def_J10_s3001/metrics.parquet"), None, device, end=303, diag=False)
        results.append(check("J10-probe", True, "rounds 301-303 match the stored J10 record"))
    except L.StopBranch as exc:
        results.append(check("J10-probe", False, str(exc)))
    return results, hst_ok

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [test_t1(), test_t2(), test_t3(), test_t4()]
    gpu_rows, hst_ok = test_gpu()
    rows.extend(gpu_rows)
    lines = ["# 单元检查", ""]
    for row in rows:
        lines.append(f"- {row['name']}: {'通过' if row['pass'] else '未通过'}。{row['detail']}")
    (OUT / "tests_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    failed = [row["name"] for row in rows if not row["pass"] and row["name"] != "T7"]
    if not hst_ok:
        question = (
            "# 问题\n\n"
            "T7：FedHST 服务器步在 γ=0 时，第 301–305 轮的 probe_loss 不能与原 V0 记录逐位相同。"
            f" {next(row['detail'] for row in rows if row['name']=='T7')}\n"
            "按第 3.3 节停下 PT-3，不改用近似比较。\n"
        )
        (OUT / "QUESTIONS.md").write_text(question, encoding="utf-8")
        (OUT / "skip_pt3.txt").write_text("T7\n", encoding="utf-8")
    else:
        skip = OUT / "skip_pt3.txt"
        if skip.exists():
            skip.unlink()
    if failed:
        raise SystemExit(f"failed {failed}")

if __name__ == "__main__":
    main()
