import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "m6_freeze_probe"
M4 = PROJECT / "out" / "m4_final_headlr"
M5 = PROJECT / "out" / "m5_headlr_stability"
PREVIEW = PROJECT / "out" / "preview"
PY = Path(sys.executable)
TZ = timezone(timedelta(hours=8))

from m6_keys import (
    AGGS,
    ANCHORS,
    ETA,
    METHODS,
    POSITIVE,
    SEEDS,
    TINY,
    ZERO,
    dev_run_id,
    eta_float,
    gamma_decimal,
    replay_run_id,
)

TRACKED = (
    "m6_run.py", "m6_keys.py", "m6_train.py", "m6_probe.py", "m6_analyze.py", "PROTOCOL.md",
    "mechA_lib.py", "pv_lib.py", "train.py", "model.py", "server.py",
    "aggregators.py", "phaseE_lib.py", "gate_lib.py", "derive.py", "data.py",
    "canon/aggregate.py",
)
SMOKE_ALLOW = {
    "smoke_L_cwmed_g1.00_s7001": ("L", "cwmed", "1.00", 7001, "normal"),
    "smoke_L_cwmed_g0.0625_s7001": ("L", "cwmed", "0.0625", 7001, "normal"),
    "smoke_SF_cwmed_g0_s7001": ("L", "cwmed", "0", 7001, "sf"),
    "smoke_SFH_cwmed_g0_s7001": ("H", "cwmed", "0", 7001, "sf"),
    "smoke_FF_cwmed_g0_s7001": ("L", "cwmed", "0", 7001, "ff"),
    "smoke_H_cwmed_g0.015625_s7001": ("H", "cwmed", "0.015625", 7001, "normal"),
}
_LOCK = threading.Lock()
_POOL = {"done": 0, "stop": 0, "fail": 0, "pending": 0, "width": 3, "rate": None, "note": ""}

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def log(message):
    line = f"{now()} {message}"
    print(line, flush=True)
    dest = OUT / "logs" / "scheduler.log"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")

def _rows(path):
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def _client_key(rows):
    return tuple((int(row["round"]), int(row["client_id"]), int(row["n_i"]), int(row["K_i"])) for row in rows)

def _digest(key):
    digest = hashlib.sha256()
    for rnd, cid, n_i, k_i in key:
        digest.update(f"{rnd},{cid},{n_i},{k_i}\n".encode("ascii"))
    return digest.hexdigest()

def _job(phase, method, agg, gamma, seed, freeze):
    run_id = replay_run_id(agg, gamma, seed) if phase == "replay" else dev_run_id(method, agg, gamma, seed, freeze)
    root = "replay" if phase == "replay" else "dev"
    return {
        "run_id": run_id,
        "phase": phase,
        "method": method,
        "agg": agg,
        "gamma": gamma,
        "freeze_mode": freeze,
        "step": format(ETA[agg], "f"),
        "local_lr": "0.01",
        "full_seed": int(seed),
        "end": 500,
        "record_diag": True,
        "model": "smallcnn",
        "dest": str(OUT / root / run_id),
    }

def build_jobs(replay_l1):
    jobs = []
    for agg in AGGS:
        for seed in SEEDS:
            jobs.append(_job("replay", "L", agg, "0.0625", seed, "normal"))
            if replay_l1:
                jobs.append(_job("replay", "L", agg, "1.00", seed, "normal"))
    for gamma in TINY:
        for method in METHODS:
            for agg in AGGS:
                for seed in SEEDS:
                    jobs.append(_job("dev", method, agg, gamma, seed, "normal"))
    for agg in AGGS:
        for seed in SEEDS:
            jobs.append(_job("dev", "L", agg, ZERO, seed, "sf"))
            jobs.append(_job("dev", "L", agg, ZERO, seed, "ff"))
    if len(jobs) > 32:
        raise RuntimeError(f"plan has {len(jobs)} jobs")
    front_ids = [replay_run_id("cwmed", "0.0625", 7001)]
    if replay_l1:
        front_ids.append(replay_run_id("cwmed", "1.00", 7001))
    front_ids.extend(dev_run_id("L", agg, ZERO, seed, "sf") for seed, agg in ((7001, "cwmed"), (7002, "umean"), (7001, "umean"), (7002, "cwmed")))
    by_id = {job["run_id"]: job for job in jobs}
    ordered = [by_id[run_id] for run_id in front_ids]
    rest = [job for job in jobs if job["run_id"] not in set(front_ids)]
    pairs = ((7001, "umean"), (7002, "cwmed"), (7001, "cwmed"), (7002, "umean"))
    rest.sort(key=lambda job: (pairs.index((job["full_seed"], job["agg"])) if (job["full_seed"], job["agg"]) in pairs else 9, job["freeze_mode"], job["method"], job["gamma"]))
    ordered.extend(rest)
    if len(ordered) != len(by_id):
        raise RuntimeError("queue lost or duplicated a job")
    return ordered

def legal_job(job):
    gamma = job["gamma"]
    freeze = job["freeze_mode"]
    if not isinstance(gamma, str) or (gamma not in POSITIVE and gamma != ZERO):
        raise RuntimeError(f"gamma is not a whitelist string: {gamma!r}")
    if Decimal(job["step"]) != ETA[job["agg"]] or job["local_lr"] != "0.01":
        raise RuntimeError(f"eta or local lr conflict for {job['run_id']}")
    if job["phase"] == "smoke":
        expected = SMOKE_ALLOW.get(job["run_id"])
        if expected != (job["method"], job["agg"], gamma, int(job["full_seed"]), freeze) or int(job["end"]) != 20:
            raise RuntimeError(f"smoke job is not allowed: {job['run_id']}")
    elif job["phase"] == "replay":
        if job["method"] != "L" or freeze != "normal" or gamma not in ANCHORS or int(job["end"]) != 500:
            raise RuntimeError(job["run_id"])
        if job["run_id"] != replay_run_id(job["agg"], gamma, job["full_seed"]):
            raise RuntimeError("replay id mismatch")
    elif job["phase"] == "dev":
        if int(job["end"]) != 500 or job["run_id"] != dev_run_id(job["method"], job["agg"], gamma, job["full_seed"], freeze):
            raise RuntimeError(f"dev id mismatch {job['run_id']}")
        if freeze == "normal" and gamma not in TINY:
            raise RuntimeError("formal normal runs are only the two new positive gammas")
        if freeze in ("sf", "ff") and (job["method"] != "L" or gamma != ZERO):
            raise RuntimeError("frozen formal runs are L at gamma 0")
    else:
        raise RuntimeError("confirm is not authorized")
    if gamma == ZERO and "g0_s" not in job["run_id"]:
        raise RuntimeError(job["run_id"])
    if gamma == "0.015625" and "g0.015625_s" not in job["run_id"]:
        raise RuntimeError(job["run_id"])
    if gamma == "0.03125" and "g0.03125_s" not in job["run_id"]:
        raise RuntimeError(job["run_id"])
    return {
        "model": "smallcnn", "method": job["method"], "agg": job["agg"], "gamma": gamma,
        "freeze_mode": freeze, "step": job["step"], "local_lr": "0.01", "end": int(job["end"]),
        "beta1": "0", "beta2": "0.999", "eps": "0.001", "epochs": 1, "batch_size": 32,
        "momentum": "0", "weight_decay": "0", "full_seed": int(job["full_seed"]),
    }

def _gpu():
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return {"name": "unavailable", "used_mib": None, "total_mib": None}
    name, used, total = [part.strip() for part in proc.stdout.splitlines()[0].split(",")]
    return {"name": name, "used_mib": int(used), "total_mib": int(total)}

def _write_status():
    with _LOCK:
        pending = int(_POOL["pending"])
        rate = _POOL["rate"]
        if rate:
            eta_min = pending * 500.0 / float(rate) / 60.0
            rate_text = f"{rate:.3f} 轮/墙钟秒（本轮实测）"
        else:
            eta_min = pending * 500.0 / 4.21 / 60.0
            rate_text = "尚未形成本轮实测，暂用 M5 的约 4.21 轮/墙钟秒"
        gpu = _gpu()
        text = "\n".join([
            "# M6 状态", "",
            f"- 更新时间：{now()}",
            f"- 调度 PID：{os.getpid()}",
            f"- 完成 {_POOL['done']}，数值停止 {_POOL['stop']}，失败 {_POOL['fail']}，未完成 {pending}",
            f"- 当前并发：{_POOL['width']}",
            f"- 吞吐：{rate_text}",
            f"- 预计剩余：{eta_min:.1f} 分钟",
            f"- 显存：{gpu['used_mib']} / {gpu['total_mib']} MiB",
            f"- 备注：{_POOL['note']}", "",
        ])
        (OUT / "STATUS.md").write_text(text, encoding="utf-8")
        (OUT / "ETA.md").write_text(
            f"更新时间 {now()}。并发 {_POOL['width']}。{rate_text}。未完成 {pending} 条，预计剩余 {eta_min:.1f} 分钟。\n",
            encoding="utf-8",
        )

def _status_loop(stop_event):
    while not stop_event.wait(600):
        _write_status()

def inventory():
    manifest = json.loads((M5 / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    problems = []
    anchors = []
    for gamma, root in (("1.00", M4), ("0.0625", M5)):
        for agg in AGGS:
            for seed in SEEDS:
                run_id = f"dev_L_{agg}_g{gamma}_s{seed}"
                dest = root / "dev" / run_id
                record = {"run_id": run_id, "path": str(dest), "gamma": gamma, "agg": agg, "seed": seed}
                if not (dest / "DONE").exists() or not (dest / "metrics.jsonl").exists() or not (dest / "clients.jsonl").exists():
                    problems.append(f"{run_id} is missing a complete log")
                else:
                    digest = _digest(_client_key(_rows(dest / "clients.jsonl")))
                    expected = manifest["client_stream_sha256"][str(seed)]
                    record["client_stream_sha256"] = digest
                    record["stream_match"] = digest == expected
                    if digest != expected:
                        problems.append(f"{run_id} client stream does not match the M5 seed fingerprint")
                    ckpt = dest / "ckpt.pt"
                    record["full_model"] = ckpt.exists()
                anchors.append(record)
    OUT.mkdir(parents=True, exist_ok=True)
    if problems:
        (OUT / "BLOCKED.md").write_text("# M6 在开跑前暂停\n\n" + "\n".join(f"- {item}" for item in problems) + "\n", encoding="utf-8")
        return None
    return {"anchors": anchors, "client_stream_sha256": manifest["client_stream_sha256"], "partitions": manifest["partitions"], "val_idx_sha256": manifest["val_idx_sha256"]}

def run_cpu_checks():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HEAD_FORBID_TEST"] = "1"
    sys.path.insert(0, str(CODE))
    import numpy as np
    import torch
    import data as data_mod
    import gate_lib as gate
    import mechA_lib as mech
    import pv_lib as pv
    from aggregators import coordinate_median
    from m6_probe import objective_and_grad
    from m6_train import HEAD, apply_headlr_step, candidate_update
    from model import SmallCNN, flatten_params
    from server import initial_state

    for name in ("m6_keys.py", "m6_run.py", "m6_train.py", "m6_probe.py", "m6_analyze.py"):
        if "." + "2f" in (CODE / name).read_text(encoding="utf-8"):
            raise RuntimeError(f"{name} contains a two-decimal format")
    for key in list(POSITIVE) + [ZERO]:
        if format(gamma_decimal(key), "f") != key:
            raise RuntimeError(f"{key} does not round-trip")
    if round(float(gamma_decimal("0.015625")), 2) == float(gamma_decimal("0.015625")):
        raise RuntimeError("the one-sixty-fourth gamma survived two-decimal rounding")
    net = SmallCNN()
    if sum(p.numel() for p in net.parameters()) != 268746:
        raise RuntimeError("parameter count")
    slices = gate.param_slices(net)
    theta = flatten_params(net).detach().clone()
    cfg = pv.make_cfg(0.0025, 5)

    def fresh():
        state = initial_state(theta.clone(), cfg)
        state.beta1 = 0.0
        state.eps = pv.EPS
        state.v = torch.rand_like(theta) * 0.01
        state.m = torch.zeros_like(theta)
        state.t = 3
        return state

    generator = torch.Generator().manual_seed(11)
    g = torch.randn(theta.shape, generator=generator)
    state_a = fresh()
    state_b = fresh()
    state_b.t, state_b.m, state_b.v, state_b.theta = int(state_a.t), state_a.m.clone(), state_a.v.clone(), state_a.theta.clone()
    eff_l, _ = mech.layer_rms_step(state_a, g.clone(), 0.0025, slices)
    eff_new, _ = apply_headlr_step(state_b, g.clone(), 0.0025, slices, "L", "1.00", 4)
    if not torch.equal(eff_l, eff_new):
        raise RuntimeError("gamma 1 L left the original path")
    state = fresh()
    t0, v0 = int(state.t), state.v.clone()
    m_hat, v_hat = mech.adam_beta1_zero(state, g.clone())
    if int(state.t) != t0 + 1 or not torch.allclose(state.v, 0.999 * v0 + 0.001 * (g * g)):
        raise RuntimeError("moment update is not one step")
    v_after = state.v.clone()
    bases = {
        "L": candidate_update(m_hat, v_hat, 0.0025, state.eps, slices, "L", "1.00", 4),
        "H": candidate_update(m_hat, v_hat, 0.0025, state.eps, slices, "H", "1.00", 4),
    }
    if not torch.equal(state.v, v_after):
        raise RuntimeError("candidate wrote moments again")
    for method in ("L", "H"):
        for key in ("0.015625", "0.03125", "0.0625"):
            scaled = candidate_update(m_hat, v_hat, 0.0025, state.eps, slices, method, key, 4)
            for name, start, end in slices:
                if name not in HEAD:
                    if not torch.equal(bases[method][start:end], scaled[start:end]):
                        raise RuntimeError(f"non-head changed at {method} {key}")
                else:
                    manual = (float(gamma_decimal(key)) * bases[method][start:end].to(torch.float64)).to(bases[method].dtype)
                    if not torch.equal(manual, scaled[start:end]):
                        raise RuntimeError(f"head scale mismatch at {method} {key}")
    state_h = fresh()
    state_i = fresh()
    state_i.t, state_i.m, state_i.v, state_i.theta = int(state_h.t), state_h.m.clone(), state_h.v.clone(), state_h.theta.clone()
    eff_h, _ = mech.hybrid_rms_step(state_h, g.clone(), 0.0025, slices, HEAD)
    eff_h_new, _ = apply_headlr_step(state_i, g.clone(), 0.0025, slices, "H", "1.00", 4)
    if not torch.equal(eff_h, eff_h_new):
        raise RuntimeError("gamma 1 H left the original path")
    left = fresh()
    right = fresh()
    right.t, right.m, right.v, right.theta = int(left.t), left.m.clone(), left.v.clone(), left.theta.clone()
    init = left.theta.detach().clone()
    eff_l0, _ = apply_headlr_step(left, g.clone(), 0.0025, slices, "L", ZERO, 4, "normal", init)
    eff_h0, _ = apply_headlr_step(right, g.clone(), 0.0025, slices, "H", ZERO, 4, "normal", init.clone())
    if not torch.equal(eff_l0, eff_h0):
        raise RuntimeError("gamma 0 L and H applied updates differ")
    for name, start, end in slices:
        if name in HEAD and not torch.equal(eff_l0[start:end], torch.zeros_like(eff_l0[start:end])):
            raise RuntimeError("gamma 0 did not zero the head")
    parts = [(cid, 10, torch.tensor([float(9 - cid)])) for cid in range(10)]
    if float(coordinate_median(parts)[0]) != 4.5:
        raise RuntimeError("even median")
    try:
        data_mod._load_batch(CODE / "data" / "cifar-10-batches-py" / "test_batch")
    except RuntimeError as exc:
        if str(exc) != "tune touched the test set":
            raise
    else:
        raise RuntimeError("test batch guard did not fire")
    rng = np.random.default_rng(1)
    features = rng.normal(size=(40, 6))
    labels = rng.integers(0, 10, size=40)
    vec = rng.normal(size=10 * 6 + 10) * 0.01
    _value, grad, _ce = objective_and_grad(vec, features, labels, 0.001, 10)
    step = 1e-6
    for index in range(0, len(vec), 11):
        plus, minus = vec.copy(), vec.copy()
        plus[index] += step
        minus[index] -= step
        left_v, _, _ = objective_and_grad(plus, features, labels, 0.001, 10)
        right_v, _, _ = objective_and_grad(minus, features, labels, 0.001, 10)
        if abs((left_v - right_v) / (2 * step) - grad[index]) > 1e-5:
            raise RuntimeError("probe gradient does not match a finite difference")
    jobs = build_jobs(True)
    if len(jobs) != 32 or len({job["run_id"] for job in jobs}) != 32:
        raise RuntimeError("full plan is not 32 unique jobs")
    return {"ok": True, "gpu": _gpu(), "parameter_count": 268746}

def _dump(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def _same(path, payload):
    if not path.exists():
        _dump(path, payload)
        return
    old = json.loads(path.read_text(encoding="utf-8"))
    left = {key: value for key, value in old.items() if key != "written_at"}
    right = {key: value for key, value in payload.items() if key != "written_at"}
    if left != right:
        raise RuntimeError(f"frozen file changed: {path.name}")

def _formal_done():
    for root in ("dev", "replay"):
        base = OUT / root
        if not base.exists():
            continue
        for marker in base.glob("*/DONE"):
            if marker.is_file():
                return True
    return False

def write_freeze(found, checks, replay_l1, verify_notes):
    files = {name: sha256_file(CODE / name) for name in TRACKED}
    code_payload = {"written_at": now(), "files": files}
    data_payload = {
        "written_at": now(),
        "val_idx_sha256": found["val_idx_sha256"],
        "partitions": found["partitions"],
        "client_stream_sha256": found["client_stream_sha256"],
        "test_split": "not loaded",
    }
    plan = {"written_at": now(), "replay_l1": replay_l1, "jobs": build_jobs(replay_l1), "l1_verify": verify_notes}
    fixed = {
        "written_at": now(),
        "tiny": list(TINY),
        "anchors": list(ANCHORS),
        "positive": list(POSITIVE),
        "zero": ZERO,
        "eta": {agg: format(value, "f") for agg, value in ETA.items()},
        "freeze_modes": ["normal", "sf", "ff"],
        "probe_lambda_primary": "0.001",
        "probe_lambda_sensitivity": ["0.0001", "0.01"],
        "confirm": False,
    }
    lock = {"written_at": now(), "jobs": len(plan["jobs"]), "replay_l1": replay_l1, "confirm_authorized": False}
    freeze_fn = _same if _formal_done() else _dump
    freeze_fn(OUT / "CODE_MANIFEST.json", code_payload)
    freeze_fn(OUT / "DATA_MANIFEST.json", data_payload)
    freeze_fn(OUT / "RUN_PLAN.json", plan)
    freeze_fn(OUT / "FIXED_CONFIGS.json", fixed)
    freeze_fn(OUT / "FREEZE_LOCK.json", lock)
    _dump(OUT / "INVENTORY.json", {"written_at": now(), **found, "l1_verify": verify_notes, "replay_l1": replay_l1})
    _dump(OUT / "CPU_CHECKS.json", {"written_at": now(), **checks})
    if not (OUT / "EXPOSURE_LOG.md").exists():
        (OUT / "EXPOSURE_LOG.md").write_text(
            f"# 暴露记录\n\n{now()}：M6 是看过 M5 开发结果后的筛选。不读取官方测试集，也不读取 M4 confirm。\n",
            encoding="utf-8",
        )
    shutil.copy2(CODE / "PROTOCOL.md", OUT / "PROTOCOL.md")

def _check_identity():
    frozen = json.loads((OUT / "CODE_MANIFEST.json").read_text(encoding="utf-8"))
    for name in TRACKED:
        if frozen["files"][name] != sha256_file(CODE / name):
            raise SystemExit(f"hash mismatch {name}")

def _append(path, rows):
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

def _verify_done(dest, job):
    import pandas as pd

    end = int(job["end"])
    metrics = pd.read_parquet(dest / "metrics.parquet")
    clients = pd.read_parquet(dest / "clients.parquet")
    diag = pd.read_parquet(dest / "update_diag.parquet")
    trace = _rows(dest / "freeze_trace.jsonl")
    if [int(v) for v in metrics["round"].tolist()] != list(range(end + 1)):
        raise RuntimeError("metrics rounds are incomplete")
    if any("test" in column.lower() for column in metrics.columns):
        raise RuntimeError("metrics contain a test column")
    if len(clients) != end * 10 or not (clients["local_lr"] == 0.01).all():
        raise RuntimeError("client log is not 10 rows per round at lr 0.01")
    if [int(v) for v in diag["round"].tolist()] != list(range(10, end + 1, 10)):
        raise RuntimeError("diag rounds")
    if [int(row["round"]) for row in trace] != list(range(1, end + 1)):
        raise RuntimeError("freeze trace is not one row per training round")
    if set(diag["gamma"].astype(str)) != {job["gamma"]}:
        raise RuntimeError("diag gamma string mismatch")
    needed = [0, end] if job["phase"] == "smoke" else [0, 100, 300, 500]
    for rnd in needed:
        if rnd > end:
            continue
        if not (dest / "checkpoints" / f"round_{rnd:04d}.pt").exists():
            raise RuntimeError(f"missing snapshot {rnd}")
    if job["phase"] != "smoke":
        manifest = json.loads((OUT / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
        digest = _digest(_client_key(_rows(dest / "clients.jsonl")))
        if digest != manifest["client_stream_sha256"][str(int(job["full_seed"]))]:
            raise RuntimeError("client stream does not match the seed fingerprint")
    if job["freeze_mode"] in ("sf", "ff"):
        if any(not row["head_equal_init"] for row in trace):
            raise RuntimeError("a frozen head left initialization")
    if job["freeze_mode"] == "ff" and any(float(row["max_client_head_disp"]) != 0.0 for row in trace):
        raise RuntimeError("FF client head displacement is not zero")

def _frame(path):
    import pandas as pd

    return pd.DataFrame(_rows(path) or [])

def worker(qpath):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HEAD_FORBID_TEST"] = "1"
    sys.path.insert(0, str(CODE))
    from m6_train import HeadLRFault, run_m6
    from train import configure_runtime, get_device

    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    _check_identity()
    resolved = legal_job(job)
    dest = Path(job["dest"])
    if (dest / "DONE").exists() or (dest / "STOP").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.jsonl", "clients.jsonl", "update_diag.jsonl", "freeze_trace.jsonl"):
        path = dest / name
        if path.exists():
            residue = dest / f"residue_restart_{name}"
            if not residue.exists():
                shutil.copy2(path, residue)
            path.unlink()
    (dest / "spec.json").write_text(json.dumps({**job, "start_time": now()}, indent=2) + "\n", encoding="utf-8")
    (dest / "resolved_config.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    (dest / "launch_hashes.json").write_text(json.dumps({
        "code_manifest": sha256_file(OUT / "CODE_MANIFEST.json"),
        "worker_file": str(Path(__file__).resolve()),
    }, indent=2) + "\n", encoding="utf-8")
    cursors = {"metrics": 0, "clients": 0, "diag": 0, "trace": 0}

    def on_round(rnd, _state, rows, clients, diags, traces):
        _append(dest / "metrics.jsonl", rows[cursors["metrics"]:])
        _append(dest / "clients.jsonl", clients[cursors["clients"]:])
        _append(dest / "update_diag.jsonl", diags[cursors["diag"]:])
        _append(dest / "freeze_trace.jsonl", traces[cursors["trace"]:])
        cursors["metrics"], cursors["clients"], cursors["diag"], cursors["trace"] = len(rows), len(clients), len(diags), len(traces)

    try:
        configure_runtime()
        pack = _load_pack(int(job["full_seed"]))
        if pack.test_loaded:
            raise RuntimeError("worker loaded the test split")
        t0 = time.time()
        run_m6(job, pack, get_device(), on_round=on_round)
        _frame(dest / "metrics.jsonl").to_parquet(dest / "metrics.parquet", index=False)
        _frame(dest / "clients.jsonl").to_parquet(dest / "clients.parquet", index=False)
        _frame(dest / "update_diag.jsonl").to_parquet(dest / "update_diag.parquet", index=False)
        _frame(dest / "freeze_trace.jsonl").to_parquet(dest / "freeze_trace.parquet", index=False)
        (dest / "timing.json").write_text(json.dumps({"seconds": time.time() - t0}) + "\n", encoding="utf-8")
        _verify_done(dest, job)
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except HeadLRFault as exc:
        (dest / "STOP").write_text(f"round={exc.round_idx} stage={exc.stage} detail={exc.detail}\n", encoding="utf-8")
        print(f"STOP {job['run_id']}", flush=True)
        raise SystemExit(3)
    except Exception:
        traceback.print_exc()
        (dest / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise SystemExit(1)

def _load_pack(full_seed):
    import numpy as np
    import pv_lib as pv

    base = pv.load_base(include_test=False)
    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy").astype(np.int64)
    manifest_path = OUT / "DATA_MANIFEST.json"
    if not manifest_path.exists():
        manifest_path = M5 / "DATA_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    blob = np.load(manifest["partitions"][str(int(full_seed))]["path"])
    clients = [blob[f"c{i}"] for i in range(100)]
    pack = pv.preview_pack(base, val_idx, clients)
    if pack.test_loaded:
        raise RuntimeError("dev pack loaded the test split")
    return pack

def _launch(job):
    qpath = OUT / "queue" / f"{job['run_id']}.json"
    qpath.parent.mkdir(parents=True, exist_ok=True)
    qpath.write_text(json.dumps(job) + "\n", encoding="utf-8")
    log_path = OUT / "logs" / f"{job['run_id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [str(PY), "-u", str(CODE / "m6_run.py"), "worker", str(qpath)],
        cwd=str(CODE), stdout=handle, stderr=subprocess.STDOUT,
    )
    return {"proc": proc, "handle": handle, "t0": time.time(), "job": job}

def _archive(dest):
    for name in ("metrics.jsonl", "clients.jsonl", "update_diag.jsonl", "freeze_trace.jsonl", "FAILED", "timing.json"):
        path = dest / name
        if path.exists():
            shutil.copy2(path, dest / f"residue_oom1_{name}")
            path.unlink()

def _run_jobs(jobs):
    pending = []
    for job in jobs:
        dest = Path(job["dest"])
        if (dest / "DONE").exists():
            _POOL["done"] += 1
        elif (dest / "STOP").exists():
            _POOL["stop"] += 1
        else:
            pending.append(job)
    active, paused, reason, restarts, mem_hits = [], False, "", {}, 0
    headlines, started, finished_rounds = [], time.time(), 0
    _POOL["pending"] = len(pending)
    _POOL["width"] = 3
    _write_status()
    while pending or active:
        while pending and len(active) < int(_POOL["width"]) and not paused:
            active.append(_launch(pending.pop(0)))
            log(f"start {active[-1]['job']['run_id']}")
        if not active:
            break
        time.sleep(2)
        gpu = _gpu()
        if gpu["total_mib"] and gpu["used_mib"] > 0.85 * gpu["total_mib"]:
            mem_hits += 1
            if mem_hits >= 2 and _POOL["width"] > 1:
                _POOL["width"] -= 1
                mem_hits = 0
                log(f"显存持续超过 85%，并发降到 {_POOL['width']}")
        else:
            mem_hits = 0
        still = []
        for item in active:
            rc = item["proc"].poll()
            if rc is None:
                still.append(item)
                continue
            item["handle"].close()
            job, dest = item["job"], Path(item["job"]["dest"])
            log(f"exit {job['run_id']} rc={rc} seconds={time.time() - item['t0']:.1f}")
            if rc == 0 and (dest / "DONE").exists():
                _POOL["done"] += 1
                finished_rounds += int(job["end"])
                elapsed = time.time() - started
                _POOL["rate"] = finished_rounds / elapsed if elapsed else None
            elif rc == 3 or (dest / "STOP").exists():
                _POOL["stop"] += 1
            else:
                text = (dest / "FAILED").read_text(encoding="utf-8") if (dest / "FAILED").exists() else ""
                headline = text.strip().splitlines()[-1] if text.strip() else ""
                oom = "out of memory" in text.lower()
                if oom and restarts.get(job["run_id"], 0) < 1:
                    restarts[job["run_id"]] = 1
                    _archive(dest)
                    _POOL["width"] = max(1, int(_POOL["width"]) - 1)
                    pending.insert(0, job)
                    log(f"OOM 保留现场后重试 {job['run_id']}")
                else:
                    paused, reason = True, f"{job['run_id']} 失败"
                    pending.clear()
                    _POOL["fail"] += 1
                if headline and headline in headlines:
                    paused, reason = True, f"{job['run_id']} 与另一条任务同源失败"
                    pending.clear()
                if headline:
                    headlines.append(headline)
        active = still
        _POOL["pending"] = len(pending) + len(active)
        _write_status()
    return paused, reason

def _metric_map(path):
    return {int(row["round"]): row for row in _rows(path)}

def _compare_history(new_id, old_root, old_id):
    new = _metric_map(OUT / "smoke" / new_id / "metrics.jsonl")
    old = _metric_map(old_root / "dev" / old_id / "metrics.jsonl")
    probe = [abs(float(new[rnd]["probe_loss"]) - float(old[rnd]["probe_loss"])) for rnd in range(0, 21)]
    val_bad = []
    loss_bad = []
    for rnd in (10, 20):
        if abs(float(new[rnd]["val_acc"]) - float(old[rnd]["val_acc"])) > 1e-6:
            val_bad.append(rnd)
        if abs(float(new[rnd]["val_loss"]) - float(old[rnd]["val_loss"])) > 1e-5:
            loss_bad.append(rnd)
    new_clients = _client_key(_rows(OUT / "smoke" / new_id / "clients.jsonl"))
    old_clients = _client_key([row for row in _rows(old_root / "dev" / old_id / "clients.jsonl") if int(row["round"]) <= 20])
    return max(probe), val_bad, loss_bad, new_clients == old_clients

def _logit_reload(run_id):
    os.environ["HEAD_FORBID_TEST"] = "1"
    sys.path.insert(0, str(CODE))
    import torch
    from model import SmallCNN
    from train import configure_runtime, evaluate, get_device

    configure_runtime()
    device = get_device()
    blob = torch.load(OUT / "smoke" / run_id / "checkpoints" / "round_0020.pt", map_location="cpu", weights_only=False)
    model = SmallCNN().to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    pack = _load_pack(7001)
    captured = {}

    def hook(_module, inputs):
        captured["x"] = inputs[0].detach()

    handle = model.fc2.register_forward_pre_hook(hook)
    with torch.no_grad():
        logits = model(pack.x_val[:64].to(device))
        manual = model.fc2(captured["x"])
    handle.remove()
    err = float((logits - manual).abs().max().item())
    loss, acc = evaluate(model, pack.x_val, pack.y_val, 500)
    logged = _metric_map(OUT / "smoke" / run_id / "metrics.jsonl")[20]
    return err, abs(acc - float(logged["val_acc"])), abs(loss - float(logged["val_loss"]))

def run_smoke():
    manifest_sha = sha256_file(OUT / "CODE_MANIFEST.json")
    marker = OUT / "SMOKE_OK.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("code_manifest_sha256") == manifest_sha:
        log("SMOKE_ALREADY_OK")
        return
    jobs = []
    for run_id, (method, agg, gamma, seed, freeze) in SMOKE_ALLOW.items():
        jobs.append({
            "run_id": run_id, "phase": "smoke", "method": method, "agg": agg, "gamma": gamma,
            "freeze_mode": freeze, "step": format(ETA[agg], "f"), "local_lr": "0.01",
            "full_seed": seed, "end": 20, "record_diag": True, "model": "smallcnn",
            "dest": str(OUT / "smoke" / run_id),
        })
    _POOL.update({"done": 0, "stop": 0, "fail": 0, "note": "smoke", "width": 3})
    paused, reason = _run_jobs(jobs)
    if paused:
        raise RuntimeError(reason or "smoke failed")
    lines = ["# M6 smoke", "", f"时间：{now()}", ""]
    ok = True
    for new_id, old_root, old_id in (
        ("smoke_L_cwmed_g1.00_s7001", M4, "dev_L_cwmed_g1.00_s7001"),
        ("smoke_L_cwmed_g0.0625_s7001", M5, "dev_L_cwmed_g0.0625_s7001"),
    ):
        probe, val_bad, loss_bad, clients_ok = _compare_history(new_id, old_root, old_id)
        if val_bad or loss_bad or not clients_ok:
            ok = False
        lines.append(f"- {new_id} 对照 {old_id}：probe 最大绝对差 {probe:.3e}，验证精度超差轮 {val_bad or '无'}，验证损失超差轮 {loss_bad or '无'}，客户端一致={clients_ok}。")
    sf = {int(row["round"]): row for row in _rows(OUT / "smoke" / "smoke_SF_cwmed_g0_s7001" / "freeze_trace.jsonl")}
    sfh = {int(row["round"]): row for row in _rows(OUT / "smoke" / "smoke_SFH_cwmed_g0_s7001" / "freeze_trace.jsonl")}
    theta_same = all(sf[rnd]["theta_sha256"] == sfh[rnd]["theta_sha256"] for rnd in range(1, 21))
    sf_metrics = _metric_map(OUT / "smoke" / "smoke_SF_cwmed_g0_s7001" / "metrics.jsonl")
    sfh_metrics = _metric_map(OUT / "smoke" / "smoke_SFH_cwmed_g0_s7001" / "metrics.jsonl")
    val_same = all(sf_metrics[rnd]["val_acc"] == sfh_metrics[rnd]["val_acc"] for rnd in (10, 20))
    head_move = any(float(row["max_client_head_disp"]) > 0 for row in sf.values())
    ff = _rows(OUT / "smoke" / "smoke_FF_cwmed_g0_s7001" / "freeze_trace.jsonl")
    ff_zero = all(float(row["max_client_head_disp"]) == 0.0 and row["head_equal_init"] for row in ff)
    ff_backbone = any(float(row["norm_backbone"]) > 0 for row in ff)
    if not (theta_same and val_same and head_move and ff_zero and ff_backbone):
        ok = False
    lines.append(f"- SF-L 与 SF-H 逐轮参数哈希一致={theta_same}，第 10/20 轮验证一致={val_same}，SF 客户端出现非零头部位移={head_move}。")
    lines.append(f"- FF 客户端头部位移全为零={ff_zero}，骨干更新出现过非零={ff_backbone}。")
    for run_id in SMOKE_ALLOW:
        err, acc_diff, loss_diff = _logit_reload(run_id)
        if err > 0 or acc_diff > 1e-6 or loss_diff > 1e-5:
            ok = False
        lines.append(f"- {run_id} 快照回读：fc2(ReLU(fc1)) 最大绝对差 {err:.3e}，验证精度差 {acc_diff:.3e}，验证损失差 {loss_diff:.3e}。")
    lines.append("")
    lines.append("通过。" if ok else "未通过，正式任务不启动。")
    (OUT / "SMOKE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not ok:
        raise RuntimeError("smoke did not pass")
    marker.write_text(json.dumps({"written_at": now(), "code_manifest_sha256": manifest_sha}, indent=2) + "\n", encoding="utf-8")
    log("SMOKE_OK")
    _POOL.update({"done": 0, "stop": 0, "fail": 0, "note": ""})

def verify_l1():
    os.environ["HEAD_FORBID_TEST"] = "1"
    sys.path.insert(0, str(CODE))
    import torch
    from model import SmallCNN, load_params
    from train import configure_runtime, evaluate, get_device

    configure_runtime()
    device = get_device()
    notes = []
    failed = False
    pack_cache = {}
    for agg in AGGS:
        for seed in SEEDS:
            dest = M4 / "dev" / f"dev_L_{agg}_g1.00_s{seed}"
            blob = torch.load(dest / "ckpt.pt", map_location="cpu", weights_only=False)
            if int(blob["round"]) != 500 or tuple(blob["theta"].shape) != (268746,):
                failed = True
                notes.append({"run": f"dev_L_{agg}_g1.00_s{seed}", "ok": False, "reason": "checkpoint is not a round-500 full vector"})
                continue
            if seed not in pack_cache:
                pack_cache[seed] = _load_pack(seed)
            model = SmallCNN().to(device)
            load_params(model, blob["theta"].to(device))
            loss, acc = evaluate(model, pack_cache[seed].x_val, pack_cache[seed].y_val, 500)
            logged = _metric_map(dest / "metrics.jsonl")[500]
            acc_diff = abs(acc - float(logged["val_acc"]))
            loss_diff = abs(loss - float(logged["val_loss"]))
            ok = acc_diff <= 1e-6 and loss_diff <= 1e-5
            failed = failed or not ok
            notes.append({"run": f"dev_L_{agg}_g1.00_s{seed}", "ok": ok, "acc_diff": acc_diff, "loss_diff": loss_diff, "early_snapshots": "NA"})
            if ok:
                out = OUT / "reuse_l1" / f"dev_L_{agg}_g1.00_s{seed}" / "checkpoints"
                out.mkdir(parents=True, exist_ok=True)
                payload = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
                raw = b"".join(payload[name].numpy().tobytes() for name in payload)
                torch.save({
                    "state_dict": payload, "names": list(payload), "round": 500,
                    "run_id": f"dev_L_{agg}_g1.00_s{seed}", "full_seed": int(seed),
                    "method": "L", "agg": agg, "gamma": "1.00", "freeze_mode": "normal",
                    "sha256": hashlib.sha256(raw).hexdigest(), "source": str(dest / "ckpt.pt"),
                }, out / "round_0500.pt")
    return (not failed), notes

def compare_replays():
    rows = []
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    for job in plan["jobs"]:
        if job["phase"] != "replay":
            continue
        old_root = M5 if job["gamma"] == "0.0625" else M4
        old = old_root / "dev" / f"dev_L_{job['agg']}_g{job['gamma']}_s{job['full_seed']}"
        new = Path(job["dest"])
        if not (new / "DONE").exists() or not (new / "metrics.jsonl").exists():
            rows.append({"run_id": job["run_id"], "ok": False, "reason": "replay is not complete"})
            continue
        new_m, old_m = _metric_map(new / "metrics.jsonl"), _metric_map(old / "metrics.jsonl")
        acc = [abs(float(new_m[rnd]["val_acc"]) - float(old_m[rnd]["val_acc"])) for rnd in range(0, 501, 10)]
        loss = [abs(float(new_m[rnd]["val_loss"]) - float(old_m[rnd]["val_loss"])) for rnd in range(0, 501, 10)]
        probe = [abs(float(new_m[rnd]["probe_loss"]) - float(old_m[rnd]["probe_loss"])) for rnd in range(0, 501)]
        clients_ok = _client_key(_rows(new / "clients.jsonl")) == _client_key(_rows(old / "clients.jsonl"))
        ok = max(acc) <= 1e-6 and max(loss) <= 1e-5 and clients_ok
        rows.append({
            "run_id": job["run_id"], "ok": ok, "max_val_acc_diff": max(acc),
            "max_val_loss_diff": max(loss), "max_probe_diff": max(probe), "clients_match": clients_ok,
        })
    return rows

def start():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HEAD_FORBID_TEST"] = "1"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    _dump(OUT / "SCHEDULER.json", {"pid": os.getpid(), "started_at": now()})
    found = inventory()
    if found is None:
        log("BLOCKED")
        return
    checks = run_cpu_checks()
    reuse_l1, notes = verify_l1()
    log(f"L1_REUSE {reuse_l1}")
    write_freeze(found, checks, replay_l1=not reuse_l1, verify_notes=notes)
    log("CPU_CHECKS_OK")
    stop_event = threading.Event()
    threading.Thread(target=_status_loop, args=(stop_event,), daemon=True).start()
    try:
        run_smoke()
        paused, reason = _run_jobs(build_jobs(replay_l1=not reuse_l1))
        if paused:
            (OUT / "FAULT_REPORT.md").write_text(f"# M6 派发已暂停\n\n{now()}：{reason}\n", encoding="utf-8")
            log(f"PAUSED {reason}")
        replays = compare_replays()
        _dump(OUT / "REPLAY_CHECKS.json", {"written_at": now(), "rows": replays})
        blocked = {row["run_id"] for row in replays if not row["ok"]}
        if blocked:
            (OUT / "BLOCKED.md").write_text("# 锚点回放未能与历史验证记录混合\n\n见 REPLAY_CHECKS.json。这些回放不进入与旧曲线的混合比较。\n", encoding="utf-8")
            log(f"REPLAY_MISMATCH {sorted(blocked)}")
        from m6_probe import execute_probes
        execute_probes(blocked)
        from m6_analyze import analyze
        analyze()
        log("ANALYZE_OK")
    finally:
        stop_event.set()
        _write_status()

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "checks":
        os.environ["HEAD_FORBID_TEST"] = "1"
        if inventory() is None:
            raise SystemExit(2)
        run_cpu_checks()
        print("CPU_CHECKS_OK")
    elif cmd == "worker":
        worker(sys.argv[2])
    elif cmd == "start":
        start()
    elif cmd == "analyze":
        from m6_analyze import analyze
        analyze()
    else:
        raise SystemExit(cmd)
