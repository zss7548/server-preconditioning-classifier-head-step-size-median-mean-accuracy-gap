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
OUT = PROJECT / "out" / "m5_headlr_stability"
M4 = PROJECT / "out" / "m4_final_headlr"
PREVIEW = PROJECT / "out" / "preview"
PY = Path(sys.executable)
TZ = timezone(timedelta(hours=8))
M4_PRIOR_RATE = 4.21

from m5_keys import (
    AGGS,
    ALL_GAMMAS,
    ETA,
    METHODS,
    NEW_GAMMAS,
    OLD_GAMMAS,
    PRIMARY,
    SEEDS,
    dev_run_id,
    eta_float,
    gamma_decimal,
)

TRACKED = (
    "m5_run.py", "m5_keys.py", "m5_analyze.py", "headlr_lib.py", "PROTOCOL.md",
    "mechA_lib.py", "pv_lib.py", "train.py", "model.py", "server.py",
    "aggregators.py", "phaseE_lib.py", "gate_lib.py", "derive.py", "data.py",
    "canon/aggregate.py",
)
SMOKE_ALLOW = {
    "smoke_L_cwmed_g0.50_s7001": ("L", "cwmed", "0.50", 7001),
    "smoke_H_umean_g0.50_s7002": ("H", "umean", "0.50", 7002),
    "smoke_L_cwmed_g0.0625_s7001": ("L", "cwmed", "0.0625", 7001),
    "smoke_H_umean_g0.125_s7002": ("H", "umean", "0.125", 7002),
}
_STATUS_LOCK = threading.Lock()
_POOL = {"done": 0, "stop": 0, "fail": 0, "pending": 0, "width": 3, "rate": None, "note": ""}

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def sha256(path):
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

def _json_rows(path):
    if not path.exists():
        return None
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def _window_pct(rows):
    by_round = {int(row["round"]): row for row in rows}
    vals = []
    for rnd in PRIMARY:
        row = by_round.get(int(rnd))
        if row is None or row.get("val_acc") is None:
            raise RuntimeError(f"missing val_acc at {rnd}")
        value = float(row["val_acc"])
        if value != value or value in (float("inf"), float("-inf")):
            raise RuntimeError(f"non-finite val_acc at {rnd}")
        vals.append(value)
    return sum(vals) / float(len(vals)) * 100.0

def _client_key(rows):
    return tuple(
        (int(row["round"]), int(row["client_id"]), int(row["n_i"]), int(row["K_i"]))
        for row in rows
    )

def _stream_digest(key):
    digest = hashlib.sha256()
    for rnd, cid, n_i, k_i in key:
        digest.update(f"{rnd},{cid},{n_i},{k_i}\n".encode("ascii"))
    return digest.hexdigest()

def build_jobs():
    jobs = []
    pairs = ((7001, "umean"), (7002, "cwmed"), (7001, "cwmed"), (7002, "umean"))
    for gamma in NEW_GAMMAS:
        for method in METHODS:
            for seed, agg in pairs:
                run_id = dev_run_id(method, agg, gamma, seed)
                jobs.append({
                    "run_id": run_id,
                    "method": method,
                    "agg": agg,
                    "gamma": gamma,
                    "step": format(ETA[agg], "f"),
                    "local_lr": "0.01",
                    "full_seed": int(seed),
                    "end": 500,
                    "phase": "dev",
                    "record_diag": True,
                    "model": "smallcnn",
                    "dest": str(OUT / "dev" / run_id),
                })
    if len(jobs) != 32 or len({job["run_id"] for job in jobs}) != 32:
        raise RuntimeError("new dev plan is not 32 unique jobs")
    return jobs

def _analysis_keys():
    keys = []
    for gamma in ALL_GAMMAS:
        for method in METHODS:
            for agg in AGGS:
                for seed in SEEDS:
                    keys.append(dev_run_id(method, agg, gamma, seed))
    if len(keys) != 64 or len(set(keys)) != 64:
        raise RuntimeError("analysis keys are not 64 unique runs")
    return keys

def legal_job(job):
    phase = job["phase"]
    gamma = job["gamma"]
    if not isinstance(gamma, str) or gamma not in ALL_GAMMAS:
        raise RuntimeError(f"gamma is not a whitelist string: {gamma!r}")
    if job["method"] not in METHODS or job["agg"] not in AGGS:
        raise RuntimeError(job["run_id"])
    if Decimal(job["step"]) != ETA[job["agg"]] or job["local_lr"] != "0.01":
        raise RuntimeError(f"eta or local lr conflict for {job['run_id']}")
    if int(job["full_seed"]) not in SEEDS or job["model"] != "smallcnn":
        raise RuntimeError(job["run_id"])
    if phase == "dev":
        if gamma not in NEW_GAMMAS or int(job["end"]) != 500:
            raise RuntimeError(f"formal job left the new 32-run plan: {job['run_id']}")
        if job["run_id"] != dev_run_id(job["method"], job["agg"], gamma, job["full_seed"]):
            raise RuntimeError("run_id does not match the resolved gamma string")
    elif phase == "smoke":
        expected = SMOKE_ALLOW.get(job["run_id"])
        if expected != (job["method"], job["agg"], gamma, int(job["full_seed"])) or int(job["end"]) != 20:
            raise RuntimeError(f"smoke job is not one of the four allowed runs: {job['run_id']}")
    else:
        raise RuntimeError("confirm is not authorized in M5")
    if f"_g{gamma}_" not in job["run_id"] or "_g0.12_" in job["run_id"] or "_g0.06_" in job["run_id"]:
        raise RuntimeError(f"run_id collapsed a gamma string: {job['run_id']}")
    return {
        "model": "smallcnn",
        "method": job["method"],
        "agg": job["agg"],
        "gamma": gamma,
        "step": job["step"],
        "local_lr": "0.01",
        "end": int(job["end"]),
        "beta1": "0",
        "beta2": "0.999",
        "eps": "0.001",
        "epochs": 1,
        "batch_size": 32,
        "momentum": "0",
        "weight_decay": "0",
        "clients_per_round": 10,
        "n_clients": 100,
        "dirichlet_alpha": "0.1",
        "full_seed": int(job["full_seed"]),
    }

def _gpu_query():
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return {"name": "unavailable", "used_mib": None, "total_mib": None}
    name, used, total = [part.strip() for part in proc.stdout.splitlines()[0].split(",")]
    return {"name": name, "used_mib": int(used), "total_mib": int(total)}

def _write_status():
    with _STATUS_LOCK:
        pending = int(_POOL["pending"])
        rate = _POOL["rate"]
        if rate:
            eta_min = pending * 500.0 / float(rate) / 60.0
            rate_text = f"{rate:.3f} 轮/墙钟秒（本轮实测）"
        else:
            eta_min = pending * 500.0 / M4_PRIOR_RATE / 60.0
            rate_text = "尚未形成本轮实测，暂用 M4 的 4.21 轮/墙钟秒作先验"
        gpu = _gpu_query()
        text = "\n".join([
            "# M5 状态",
            "",
            f"- 更新时间：{now()}",
            f"- 调度 PID：{os.getpid()}",
            f"- 完成 { _POOL['done'] }，数值停止 { _POOL['stop'] }，失败 { _POOL['fail'] }，未完成 { pending }",
            f"- 当前并发：{_POOL['width']}",
            f"- 吞吐：{rate_text}",
            f"- 预计剩余：{eta_min:.1f} 分钟",
            f"- 显存：{gpu['used_mib']} / {gpu['total_mib']} MiB",
            f"- 备注：{_POOL['note']}",
            "",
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
    import pandas as pd

    tuning = json.loads((M4 / "TUNING_SELECTION.json").read_text(encoding="utf-8"))
    problems = []
    runs = []
    streams = {7001: {}, 7002: {}}
    for method in METHODS:
        for agg in AGGS:
            cell = tuning["cells"][f"{method}_{agg}"]
            score_by_gamma = {item["gamma"]: item for item in cell["scores"]}
            for gamma in OLD_GAMMAS:
                for seed in SEEDS:
                    run_id = dev_run_id(method, agg, gamma, seed)
                    dest = M4 / "dev" / run_id
                    record = {
                        "run_id": run_id, "source": "m4_dev", "path": str(dest),
                        "method": method, "agg": agg, "gamma": gamma, "full_seed": seed,
                    }
                    if not (dest / "DONE").exists() or not (dest / "spec.json").exists():
                        problems.append(f"{run_id}: missing DONE or spec")
                        runs.append(record)
                        continue
                    spec = json.loads((dest / "spec.json").read_text(encoding="utf-8"))
                    if spec.get("gamma") != gamma or spec.get("method") != method or spec.get("agg") != agg:
                        problems.append(f"{run_id}: spec identity does not match the file name")
                    if int(spec.get("full_seed", -1)) != seed or int(spec.get("end", -1)) != 500:
                        problems.append(f"{run_id}: seed or length does not match")
                    if Decimal(str(spec.get("step"))) != ETA[agg]:
                        problems.append(f"{run_id}: eta does not match the aggregator")
                    metrics_path = dest / "metrics.parquet"
                    json_metrics = _json_rows(dest / "metrics.jsonl")
                    if not metrics_path.exists() or json_metrics is None:
                        problems.append(f"{run_id}: metrics parquet or jsonl is missing")
                        runs.append(record)
                        continue
                    frame = pd.read_parquet(metrics_path)
                    parquet_rows = frame.to_dict("records")
                    try:
                        parquet_score = _window_pct(parquet_rows)
                        json_score = _window_pct(json_metrics)
                    except RuntimeError as exc:
                        problems.append(f"{run_id}: {exc}")
                        runs.append(record)
                        continue
                    if abs(parquet_score - json_score) > 1e-6:
                        problems.append(f"{run_id}: jsonl and parquet validation scores differ by {parquet_score - json_score}")
                    saved = score_by_gamma[gamma]
                    saved_seed = float(saved[f"s{seed}"])
                    if abs(parquet_score - saved_seed) > 1e-6:
                        problems.append(
                            f"{run_id}: raw score {parquet_score} differs from TUNING_SELECTION {saved_seed}"
                        )
                    json_clients = _json_rows(dest / "clients.jsonl")
                    if json_clients is None or not (dest / "clients.parquet").exists():
                        problems.append(f"{run_id}: client log is missing")
                    else:
                        clients = pd.read_parquet(dest / "clients.parquet")
                        if "local_lr" not in clients.columns or not (clients["local_lr"] == 0.01).all():
                            problems.append(f"{run_id}: client learning rate is not 0.01")
                        parquet_key = _client_key(clients.to_dict("records"))
                        json_key = _client_key(json_clients)
                        if parquet_key != json_key:
                            problems.append(f"{run_id}: client jsonl and parquet disagree")
                        streams[seed].setdefault(_stream_digest(json_key), []).append(run_id)
                    diag_note = "present" if (dest / "update_diag.parquet").exists() else "NA"
                    record.update({
                        "score_pct": parquet_score,
                        "json_parquet_score_absdiff_pp": abs(parquet_score - json_score),
                        "tuning_absdiff_pp": abs(parquet_score - saved_seed),
                        "update_diag": diag_note,
                        "verified": True,
                    })
                    runs.append(record)
    for seed, groups in streams.items():
        if len(groups) != 1:
            problems.append(f"seed {seed}: M4 client streams are not identical across the 16 old runs")
    payload = {
        "written_at": now(),
        "timezone": "+08:00",
        "exposure": "M5 was specified after the M4 test result was known. It is an exploratory dev extension. It does not read M4 confirm or any test score to choose a run.",
        "m4_runs": runs,
        "problems": problems,
        "client_stream_sha256": {
            str(seed): next(iter(groups)) if len(groups) == 1 else None
            for seed, groups in streams.items()
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    if problems:
        (OUT / "BLOCKED.md").write_text(
            "# M5 在开跑前暂停\n\n旧开发日志的验证分数或训练身份不一致。新的 32 条没有启动。\n\n"
            + "\n".join(f"- {item}" for item in problems) + "\n",
            encoding="utf-8",
        )
        (OUT / "INVENTORY_PROBLEMS.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return None
    return payload

def _check_partition(seed, y_pool):
    import numpy as np

    names = [
        M4 / "splits" / f"partition_{seed}.npz",
        PROJECT / "out" / "cls" / "splits" / f"partition_{seed}.npz",
        PREVIEW / "splits" / f"partition_{seed}.npz",
        PROJECT / "out" / "mechA" / "splits" / f"partition_{seed}.npz",
    ]
    path = next((item for item in names if item.exists()), None)
    if path is None:
        raise RuntimeError(f"partition for seed {seed} is missing; M5 will not rebuild it silently")
    blob = np.load(path)
    clients = [np.asarray(blob[f"c{i}"], dtype=np.int64) for i in range(100)]
    joined = np.concatenate(clients)
    if joined.shape[0] != 45000 or len(set(joined.tolist())) != 45000:
        raise RuntimeError(f"seed {seed} client indices are not a permutation of the 45000 pool")
    if int(joined.min()) != 0 or int(joined.max()) != 44999:
        raise RuntimeError(f"seed {seed} client indices are not pool-relative 0..44999")
    counts = np.zeros((100, 10), dtype=np.int64)
    for cid, idx in enumerate(clients):
        labels = y_pool[idx]
        if int(labels.shape[0]) != int(idx.shape[0]):
            raise RuntimeError("label lookup length mismatch")
        for label in labels.tolist():
            counts[cid, int(label)] += 1
        if int(counts[cid].sum()) != int(idx.shape[0]):
            raise RuntimeError(f"class counts for client {cid} do not sum to n_i")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "n_clients": 100,
        "pool_coverage": 45000,
    }

def run_cpu_checks(stream_sha):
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
    from headlr_lib import HEAD, apply_headlr_step, candidate_update
    from model import SmallCNN, flatten_params
    from server import initial_state

    authored = ("m5_keys.py", "m5_run.py", "m5_analyze.py", "headlr_lib.py")
    for name in authored:
        text = (CODE / name).read_text(encoding="utf-8")
        if "." + "2f" in text:
            raise RuntimeError(f"{name} contains a two-decimal format")
    seen = []
    for key in ALL_GAMMAS:
        dec = gamma_decimal(key)
        rendered = format(dec, "f")
        if rendered != key:
            raise RuntimeError(f"{key} does not round-trip through Decimal, got {rendered}")
        seen.append(dec)
    if len(set(seen)) != 8:
        raise RuntimeError("gamma decimals collide")
    if round(float(gamma_decimal("0.125")), 2) != 0.12:
        raise RuntimeError("the collision check no longer detects a two-decimal collapse")
    if format(gamma_decimal("0.125"), "f") == "0.12":
        raise RuntimeError("the whitelist string for one eighth collapsed")
    jobs = build_jobs()
    if any(job["gamma"] in OLD_GAMMAS for job in jobs):
        raise RuntimeError("a new job uses a historical gamma")
    _analysis_keys()

    net = SmallCNN()
    if sum(p.numel() for p in net.parameters()) != 268746:
        raise RuntimeError("SmallCNN parameter count is not 268746")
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
    state_b.t = int(state_a.t)
    state_b.m = state_a.m.clone()
    state_b.v = state_a.v.clone()
    state_b.theta = state_a.theta.clone()
    eff_l, _ = mech.layer_rms_step(state_a, g.clone(), 0.0025, slices)
    eff_new, _ = apply_headlr_step(state_b, g.clone(), 0.0025, slices, "L", "1.00", 4)
    if not torch.equal(eff_l, eff_new) or not torch.equal(state_a.v, state_b.v):
        raise RuntimeError("gamma 1.00 L left the original layer-RMS path")
    state_a = fresh()
    state_b = fresh()
    state_b.t = int(state_a.t)
    state_b.m = state_a.m.clone()
    state_b.v = state_a.v.clone()
    state_b.theta = state_a.theta.clone()
    eff_h, _ = mech.hybrid_rms_step(state_a, g.clone(), 0.0025, slices, HEAD)
    eff_new, _ = apply_headlr_step(state_b, g.clone(), 0.0025, slices, "H", "1.00", 4)
    if not torch.equal(eff_h, eff_new) or not torch.equal(state_a.theta, state_b.theta):
        raise RuntimeError("gamma 1.00 H left the original hybrid path")

    state = fresh()
    t0 = int(state.t)
    v0 = state.v.clone()
    m_hat, v_hat = mech.adam_beta1_zero(state, g.clone())
    expected_v = 0.999 * v0 + 0.001 * (g * g)
    if int(state.t) != t0 + 1 or not torch.allclose(state.v, expected_v):
        raise RuntimeError("moment update is not one beta2 step")
    v_after = state.v.clone()
    base = candidate_update(m_hat, v_hat, 0.0025, state.eps, slices, "H", "1.00", 4)
    if not torch.equal(state.v, v_after) or int(state.t) != t0 + 1:
        raise RuntimeError("candidate update wrote the moments a second time")
    for key in ("0.0625", "0.125", "0.25", "0.35"):
        scaled = candidate_update(m_hat, v_hat, 0.0025, state.eps, slices, "H", key, 4)
        for name, start, end in slices:
            if name not in HEAD:
                if not torch.equal(base[start:end], scaled[start:end]):
                    raise RuntimeError(f"non-head update changed at gamma {key}")
            else:
                manual = (float(gamma_decimal(key)) * base[start:end].to(dtype=torch.float64)).to(dtype=base.dtype)
                if not torch.equal(manual, scaled[start:end]):
                    raise RuntimeError(f"head scale mismatch at gamma {key} tensor {name}")
    zero = fresh()
    zero.v.zero_()
    zero.t = 0
    eff_zero, _ = apply_headlr_step(zero, torch.zeros_like(theta), 0.0025, slices, "L", "0.0625", 1)
    if not torch.isfinite(eff_zero).all():
        raise RuntimeError("a zero aggregate was not finite")

    parts = [(cid, 10, torch.tensor([float(9 - cid)])) for cid in range(10)]
    median = coordinate_median(parts)
    if float(median[0]) != 4.5:
        raise RuntimeError(f"even coordinate median is {float(median[0])}, not 4.5")

    try:
        data_mod._load_batch(CODE / "data" / "cifar-10-batches-py" / "test_batch")
    except RuntimeError as exc:
        if str(exc) != "tune touched the test set":
            raise
    else:
        raise RuntimeError("opening test_batch did not trip the guard")

    base_pack = pv.load_base(include_test=False)
    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy").astype(np.int64)
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    pool_idx = np.flatnonzero(pool).astype(np.int64)
    if pool_idx.shape[0] != 45000 or len(set(pool_idx.tolist()) & set(val_idx.tolist())) != 0:
        raise RuntimeError("validation split is not disjoint from the 45000 training pool")
    if set(pool_idx.tolist()) | set(val_idx.tolist()) != set(range(50000)):
        raise RuntimeError("validation and training pool do not cover the 50000 images")
    y_pool = np.asarray(base_pack["y_numpy"])[pool_idx]
    partitions = {str(seed): _check_partition(seed, y_pool) for seed in SEEDS}
    pack = pv.preview_pack(base_pack, val_idx, [np.arange(10)])
    if pack.test_loaded:
        raise RuntimeError("dev pack loaded the test split")
    try:
        _ = pack.x_test.shape
    except RuntimeError as exc:
        if "tune touched the test set" not in str(exc):
            raise
    else:
        raise RuntimeError("ForbiddenTest did not fire")

    versions = {}
    for module_name in ("torch", "numpy", "scipy", "pandas"):
        module = __import__(module_name)
        versions[module_name] = module.__version__
    return {
        "written_at": now(),
        "ok": True,
        "parameter_count": 268746,
        "gamma_roundtrip": list(ALL_GAMMAS),
        "new_jobs": 32,
        "analysis_keys": 64,
        "moment_once": True,
        "even_median": 4.5,
        "test_guard": True,
        "partitions": partitions,
        "client_stream_sha256": stream_sha,
        "val_idx_sha256": sha256(PREVIEW / "splits" / "val_idx.npy"),
        "config_sha256": sha256(CODE / "config.yaml"),
        "versions": versions,
        "python": sys.version,
        "gpu": _gpu_query(),
    }

def _dump(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def _same_frozen(path, payload):
    if not path.exists():
        _dump(path, payload)
        return
    old = json.loads(path.read_text(encoding="utf-8"))
    left = {key: value for key, value in old.items() if key != "written_at"}
    right = {key: value for key, value in payload.items() if key != "written_at"}
    if left != right:
        raise RuntimeError(f"frozen file changed: {path.name}")

def write_freeze(inventory_payload, checks):
    code_files = {name: sha256(CODE / name) for name in TRACKED}
    code_payload = {"written_at": now(), "files": code_files}
    data_payload = {
        "written_at": now(),
        "val_idx": str(PREVIEW / "splits" / "val_idx.npy"),
        "val_idx_sha256": checks["val_idx_sha256"],
        "config_sha256": checks["config_sha256"],
        "partitions": checks["partitions"],
        "client_stream_sha256": checks["client_stream_sha256"],
        "test_split": "not loaded",
    }
    jobs = build_jobs()
    plan = {"written_at": now(), "jobs": jobs, "read_only_m4": inventory_payload["m4_runs"]}
    fixed = {
        "written_at": now(),
        "new_gammas": list(NEW_GAMMAS),
        "old_gammas": list(OLD_GAMMAS),
        "eta": {agg: format(value, "f") for agg, value in ETA.items()},
        "local_lr": "0.01",
        "rounds": 500,
        "seeds": list(SEEDS),
        "methods": list(METHODS),
        "aggregators": list(AGGS),
        "width": 3,
        "confirm": False,
    }
    lock = {
        "written_at": now(),
        "code_manifest_sha256": sha256_payload(code_payload),
        "new_jobs": 32,
        "read_only_jobs": 32,
        "confirm_authorized": False,
    }
    _same_frozen(OUT / "CODE_MANIFEST.json", code_payload)
    _same_frozen(OUT / "DATA_MANIFEST.json", data_payload)
    _same_frozen(OUT / "RUN_PLAN.json", plan)
    _same_frozen(OUT / "FIXED_CONFIGS.json", fixed)
    _same_frozen(OUT / "FREEZE_LOCK.json", lock)
    _dump(OUT / "INVENTORY.json", inventory_payload)
    _dump(OUT / "CPU_CHECKS.json", checks)
    if not (OUT / "PROTOCOL.md").exists():
        shutil.copy2(CODE / "PROTOCOL.md", OUT / "PROTOCOL.md")
    exposure = OUT / "EXPOSURE_LOG.md"
    if not exposure.exists():
        exposure.write_text(
            "# 暴露记录\n\n"
            f"{now()}：M5 是在看过 M4 官方测试结果之后提出的探索性开发扩展。"
            "开发种子 7001 和 7002 的验证集历史上已经使用过。本轮不加载官方测试集，也不读取 M4 confirm。\n",
            encoding="utf-8",
        )

def sha256_payload(payload):
    body = json.dumps(payload["files"], sort_keys=True).encode("utf-8")
    return hashlib.sha256(body).hexdigest()

def _check_identity():
    if Path(__file__).resolve() != CODE / "m5_run.py":
        raise SystemExit("worker is not the frozen m5_run.py")
    frozen = json.loads((OUT / "CODE_MANIFEST.json").read_text(encoding="utf-8"))
    for name in TRACKED:
        if frozen["files"][name] != sha256(CODE / name):
            raise SystemExit(f"hash mismatch {name}")

def _append_jsonl(path, rows):
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

def _verify_done(dest, job):
    import pandas as pd

    metrics = pd.read_parquet(dest / "metrics.parquet")
    clients = pd.read_parquet(dest / "clients.parquet")
    diag = pd.read_parquet(dest / "update_diag.parquet")
    end = int(job["end"])
    rounds = [int(v) for v in metrics["round"].tolist()]
    if rounds != list(range(end + 1)):
        raise RuntimeError("metrics rounds are not complete")
    if any("test" in column.lower() for column in metrics.columns):
        raise RuntimeError("metrics contain a test column")
    for rnd in range(0, end + 1, 10):
        row = metrics.loc[metrics["round"] == rnd].iloc[0]
        if pd.isna(row["val_acc"]) or pd.isna(row["val_loss"]):
            raise RuntimeError(f"missing validation at {rnd}")
    if not np_finite(metrics["probe_loss"].to_numpy()):
        raise RuntimeError("probe is not finite")
    if len(clients) != end * 10:
        raise RuntimeError("client row count is not 10 per training round")
    if not (clients["local_lr"] == 0.01).all():
        raise RuntimeError("logged local learning rate is not 0.01")
    expected_diag = list(range(10, end + 1, 10))
    if [int(v) for v in diag["round"].tolist()] != expected_diag:
        raise RuntimeError("update diag rounds are not every 10 training rounds")
    if set(diag["gamma"].astype(str)) != {job["gamma"]}:
        raise RuntimeError("update diag gamma string does not match the job")
    json_metrics = _json_rows(dest / "metrics.jsonl")
    json_clients = _json_rows(dest / "clients.jsonl")
    json_diag = _json_rows(dest / "update_diag.jsonl")
    if [int(row["round"]) for row in json_metrics] != rounds:
        raise RuntimeError("metrics jsonl and parquet rounds differ")
    if _client_key(json_clients) != _client_key(clients.to_dict("records")):
        raise RuntimeError("client jsonl and parquet differ")
    if [int(row["round"]) for row in json_diag] != expected_diag:
        raise RuntimeError("diag jsonl and parquet differ")
    if job["phase"] == "dev":
        manifest = json.loads((OUT / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
        digest = _stream_digest(_client_key(json_clients))
        expected = manifest["client_stream_sha256"][str(int(job["full_seed"]))]
        if digest != expected:
            raise RuntimeError("client stream does not match the M4 seed fingerprint")

def np_finite(values):
    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    return bool(np.isfinite(array).all())

def worker(qpath):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HEAD_FORBID_TEST"] = "1"
    sys.path.insert(0, str(CODE))
    import pandas as pd
    from headlr_lib import HeadLRFault, run_headlr
    from train import configure_runtime, get_device

    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    _check_identity()
    resolved = legal_job(job)
    dest = Path(job["dest"])
    if (dest / "DONE").exists() or (dest / "STOP").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.jsonl", "clients.jsonl", "update_diag.jsonl"):
        path = dest / name
        if path.exists():
            residue = dest / f"residue_restart_{name}"
            if not residue.exists():
                shutil.copy2(path, residue)
            path.unlink()
    (dest / "spec.json").write_text(json.dumps({**job, "start_time": now()}, indent=2) + "\n", encoding="utf-8")
    (dest / "resolved_config.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    (dest / "launch_hashes.json").write_text(json.dumps({
        "code_manifest": sha256(OUT / "CODE_MANIFEST.json"),
        "data_manifest": sha256(OUT / "DATA_MANIFEST.json"),
        "worker_file": str(Path(__file__).resolve()),
    }, indent=2) + "\n", encoding="utf-8")
    cursors = {"metrics": 0, "clients": 0, "diag": 0}

    def on_round(rnd, _state, rows, clients, diags):
        _append_jsonl(dest / "metrics.jsonl", rows[cursors["metrics"]:])
        _append_jsonl(dest / "clients.jsonl", clients[cursors["clients"]:])
        _append_jsonl(dest / "update_diag.jsonl", diags[cursors["diag"]:])
        cursors["metrics"] = len(rows)
        cursors["clients"] = len(clients)
        cursors["diag"] = len(diags)

    try:
        configure_runtime()
        pack = _load_pack(int(job["full_seed"]))
        if pack.test_loaded:
            raise RuntimeError("worker loaded the test split")
        t0 = time.time()
        run_headlr(job, pack, get_device(), on_round=on_round)
        _frame_from_jsonl(dest / "metrics.jsonl").to_parquet(dest / "metrics.parquet", index=False)
        _frame_from_jsonl(dest / "clients.jsonl").to_parquet(dest / "clients.parquet", index=False)
        _frame_from_jsonl(dest / "update_diag.jsonl").to_parquet(dest / "update_diag.parquet", index=False)
        (dest / "timing.json").write_text(json.dumps({"seconds": time.time() - t0, "resumed": False}) + "\n", encoding="utf-8")
        _verify_done(dest, job)
        disk_spec = json.loads((dest / "spec.json").read_text(encoding="utf-8"))
        if disk_spec["gamma"] != job["gamma"] or disk_spec["run_id"] != job["run_id"]:
            raise RuntimeError("spec on disk drifted away from the queued job")
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except HeadLRFault as exc:
        (dest / "STOP").write_text(
            f"round={exc.round_idx} stage={exc.stage} detail={exc.detail}\n",
            encoding="utf-8",
        )
        print(f"STOP {job['run_id']}", flush=True)
        raise SystemExit(3)
    except Exception:
        traceback.print_exc()
        text = traceback.format_exc()
        if "client stream does not match" in text:
            (dest / "MIXUP").write_text(text, encoding="utf-8")
        (dest / "FAILED").write_text(text, encoding="utf-8")
        raise SystemExit(1)

def _frame_from_jsonl(path):
    import pandas as pd

    rows = _json_rows(path)
    return pd.DataFrame(rows if rows else [])

def _load_pack(full_seed):
    import numpy as np
    import pv_lib as pv

    base = pv.load_base(include_test=False)
    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy").astype(np.int64)
    manifest = json.loads((OUT / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    path = Path(manifest["partitions"][str(int(full_seed))]["path"])
    blob = np.load(path)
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
        [str(PY), "-u", str(CODE / "m5_run.py"), "worker", str(qpath)],
        cwd=str(CODE), stdout=handle, stderr=subprocess.STDOUT,
    )
    return {"proc": proc, "handle": handle, "t0": time.time(), "job": job}

def _archive_scene(dest, tag):
    for name in ("metrics.jsonl", "clients.jsonl", "update_diag.jsonl", "FAILED", "timing.json"):
        path = dest / name
        if path.exists():
            shutil.copy2(path, dest / f"residue_{tag}_{name}")
            path.unlink()

def _failure_line(dest):
    path = dest / "FAILED"
    if not path.exists():
        return ""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[-1] if lines else ""

def _run_jobs(jobs):
    pending = []
    for job in jobs:
        dest = Path(job["dest"])
        if (dest / "DONE").exists() or (dest / "STOP").exists():
            _POOL["done" if (dest / "DONE").exists() else "stop"] += 1
        else:
            pending.append(job)
    _POOL["pending"] = len(pending)
    _POOL["width"] = 3
    _write_status()
    active = []
    started = time.time()
    finished_rounds = 0
    paused = False
    pause_reason = ""
    restarts = {}
    mem_hits = 0
    headlines = []
    while pending or active:
        while pending and len(active) < int(_POOL["width"]) and not paused:
            active.append(_launch(pending.pop(0)))
            log(f"start {active[-1]['job']['run_id']}")
        _POOL["pending"] = len(pending) + len(active)
        if not active:
            break
        time.sleep(2)
        gpu = _gpu_query()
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
            job = item["job"]
            seconds = time.time() - item["t0"]
            log(f"exit {job['run_id']} rc={rc} seconds={seconds:.1f}")
            dest = Path(job["dest"])
            if rc == 0 and (dest / "DONE").exists():
                _POOL["done"] += 1
                finished_rounds += int(job["end"])
                elapsed = time.time() - started
                _POOL["rate"] = finished_rounds / elapsed if elapsed > 0 else None
            elif rc == 3 or (dest / "STOP").exists():
                _POOL["stop"] += 1
            else:
                _POOL["fail"] += 1
                headline = _failure_line(dest)
                oom = "out of memory" in (dest / "FAILED").read_text(encoding="utf-8").lower() if (dest / "FAILED").exists() else False
                mixup = (dest / "MIXUP").exists()
                if mixup or (headlines and headline and headline in headlines and job["run_id"] not in restarts):
                    paused = True
                    pause_reason = f"{job['run_id']} 与另一条任务出现同源异常或数据串用"
                    pending.clear()
                elif oom and restarts.get(job["run_id"], 0) < 1:
                    restarts[job["run_id"]] = 1
                    _archive_scene(dest, "oom1")
                    _POOL["width"] = max(1, int(_POOL["width"]) - 1)
                    _POOL["fail"] -= 1
                    pending.insert(0, job)
                    log(f"OOM 保留现场后降并发重试 {job['run_id']}，并发 {_POOL['width']}")
                else:
                    paused = True
                    pause_reason = f"{job['run_id']} 失败，且不能再重试"
                    pending.clear()
                if headline:
                    headlines.append(headline)
            _POOL["pending"] = len(pending) + len(still)
            _write_status()
        active = still
    return paused, pause_reason

def _compare_smoke():
    lines = ["# M5 smoke", "", f"时间：{now()}", ""]
    ok = True
    for run_id, (method, agg, gamma, seed) in SMOKE_ALLOW.items():
        if gamma not in OLD_GAMMAS:
            lines.append(f"- {run_id}：新档短跑，只要求自身完成，不与 M4 的其他倍率混比。")
            dest = OUT / "smoke" / run_id
            ok = ok and (dest / "DONE").exists()
            continue
        old = M4 / "dev" / dev_run_id(method, agg, gamma, seed)
        new = OUT / "smoke" / run_id
        old_metrics = {int(row["round"]): row for row in _json_rows(old / "metrics.jsonl")}
        new_metrics = {int(row["round"]): row for row in _json_rows(new / "metrics.jsonl")}
        probe_diffs = [abs(float(new_metrics[rnd]["probe_loss"]) - float(old_metrics[rnd]["probe_loss"])) for rnd in range(0, 21)]
        max_probe = max(probe_diffs)
        val_notes = []
        for rnd in (10, 20):
            diff = abs(float(new_metrics[rnd]["val_acc"]) - float(old_metrics[rnd]["val_acc"]))
            val_notes.append((rnd, diff))
            if diff > 1e-6:
                ok = False
        old_clients = [row for row in _json_rows(old / "clients.jsonl") if int(row["round"]) <= 20]
        new_clients = _json_rows(new / "clients.jsonl")
        same_clients = _client_key(old_clients) == _client_key(new_clients)
        if not same_clients:
            ok = False
        equal_probe = max_probe == 0.0
        explanation = "probe_loss 逐位一致。" if equal_probe else (
            f"probe_loss 最大绝对差 {max_probe:.3e}。两条轨迹使用同一公式和同一客户端序列；"
            "差异按浮点记录，不另造阈值。验证比例绝对差仍须不超过 1e-6。"
        )
        lines.append(
            f"- {run_id} 对照 M4 `{dev_run_id(method, agg, gamma, seed)}`："
            f"验证轮 10 差 {val_notes[0][1]:.3e}，轮 20 差 {val_notes[1][1]:.3e}，"
            f"客户端序列一致={same_clients}。{explanation}"
        )
    lines.append("")
    lines.append("通过。" if ok else "未通过，正式 32 条不启动。")
    (OUT / "SMOKE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not ok:
        raise RuntimeError("smoke did not match the M4 development logs")

def run_smoke():
    _check_identity()
    marker = OUT / "SMOKE_OK.json"
    manifest_sha = sha256(OUT / "CODE_MANIFEST.json")
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved.get("code_manifest_sha256") == manifest_sha:
            log("SMOKE_ALREADY_OK")
            return
        raise RuntimeError("smoke marker does not match the frozen manifest")
    jobs = []
    for run_id, (method, agg, gamma, seed) in SMOKE_ALLOW.items():
        jobs.append({
            "run_id": run_id,
            "method": method,
            "agg": agg,
            "gamma": gamma,
            "step": format(ETA[agg], "f"),
            "local_lr": "0.01",
            "full_seed": int(seed),
            "end": 20,
            "phase": "smoke",
            "record_diag": True,
            "model": "smallcnn",
            "dest": str(OUT / "smoke" / run_id),
        })
    _POOL["note"] = "smoke"
    _POOL["width"] = 1
    paused, reason = _run_jobs(jobs)
    if paused or any(not (Path(job["dest"]) / "DONE").exists() for job in jobs):
        raise RuntimeError(reason or "smoke job did not finish")
    _compare_smoke()
    marker.write_text(json.dumps({
        "written_at": now(),
        "code_manifest_sha256": manifest_sha,
        "runs": list(SMOKE_ALLOW),
        "rounds_each": 20,
    }, indent=2) + "\n", encoding="utf-8")
    log("SMOKE_OK rounds=80")
    _POOL["done"] = 0
    _POOL["stop"] = 0
    _POOL["fail"] = 0
    _POOL["note"] = ""

def start():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HEAD_FORBID_TEST"] = "1"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    _dump(OUT / "SCHEDULER.json", {"pid": os.getpid(), "started_at": now(), "command": "start"})
    if (OUT / "BLOCKED.md").exists() and not (OUT / "FREEZE_LOCK.json").exists():
        log("BLOCKED already written; not training")
        return
    payload = inventory()
    if payload is None:
        log("BLOCKED before training")
        return
    checks = run_cpu_checks(payload["client_stream_sha256"])
    write_freeze(payload, checks)
    log("CPU_CHECKS_OK")
    stop_event = threading.Event()
    thread = threading.Thread(target=_status_loop, args=(stop_event,), daemon=True)
    thread.start()
    try:
        run_smoke()
        _POOL["note"] = "dev"
        _POOL["width"] = 3
        paused, reason = _run_jobs(build_jobs())
        if paused:
            (OUT / "FAULT_REPORT.md").write_text(
                f"# M5 派发已暂停\n\n{now()}：{reason}\n现场保留在对应 run 目录。没有换种子，也没有改 gamma。\n",
                encoding="utf-8",
            )
            log(f"PAUSED {reason}")
        from m5_analyze import analyze
        analyze()
        log("ANALYZE_OK")
    finally:
        stop_event.set()
        _write_status()

def status():
    if not (OUT / "RUN_PLAN.json").exists():
        print(json.dumps({"dev": "NO_PLAN"}))
        return
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    counts = {"DONE": 0, "STOP": 0, "FAILED": 0, "PENDING": 0}
    for job in plan["jobs"]:
        dest = Path(job["dest"])
        if (dest / "DONE").exists():
            counts["DONE"] += 1
        elif (dest / "STOP").exists():
            counts["STOP"] += 1
        elif (dest / "FAILED").exists():
            counts["FAILED"] += 1
        else:
            counts["PENDING"] += 1
    print(json.dumps(counts), flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "checks":
        os.environ["HEAD_FORBID_TEST"] = "1"
        found = inventory()
        if found is None:
            raise SystemExit(2)
        result = run_cpu_checks(found["client_stream_sha256"])
        print("CPU_CHECKS_OK", json.dumps({"jobs": 32, "gpu": result["gpu"]["name"]}))
    elif cmd == "worker":
        worker(sys.argv[2])
    elif cmd == "start":
        start()
    elif cmd == "analyze":
        from m5_analyze import analyze
        analyze()
    elif cmd == "status":
        status()
    else:
        raise SystemExit(f"unknown command: {cmd}")
