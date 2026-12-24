from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "closeout"
PY = Path(sys.executable)
TZ = timezone(timedelta(hours=8))
TRACKED = (
    "closeout_run.py",
    "m7_train.py",
    "m7_keys.py",
    "pv_lib.py",
    "phaseE_lib.py",
    "mechA_lib.py",
    "model.py",
    "server.py",
    "aggregators.py",
    "train.py",
    "data.py",
    "derive.py",
    "gate_lib.py",
    "canon/aggregate.py",
    "config.yaml",
)
S_SEEDS = tuple(range(10701, 10709))
R_SEEDS = tuple(range(7401, 7411))
PRIMARY = tuple(range(410, 501, 10))

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def log(message):
    line = f"{now()} {message}"
    print(line, flush=True)
    path = OUT / "logs" / "supervisor.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)

def rows_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def partition_path(seed):
    seed = int(seed)
    if seed in (7001, 7002):
        return PROJECT / "out" / "preview" / "splits" / f"partition_{seed}.npz"
    if seed in S_SEEDS:
        return PROJECT / "out" / "m7_overnight" / "splits" / f"partition_{seed}.npz"
    if seed in R_SEEDS:
        return PROJECT / "out" / "B" / "splits" / f"partition_{seed}.npz"
    raise RuntimeError(f"no frozen partition for seed {seed}")

def load_pack(seed, include_test):
    import numpy as np
    import pv_lib as pv

    if include_test:
        if os.environ.get("M7_CONFIRM_TEST") != "1":
            raise RuntimeError("refusing to load the test split without the confirm lock")
        os.environ.pop("HEAD_FORBID_TEST", None)
    else:
        os.environ["HEAD_FORBID_TEST"] = "1"
    base = pv.load_base(include_test=include_test)
    val_idx = np.load(PROJECT / "out" / "preview" / "splits" / "val_idx.npy").astype(np.int64)
    part = partition_path(seed)
    if not part.exists():
        raise RuntimeError(f"missing partition {part}")
    blob = np.load(part)
    clients = [blob[f"c{i}"] for i in range(100)]
    pack = pv.preview_pack(base, val_idx, clients)
    if include_test and not pack.test_loaded:
        raise RuntimeError("test split missing")
    if not include_test and pack.test_loaded:
        raise RuntimeError("test split loaded")
    return pack

def build_jobs():
    jobs = []
    for seed in S_SEEDS:
        jobs.append(_job("S1", "Lt", "umean", "0.0025", seed, "smallcnn", "0.01"))
        jobs.append(_job("S2", "Lt", "cwmed", "0.00125", seed, "smallcnn", "0.01"))
    for seed in R_SEEDS:
        for agg in ("umean", "cwmed"):
            jobs.append(_job("R1", "Lt", agg, "0.005", seed, "rn8gn", "0.2"))
            jobs.append(_job("R2", "Ht", agg, "0.005", seed, "rn8gn", "0.2"))
    if len(jobs) != 56:
        raise RuntimeError(f"expected 56 jobs, got {len(jobs)}")
    return jobs

def _job(group, method, agg, eta, seed, model, local_lr, phase="confirm", end=500, eval_test=None, dest_kind=None):
    from m7_keys import method_of

    spec = method_of(method)
    run_id = f"{group.lower()}_{method}_{agg}_e{eta}_s{seed}"
    kind = dest_kind or ("confirm" if phase == "confirm" else phase)
    if kind != "confirm":
        run_id = f"{kind}_{run_id}"
    dest_root = OUT / kind
    job = {
        "run_id": run_id,
        "group": group,
        "phase": phase,
        "model": model,
        "method_key": method,
        "server": spec["server"],
        "gamma": spec["gamma"],
        "freeze_mode": spec["freeze"],
        "rho": spec["rho"],
        "agg": agg,
        "eta": eta,
        "local_lr": local_lr,
        "full_seed": int(seed),
        "end": int(end),
        "start_round": 0,
        "record_diag": True,
        "snap_rounds": [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500] if end == 500 else [0, int(end)],
        "eval_test": bool(phase == "confirm" if eval_test is None else eval_test),
        "dest": str(dest_root / run_id),
    }
    return job

def replay_jobs():
    jobs = []
    for method, agg, eta in (
        ("L1", "umean", "0.00125"),
        ("L1", "cwmed", "0.0025"),
        ("Lt", "umean", "0.00125"),
        ("Lt", "cwmed", "0.0025"),
    ):
        jobs.append(_job("replayS", method, agg, eta, 10701, "smallcnn", "0.01", phase="check", end=20, eval_test=False, dest_kind="replay"))
    for method, agg in (("L1", "umean"), ("L1", "cwmed"), ("H1", "umean"), ("H1", "cwmed")):
        jobs.append(_job("replayR", method, agg, "0.005", 7401, "rn8gn", "0.2", phase="check", end=20, eval_test=False, dest_kind="replay"))
    return jobs

def smoke_job():
    return _job("smoke", "Lt", "umean", "0.0025", 7001, "smallcnn", "0.01", phase="smoke", end=20, eval_test=False, dest_kind="smoke")

def code_manifest():
    files = {name: sha256_file(CODE / name) for name in TRACKED}
    return {"written_at": now(), "files": files}

def cpu_checks():
    os.environ["HEAD_FORBID_TEST"] = "1"
    import torch
    from aggregators import coordinate_median
    from m7_train import HEADS, candidate_update
    from model import RN8GN, SmallCNN, flatten_params
    import gate_lib as gate
    import mechA_lib as mech
    import pv_lib as pv
    from server import initial_state

    small = SmallCNN()
    rn = RN8GN()
    if sum(p.numel() for p in small.parameters()) != 268746:
        raise RuntimeError("SmallCNN parameter count")
    if sum(p.numel() for p in rn.parameters()) != 78042:
        raise RuntimeError("RN8GN parameter count")
    head_s = sum(p.numel() for n, p in small.named_parameters() if n in HEADS["smallcnn"])
    head_r = sum(p.numel() for n, p in rn.named_parameters() if n in HEADS["rn8gn"])
    if head_s != 1290 or head_r != 650:
        raise RuntimeError(f"head sizes {head_s} {head_r}")
    parts = [(cid, 10, torch.tensor([float(9 - cid)])) for cid in range(10)]
    if float(coordinate_median(parts)[0]) != 4.5:
        raise RuntimeError("median")

    report = {"median": 4.5, "models": {}}
    for name, net, eta in (("smallcnn", small, 0.0025), ("rn8gn", rn, 0.005)):
        slices = gate.param_slices(net)
        head = HEADS[name]
        theta = flatten_params(net).detach().clone()
        cfg = pv.make_cfg(float(eta), 4)
        state = initial_state(theta.clone(), cfg)
        state.v = torch.rand_like(theta) * 0.01
        state.t = 3
        g = torch.randn(theta.shape)
        m_hat, v_hat = mech.adam_beta1_zero(state, g.clone())
        for method in ("L", "H"):
            base = candidate_update(m_hat, v_hat, eta, state.eps, slices, method, "1.00", 4, head)
            scaled = candidate_update(m_hat, v_hat, eta, state.eps, slices, method, "0.015625", 4, head)
            for pname, start, end in slices:
                if pname not in head and not torch.equal(base[start:end], scaled[start:end]):
                    raise RuntimeError(f"non-head scaled {name} {method} {pname}")
                if pname in head:
                    expect = (0.015625 * base[start:end].detach().to(dtype=torch.float64)).to(dtype=base.dtype)
                    if not torch.equal(scaled[start:end], expect):
                        raise RuntimeError(f"head scale {name} {method} {pname}")
        report["models"][name] = {"params": int(theta.numel()), "head": int(head_s if name == "smallcnn" else head_r)}
    return report

def historical_curve(job):
    import pandas as pd

    seed = int(job["full_seed"])
    agg = job["agg"]
    method = job["method_key"]
    if job["model"] == "smallcnn":
        run_id = f"a1_{method}_{agg}_e{job['eta']}_s{seed}"
        metrics = PROJECT / "out" / "m7_overnight" / "confirm" / run_id / "metrics.jsonl"
        clients = PROJECT / "out" / "m7_overnight" / "confirm" / run_id / "clients.jsonl"
        curve = {int(row["round"]): row for row in rows_jsonl(metrics)}
        client_rows = rows_jsonl(clients)
        return curve, client_rows, str(metrics)
    if method == "L1":
        dest = PROJECT / "out" / "B" / "confirm" / f"L_{agg}_0.005_s{seed}"
    elif method == "H1":
        dest = PROJECT / "out" / "head_next" / "main" / f"H_head_rn_{agg}_0.005_s{seed}"
    else:
        raise RuntimeError(method)
    metrics = pd.read_parquet(dest / "metrics.parquet")
    clients = pd.read_parquet(dest / "clients.parquet")
    curve = {int(row.round): {"val_acc": None if row.val_acc != row.val_acc else float(row.val_acc), "val_loss": None if row.val_loss != row.val_loss else float(row.val_loss)} for row in metrics.itertuples(index=False)}
    client_rows = [{"round": int(row.round), "client_id": int(row.client_id), "n_i": int(row.n_i), "K_i": int(row.K_i)} for row in clients.itertuples(index=False)]
    return curve, client_rows, str(dest)

def compare_replay(job):
    dest = Path(job["dest"])
    curve, old_clients, source = historical_curve(job)
    new = {int(row["round"]): row for row in rows_jsonl(dest / "metrics.jsonl")}
    bad = []
    for rnd in (10, 20):
        if curve[rnd]["val_acc"] is None or new[rnd]["val_acc"] is None:
            bad.append(f"missing val {rnd}")
            continue
        if abs(float(new[rnd]["val_acc"]) - float(curve[rnd]["val_acc"])) > 1e-6:
            bad.append(f"acc {rnd}: new={new[rnd]['val_acc']} old={curve[rnd]['val_acc']}")
        if abs(float(new[rnd]["val_loss"]) - float(curve[rnd]["val_loss"])) > 1e-5:
            bad.append(f"loss {rnd}: new={new[rnd]['val_loss']} old={curve[rnd]['val_loss']}")
    new_key = [(int(r["round"]), int(r["client_id"]), int(r["n_i"]), int(r["K_i"])) for r in rows_jsonl(dest / "clients.jsonl")]
    old_key = [(int(r["round"]), int(r["client_id"]), int(r["n_i"]), int(r["K_i"])) for r in old_clients if int(r["round"]) <= 20]
    if new_key != old_key:
        bad.append("client sequence")
    return {"run_id": job["run_id"], "source": source, "ok": not bad, "bad": bad}

def worker(qpath):
    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    want_test = job["phase"] == "confirm" or bool(job.get("eval_test"))
    if want_test:
        os.environ["M7_CONFIRM_TEST"] = "1"
        os.environ.pop("HEAD_FORBID_TEST", None)
    else:
        os.environ["HEAD_FORBID_TEST"] = "1"
        os.environ.pop("M7_CONFIRM_TEST", None)
    sys.path.insert(0, str(CODE))
    from m7_train import M7Fault, run_m7
    from train import configure_runtime, get_device
    import pandas as pd

    frozen = json.loads((OUT / "CODE_MANIFEST.json").read_text(encoding="utf-8"))
    for name, digest in frozen["files"].items():
        if sha256_file(CODE / name) != digest:
            raise SystemExit(f"hash mismatch {name}")
    dest = Path(job["dest"])
    if (dest / "DONE").exists() or (dest / "STOP").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "spec.json").write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")

    resume = None
    start_round = 0
    ckpt_dir = dest / "checkpoints"
    if ckpt_dir.exists():
        ckpts = sorted(ckpt_dir.glob("round_*.pt"))
        if ckpts:
            resume = str(ckpts[-1])
            start_round = int(ckpts[-1].stem.split("_")[1])
            job = dict(job)
            job["start_round"] = start_round
    if resume is None:
        for name in ("metrics.jsonl", "clients.jsonl", "update_diag.jsonl", "freeze_trace.jsonl"):
            path = dest / name
            if path.exists():
                path.unlink()

    existing = {
        "metrics": rows_jsonl(dest / "metrics.jsonl"),
        "clients": rows_jsonl(dest / "clients.jsonl"),
        "diag": rows_jsonl(dest / "update_diag.jsonl"),
        "trace": rows_jsonl(dest / "freeze_trace.jsonl"),
    }
    if resume is not None:
        existing["metrics"] = [row for row in existing["metrics"] if int(row["round"]) <= start_round]
        existing["clients"] = [row for row in existing["clients"] if int(row["round"]) <= start_round]
        existing["diag"] = [row for row in existing["diag"] if int(row["round"]) <= start_round]
        existing["trace"] = [row for row in existing["trace"] if int(row["round"]) <= start_round]
        for name, key in (
            ("metrics.jsonl", "metrics"),
            ("clients.jsonl", "clients"),
            ("update_diag.jsonl", "diag"),
            ("freeze_trace.jsonl", "trace"),
        ):
            path = dest / name
            with path.open("w", encoding="utf-8") as handle:
                for row in existing[key]:
                    handle.write(json.dumps(row) + "\n")

    cursors = {key: len(val) for key, val in existing.items()}

    def on_round(_rnd, _state, rows, clients, diags, traces):
        _append(dest / "metrics.jsonl", rows[cursors["metrics"] :])
        _append(dest / "clients.jsonl", clients[cursors["clients"] :])
        _append(dest / "update_diag.jsonl", diags[cursors["diag"] :])
        _append(dest / "freeze_trace.jsonl", traces[cursors["trace"] :])
        cursors.update(metrics=len(rows), clients=len(clients), diag=len(diags), trace=len(traces))
        dump(dest / "progress.json", {"round": int(_rnd), "updated_at": now()})

    if resume is not None:
        cursors = {"metrics": 0, "clients": 0, "diag": 0, "trace": 0}

    try:
        configure_runtime()
        pack = load_pack(int(job["full_seed"]), want_test)
        t0 = time.time()
        rows, clients, diags, traces = run_m7(job, pack, get_device(), on_round=on_round, resume_path=resume)
        if resume is not None:
            rows = existing["metrics"] + rows
            clients = existing["clients"] + clients
            diags = existing["diag"] + diags
            traces = existing["trace"] + traces
        pd.DataFrame(rows).to_parquet(dest / "metrics.parquet", index=False)
        pd.DataFrame(clients).to_parquet(dest / "clients.parquet", index=False)
        pd.DataFrame(diags).to_parquet(dest / "update_diag.parquet", index=False)
        pd.DataFrame(traces).to_parquet(dest / "freeze_trace.parquet", index=False)
        (dest / "timing.json").write_text(json.dumps({"seconds": time.time() - t0}) + "\n", encoding="utf-8")
        _verify(dest, job, rows, clients)
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except M7Fault as exc:
        (dest / "STOP").write_text(f"round={exc.round_idx} stage={exc.stage} detail={exc.detail}\n", encoding="utf-8")
        print(f"STOP {job['run_id']}", flush=True)
        raise SystemExit(3)
    except Exception:
        (dest / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()
        raise SystemExit(1)

def _append(path, rows):
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

def _verify(dest, job, rows, clients):
    start = int(job.get("start_round") or 0)
    end = int(job["end"])
    expected = list(range(0, end + 1))
    if [int(row["round"]) for row in rows] != expected:
        raise RuntimeError("metric rounds are incomplete")
    if job["phase"] == "confirm":
        if len(clients) != end * 10:
            raise RuntimeError("client count")
        have = {int(row["round"]) for row in rows if row.get("test_acc") is not None}
        need = set(range(10, end + 1, 10))
        if not need.issubset(have):
            raise RuntimeError("missing test evaluation")

def gpu():
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return 0, 0, 0
    used, total, util = [int(float(part.strip())) for part in proc.stdout.splitlines()[0].split(",")]
    return used, total, util

def launch(job):
    qpath = OUT / "queue" / f"{job['run_id']}.json"
    qpath.parent.mkdir(parents=True, exist_ok=True)
    qpath.write_text(json.dumps(job) + "\n", encoding="utf-8")
    log_path = OUT / "logs" / f"{job['run_id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [str(PY), "-u", str(CODE / "closeout_run.py"), "worker", str(qpath)],
        cwd=str(CODE),
        stdout=handle,
        stderr=subprocess.STDOUT,
    )
    return {"proc": proc, "handle": handle, "job": job, "t0": time.time()}

def write_status(active, done, failed, note):
    used, total, util = gpu()
    lines = [
        "# closeout 状态",
        "",
        f"- 更新时间：{now()}",
        f"- PID：{os.getpid()}",
        f"- 完成 {done}，失败 {failed}，在跑 {len(active)}",
        f"- 在跑：{', '.join(item['job']['run_id'] for item in active) if active else '无'}",
        f"- 显存：{used} / {total} MiB，利用率 {util}%",
        f"- 说明：{note}",
        "",
    ]
    (OUT / "STATUS.md").write_text("\n".join(lines), encoding="utf-8")
    elapsed = []
    for job in build_jobs():
        timing = Path(job["dest"]) / "timing.json"
        if timing.exists():
            elapsed.append(json.loads(timing.read_text(encoding="utf-8"))["seconds"])
    remain = 56 - done
    eta = "未知"
    if elapsed and remain > 0:
        mean = sum(elapsed) / len(elapsed)
        conc = max(1, len(active) or 1)
        eta = f"{remain * mean / conc / 60:.1f} 分钟"
    (OUT / "ETA.md").write_text(f"# ETA\n\n- 更新时间：{now()}\n- 已完成计时任务：{len(elapsed)}\n- 预计剩余：{eta}\n", encoding="utf-8")

def run_one_blocking(job):
    item = launch(job)
    code = item["proc"].wait()
    item["handle"].close()
    return code

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / "CODE_MANIFEST.json", code_manifest())
    checks = cpu_checks()
    dump(OUT / "CPU_CHECKS.json", {"written_at": now(), **checks})

    smoke = smoke_job()
    if not (Path(smoke["dest"]) / "DONE").exists():
        code = run_one_blocking(smoke)
        if code != 0 or not (Path(smoke["dest"]) / "DONE").exists():
            raise RuntimeError("smoke failed")
    smoke_metrics = rows_jsonl(Path(smoke["dest"]) / "metrics.jsonl")
    if [int(row["round"]) for row in smoke_metrics] != list(range(0, 21)):
        raise RuntimeError("smoke rounds")
    if any(row.get("test_acc") is not None for row in smoke_metrics):
        raise RuntimeError("smoke evaluated test")

    replay_report = []
    for job in replay_jobs():
        if not (Path(job["dest"]) / "DONE").exists():
            code = run_one_blocking(job)
            if code != 0:
                replay_report.append({"run_id": job["run_id"], "ok": False, "bad": [f"exit {code}"]})
                continue
        replay_report.append(compare_replay(job))
    dump(OUT / "REPLAY_CHECK.json", {"written_at": now(), "rows": replay_report})
    s_ok = all(row["ok"] for row in replay_report if row["run_id"].endswith("s10701"))
    r_ok = all(row["ok"] for row in replay_report if row["run_id"].endswith("s7401"))
    blocked = []
    if not s_ok:
        blocked.append("S")
        (OUT / "BLOCKED.md").write_text("SmallCNN historical replay did not match. S queue isolated.\n", encoding="utf-8")
    if not r_ok:
        blocked.append("R")
        text = (OUT / "BLOCKED.md").read_text(encoding="utf-8") if (OUT / "BLOCKED.md").exists() else ""
        (OUT / "BLOCKED.md").write_text(text + "RN historical replay did not match. R queue isolated.\n", encoding="utf-8")

    jobs = build_jobs()
    reuse = []
    for job in jobs:
        reuse.append(
            {
                "run_id": job["run_id"],
                "group": job["group"],
                "model": job["model"],
                "method_key": job["method_key"],
                "agg": job["agg"],
                "eta": job["eta"],
                "gamma": job["gamma"],
                "full_seed": job["full_seed"],
                "status": "new",
                "source": "",
            }
        )
    import csv

    with (OUT / "REUSE_MAP.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reuse[0].keys()))
        writer.writeheader()
        writer.writerows(reuse)

    data = {
        "written_at": now(),
        "val_idx_sha256": sha256_file(PROJECT / "out" / "preview" / "splits" / "val_idx.npy"),
        "partitions": {},
        "cifar_batch1_sha256": sha256_file(PROJECT / "data" / "cifar-10-batches-py" / "data_batch_1"),
    }
    for seed in (7001,) + S_SEEDS + R_SEEDS:
        path = partition_path(seed)
        data["partitions"][str(seed)] = {"path": str(path), "sha256": sha256_file(path)}
    dump(OUT / "DATA_MANIFEST.json", data)

    fixed = {
        "written_at": now(),
        "python": str(PY),
        "jobs": 56,
        "gamma_small": "0.015625",
        "local_lr": {"smallcnn": "0.01", "rn8gn": "0.2"},
        "primary_window": list(PRIMARY),
        "holm_family": ["P1", "P2", "P3"],
        "blocked": blocked,
    }
    dump(OUT / "FIXED_CONFIGS.json", fixed)
    dump(OUT / "RUN_PLAN.json", {"written_at": now(), "jobs": jobs, "blocked": blocked})
    dump(
        OUT / "FREEZE_LOCK.json",
        {
            "written_at": now(),
            "old_outputs_readonly": True,
            "new_code": str(CODE),
            "new_out": str(OUT),
            "code_manifest": sha256_file(OUT / "CODE_MANIFEST.json"),
        },
    )
    (OUT / "PROTOCOL.md").write_text(
        "\n".join(
            [
                "# closeout protocol",
                "",
                f"- locked_at: {now()}",
                "- 56 new 500-round runs: S1/S2 SmallCNN Lt, R1 RN Lt, R2 RN Ht.",
                "- Historical cells are reused read-only from M7, B, and head_next.",
                "- M7 group F listed the swapped SmallCNN Lt cells but never ran them.",
                "- Primary window: rounds 410,420,...,500 test accuracy.",
                "- New tests: Holm-3 on P1/P2/P3. This family is new and is not written back into M7.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (OUT / "EXPOSURE_LOG.md").write_text(
        "\n".join(
            [
                "# Exposure log",
                "",
                f"- {now()} historical M7/B/head_next test summaries were already known before this extension.",
                "- New analysis is a pre-fixed paired extension, not a new confirmatory discovery on unseen data.",
                "- Smoke and replay did not load the official test split.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {"blocked": blocked, "replay": replay_report, "smoke": "ok"}

def supervisor():
    lock = OUT / "supervisor.lock"
    if lock.exists():
        old = lock.read_text(encoding="utf-8").strip()
        raise SystemExit(f"supervisor lock exists: {old}")
    lock.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    try:
        plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
        blocked = set(plan.get("blocked") or [])
        jobs = []
        for job in plan["jobs"]:
            if job["group"] in ("S1", "S2") and "S" in blocked:
                continue
            if job["group"] in ("R1", "R2") and "R" in blocked:
                continue
            jobs.append(job)
        active = []
        failed = 0
        s_limit = 3
        r_limit = 1
        last_status = 0
        log(f"supervisor start jobs={len(jobs)} blocked={sorted(blocked)}")
        while True:
            still = []
            for item in active:
                code = item["proc"].poll()
                if code is None:
                    still.append(item)
                    continue
                item["handle"].close()
                dest = Path(item["job"]["dest"])
                if code != 0 or not (dest / "DONE").exists():
                    failed += 1
                    log(f"fail {item['job']['run_id']} code={code}")
                else:
                    log(f"done {item['job']['run_id']}")
            active = still

            done = sum(1 for job in jobs if (Path(job["dest"]) / "DONE").exists())
            pending = [
                job
                for job in jobs
                if not (Path(job["dest"]) / "DONE").exists()
                and not (Path(job["dest"]) / "STOP").exists()
                and not (Path(job["dest"]) / "FAILED").exists()
                and job["run_id"] not in {item["job"]["run_id"] for item in active}
            ]
            s_pending = [job for job in pending if job["group"] in ("S1", "S2")]
            r_pending = [job for job in pending if job["group"] in ("R1", "R2")]
            s_active = sum(1 for item in active if item["job"]["group"] in ("S1", "S2"))
            r_active = sum(1 for item in active if item["job"]["group"] in ("R1", "R2"))
            used, total, _util = gpu()
            if total and used / total > 0.85:
                r_limit = 1
                s_limit = min(s_limit, 2)
            elif r_limit < 2 and done >= 3:
                r_limit = 2

            launched = False
            while s_pending and s_active < s_limit:
                job = s_pending.pop(0)
                active.append(launch(job))
                s_active += 1
                launched = True
                log(f"launch {job['run_id']}")
            s_unfinished = any(
                job["group"] in ("S1", "S2") and not (Path(job["dest"]) / "DONE").exists() for job in jobs
            )
            if (not s_unfinished) or s_active > 0 or "S" in blocked:
                while r_pending and r_active < r_limit and (s_active + r_active) < 4:
                    job = r_pending.pop(0)
                    active.append(launch(job))
                    r_active += 1
                    launched = True
                    log(f"launch {job['run_id']}")

            if time.time() - last_status >= 300 or launched or not active:
                write_status(active, done, failed, "running")
                last_status = time.time()

            if not pending and not active:
                write_status(active, done, failed, "queue finished")
                log(f"supervisor finished done={done} failed={failed}")
                break
            time.sleep(5)
    finally:
        if lock.exists():
            lock.unlink()

def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: closeout_run.py prepare|supervisor|worker <queue.json>")
    cmd = sys.argv[1]
    if cmd == "prepare":
        print(json.dumps(prepare(), ensure_ascii=False, indent=2))
    elif cmd == "supervisor":
        supervisor()
    elif cmd == "worker":
        worker(sys.argv[2])
    else:
        raise SystemExit(cmd)

if __name__ == "__main__":
    main()
