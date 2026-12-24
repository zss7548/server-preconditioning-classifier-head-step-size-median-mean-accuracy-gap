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
OUT = PROJECT / "out" / "skew128"
PY = Path(sys.executable)
SPEC_SRC = Path(__file__).resolve().parent / "config.yaml"
TZ = timezone(timedelta(hours=8))
TRACKED = (
    "skew_run.py",
    "skew_train.py",
    "skew_partition.py",
    "skew_eval.py",
    "skew_analyze.py",
    "skew_recompute.py",
    "skew_legacy.py",
    "skew_report.py",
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
SEED_BLOCKS = (tuple(range(23101, 23109)), tuple(range(23201, 23209)), tuple(range(23301, 23309)))
ETA_KEY = {"0.00125": "00125", "0.0025": "00250"}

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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)

def rows_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def code_manifest():
    return {"written_at": now(), "files": {name: sha256_file(CODE / name) for name in TRACKED}}

def choose_seeds():
    lock = OUT / "FREEZE_LOCK.json"
    if lock.exists():
        frozen = json.loads(lock.read_text(encoding="utf-8"))
        return tuple(int(s) for s in frozen["seeds"]), "resume_lock"
    hits = []
    for root in (PROJECT / "out", Path(__file__).resolve().parent):
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if "skew128" in dirpath or "code_skew128" in dirpath:
                continue
            for name in dirnames + filenames:
                for seed in SEED_BLOCKS[0]:
                    if f"s{seed}" in name or name == str(seed) or name.startswith(f"seed_{seed}"):
                        hits.append(str(Path(dirpath) / name))
    if hits:
        raise RuntimeError(f"seed block 23101-23108 collided: {hits[:8]}")
    return SEED_BLOCKS[0], "23101-23108"

def build_jobs(seeds):
    from m7_keys import method_of
    from skew_partition import load_partition

    jobs = []
    for seed in seeds:
        for partition in ("S", "M"):
            _clients, path = load_partition(OUT, seed, partition)
            digest = json.loads((OUT / "splits" / f"seed_{seed}" / "summary.json").read_text(encoding="utf-8"))["meta"][partition]["digest"]
            for agg in ("umean", "cwmed"):
                for eta in ("0.00125", "0.0025"):
                    for method in ("L1", "Lt"):
                        spec = method_of(method)
                        run_id = f"s{seed}_{partition}_{agg}_e{ETA_KEY[eta]}_{method}"
                        jobs.append(
                            {
                                "run_id": run_id,
                                "phase": "formal",
                                "model": "smallcnn",
                                "method_key": method,
                                "server": spec["server"],
                                "gamma": spec["gamma"],
                                "freeze_mode": spec["freeze"],
                                "rho": spec["rho"],
                                "agg": agg,
                                "eta": eta,
                                "local_lr": "0.01",
                                "full_seed": int(seed),
                                "partition": partition,
                                "partition_path": str(path),
                                "partition_digest": digest,
                                "end": 500,
                                "start_round": 0,
                                "eval_test": False,
                                "dest": str(OUT / "confirm" / run_id),
                            }
                        )
    if len(jobs) != 16 * len(seeds):
        raise RuntimeError(f"job count {len(jobs)}")
    return jobs

def load_pack(job, include_test=False):
    import numpy as np
    import pv_lib as pv
    from skew_partition import load_partition

    if include_test:
        raise RuntimeError("training loader refuses the test split")
    os.environ["HEAD_FORBID_TEST"] = "1"
    os.environ.pop("M7_CONFIRM_TEST", None)
    base = pv.load_base(include_test=False)
    val_idx = np.load(PROJECT / "out" / "preview" / "splits" / "val_idx.npy").astype(np.int64)
    if job.get("partition_path") and job["phase"] != "formal":
        blob = np.load(job["partition_path"])
        clients = [blob[f"c{i}"] for i in range(100)]
    else:
        clients, _path = load_partition(OUT, job["full_seed"], job["partition"])
    pack = pv.preview_pack(base, val_idx, clients)
    if pack.test_loaded:
        raise RuntimeError("test split loaded")
    return pack

def worker(qpath):
    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HEAD_FORBID_TEST"] = "1"
    os.environ.pop("M7_CONFIRM_TEST", None)
    sys.path.insert(0, str(CODE))
    manifest_path = OUT / "CODE_MANIFEST.json"
    if manifest_path.exists() and (OUT / "FREEZE_LOCK.json").exists():
        frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, digest in frozen["files"].items():
            if sha256_file(CODE / name) != digest:
                raise SystemExit(f"hash mismatch {name}")
    from m7_train import M7Fault
    from skew_train import run_train
    from train import configure_runtime, get_device
    import pandas as pd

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
            with (dest / name).open("w", encoding="utf-8") as handle:
                for row in existing[key]:
                    handle.write(json.dumps(row) + "\n")

    cursors = {"metrics": 0, "clients": 0, "diag": 0, "trace": 0}

    def on_round(_rnd, _state, rows, clients, diags, traces):
        _append(dest / "metrics.jsonl", rows[cursors["metrics"] :])
        _append(dest / "clients.jsonl", clients[cursors["clients"] :])
        _append(dest / "update_diag.jsonl", diags[cursors["diag"] :])
        _append(dest / "freeze_trace.jsonl", traces[cursors["trace"] :])
        cursors.update(metrics=len(rows), clients=len(clients), diag=len(diags), trace=len(traces))
        dump(dest / "progress.json", {"round": int(_rnd), "updated_at": now()})

    try:
        configure_runtime()
        pack = load_pack(job, include_test=False)
        t0 = time.time()
        rows, clients, diags, traces = run_train(job, pack, get_device(), on_round=on_round, resume_path=resume)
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
        _verify_train(dest, job, rows, clients)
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
    with Path(path).open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

def _verify_train(dest, job, rows, clients):
    end = int(job["end"])
    if [int(row["round"]) for row in rows] != list(range(0, end + 1)):
        raise RuntimeError("metric rounds are incomplete")
    if any(row.get("test_acc") is not None for row in rows):
        raise RuntimeError("training wrote test accuracy")
    if len(clients) != end * 10:
        raise RuntimeError("client count")
    if job["phase"] == "formal":
        for rnd in list(range(310, 501, 10)) + [0, 500]:
            if not (Path(dest) / "eval_states" / f"round_{rnd:04d}.pt").exists():
                raise RuntimeError(f"missing eval state {rnd}")
        if not (Path(dest) / "checkpoints" / "round_0500.pt").exists():
            raise RuntimeError("missing final checkpoint")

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
        [str(PY), "-u", str(CODE / "skew_run.py"), "worker", str(qpath)],
        cwd=str(CODE),
        stdout=handle,
        stderr=subprocess.STDOUT,
    )
    return {"proc": proc, "handle": handle, "job": job, "t0": time.time()}

def run_one_blocking(job):
    item = launch(job)
    code = item["proc"].wait()
    item["handle"].close()
    return code

def disk_free_gb():
    usage = shutil.disk_usage(str(Path(__file__).resolve().parent))
    return usage.free / (1024 ** 3)

def write_status(active, done, failed, note, total_jobs):
    used, total, util = gpu()
    lines = [
        "# skew128 状态",
        "",
        f"- 更新时间：{now()}",
        f"- PID：{os.getpid()}",
        f"- 完成 {done}，失败 {failed}，在跑 {len(active)}，计划 {total_jobs}",
        f"- 在跑：{', '.join(item['job']['run_id'] for item in active) if active else '无'}",
        f"- 显存：{used} / {total} MiB，利用率 {util}%",
        f"- 剩余磁盘：{disk_free_gb():.1f} GB",
        f"- 说明：{note}",
        "",
    ]
    (OUT / "STATUS.md").write_text("\n".join(lines), encoding="utf-8")
    elapsed = []
    plan_path = OUT / "RUN_PLAN.json"
    if plan_path.exists():
        for job in json.loads(plan_path.read_text(encoding="utf-8"))["jobs"]:
            timing = Path(job["dest"]) / "timing.json"
            if timing.exists():
                elapsed.append(json.loads(timing.read_text(encoding="utf-8"))["seconds"])
    remain = total_jobs - done
    eta = "未知"
    if elapsed and remain > 0:
        mean = sum(elapsed) / len(elapsed)
        conc = max(1, len(active) or 1)
        eta = f"{remain * mean / conc / 60:.1f} 分钟"
    (OUT / "ETA.md").write_text(
        f"# ETA\n\n- 更新时间：{now()}\n- 已完成计时任务：{len(elapsed)}\n- 预计剩余：{eta}\n",
        encoding="utf-8",
    )

def cpu_checks():
    os.environ["HEAD_FORBID_TEST"] = "1"
    import torch
    from aggregators import coordinate_median, umean
    from m7_train import HEADS, apply_step, candidate_update
    from model import SmallCNN, flatten_params
    import gate_lib as gate
    import mechA_lib as mech
    import pv_lib as pv
    from server import initial_state
    from skew_analyze import formula_fixture

    small = SmallCNN()
    if sum(p.numel() for p in small.parameters()) != 268746:
        raise RuntimeError("SmallCNN parameter count")
    head = HEADS["smallcnn"]
    if sum(p.numel() for n, p in small.named_parameters() if n in head) != 1290:
        raise RuntimeError("head size")
    parts = [(cid, 10, torch.tensor([float(9 - cid)])) for cid in range(10)]
    if float(coordinate_median(parts)[0]) != 4.5:
        raise RuntimeError("median")
    if abs(float(umean(parts)[0]) - 4.5) > 1e-6:
        raise RuntimeError("umean")
    slices = gate.param_slices(small)
    theta = flatten_params(small).detach().clone()
    cfg = pv.make_cfg(0.0025, 4)
    state = initial_state(theta.clone(), cfg)
    state.v = torch.rand_like(theta) * 0.01
    state.t = 3
    g = torch.randn(theta.shape)
    m_hat, v_hat = mech.adam_beta1_zero(state, g.clone())
    base = candidate_update(m_hat, v_hat, 0.0025, state.eps, slices, "L", "1.00", 4, head)
    scaled = candidate_update(m_hat, v_hat, 0.0025, state.eps, slices, "L", "0.015625", 4, head)
    for pname, start, end in slices:
        if pname not in head and not torch.equal(base[start:end], scaled[start:end]):
            raise RuntimeError(f"non-head scaled {pname}")
        if pname in head:
            expect = (0.015625 * base[start:end].detach().to(dtype=torch.float64)).to(dtype=base.dtype)
            if not torch.equal(scaled[start:end], expect):
                raise RuntimeError(f"head scale {pname}")
    state_a = initial_state(theta.clone(), cfg)
    state_b = initial_state(theta.clone(), cfg)
    state_a.v = state.v.clone()
    state_b.v = state.v.clone()
    state_a.t = 3
    state_b.t = 3
    g2 = torch.randn(theta.shape)
    eff_a, _ = apply_step(state_a, g2, 0.0025, slices, "L", "1.00", 4, "normal", None, head)
    eff_b, _ = apply_step(state_b, g2, 0.0025, slices, "L", "0.015625", 4, "normal", None, head)
    if not torch.equal(state_a.v, state_b.v):
        raise RuntimeError("v changed with gamma")
    for pname, start, end in slices:
        if pname not in head and not torch.equal(eff_a[start:end], eff_b[start:end]):
            raise RuntimeError("non-head update changed")
        if pname in head:
            expect = (0.015625 * eff_a[start:end].detach().to(dtype=torch.float64)).to(dtype=eff_a.dtype)
            if not torch.equal(eff_b[start:end], expect):
                raise RuntimeError("head update ratio")
    fixture = formula_fixture()
    if not fixture["ok"]:
        raise RuntimeError(fixture)
    return {"median": 4.5, "params": 268746, "head": 1290, "fixture": fixture}

def _short_job(run_id, seed, partition, method, agg, eta, end, dest, partition_path=None):
    from m7_keys import method_of

    spec = method_of(method)
    job = {
        "run_id": run_id,
        "phase": "check",
        "model": "smallcnn",
        "method_key": method,
        "server": spec["server"],
        "gamma": spec["gamma"],
        "freeze_mode": spec["freeze"],
        "rho": spec["rho"],
        "agg": agg,
        "eta": eta,
        "local_lr": "0.01",
        "full_seed": int(seed),
        "partition": partition,
        "end": int(end),
        "start_round": 0,
        "eval_test": False,
        "dest": str(dest),
        "eval_rounds": [0, 10, 20] if end >= 20 else [0, end],
        "full_rounds": [0, end],
    }
    if partition_path:
        job["partition_path"] = str(partition_path)
    return job

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "FREEZE_LOCK.json").exists():
        return {"status": "already_locked", "seeds": json.loads((OUT / "FREEZE_LOCK.json").read_text(encoding="utf-8"))["seeds"]}
    seeds, seed_reason = choose_seeds()
    from skew_partition import check_reference, load_pool, save_seed_partitions

    pool = load_pool()
    part_checks = []
    for seed in seeds:
        meta = save_seed_partitions(OUT, pool, seed)
        part_checks.append(check_reference(meta))
    if seeds == SEED_BLOCKS[0] and not all(row.get("ok") for row in part_checks):
        dump(OUT / "PARTITION_CHECK.json", {"written_at": now(), "rows": part_checks})
        raise RuntimeError("partition reference mismatch")
    dump(OUT / "PARTITION_CHECK.json", {"written_at": now(), "seed_reason": seed_reason, "rows": part_checks})

    checks = cpu_checks()
    dump(OUT / "CPU_CHECKS.json", {"written_at": now(), **checks})

    from skew_partition import build_sm

    smoke_dir = OUT / "smoke_splits"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    split_s, split_m, _sizes, _moved = build_sm(pool["y_pool"], 7001)
    for name, clients in (("S", split_s), ("M", split_m)):
        np_path = smoke_dir / f"partition_7001_{name}.npz"
        import numpy as np

        np.savez(np_path, **{f"c{i}": clients[i] for i in range(100)})
    smoke_reports = []
    for name in ("S", "M"):
        job = _short_job(
            f"smoke_7001_{name}",
            7001,
            name,
            "Lt",
            "umean",
            "0.0025",
            20,
            OUT / "smoke" / f"smoke_7001_{name}",
            smoke_dir / f"partition_7001_{name}.npz",
        )
        job["phase"] = "smoke"
        if not (Path(job["dest"]) / "DONE").exists():
            code = run_one_blocking(job)
            if code != 0:
                raise RuntimeError(f"smoke failed {name}")
        metrics = rows_jsonl(Path(job["dest"]) / "metrics.jsonl")
        if any(row.get("test_acc") is not None for row in metrics):
            raise RuntimeError("smoke evaluated test")
        smoke_reports.append(job["run_id"])

    hist_part = PROJECT / "out" / "m7_overnight" / "splits" / "partition_10701.npz"
    replay_jobs = [
        _short_job("replay_10701_L1_umean", 10701, "S", "L1", "umean", "0.00125", 20, OUT / "replay" / "replay_10701_L1_umean", hist_part),
        _short_job("replay_10701_Lt_cwmed", 10701, "S", "Lt", "cwmed", "0.0025", 20, OUT / "replay" / "replay_10701_Lt_cwmed", hist_part),
    ]
    replay_report = []
    for job, old_id in zip(replay_jobs, ("a1_L1_umean_e0.00125_s10701", "a1_Lt_cwmed_e0.0025_s10701")):
        if not (Path(job["dest"]) / "DONE").exists():
            code = run_one_blocking(job)
            if code != 0:
                raise RuntimeError(f"replay failed {job['run_id']}")
        old = {int(row["round"]): row for row in rows_jsonl(PROJECT / "out" / "m7_overnight" / "confirm" / old_id / "metrics.jsonl")}
        new = {int(row["round"]): row for row in rows_jsonl(Path(job["dest"]) / "metrics.jsonl")}
        bad = []
        for rnd in (10, 20):
            if abs(float(new[rnd]["val_acc"]) - float(old[rnd]["val_acc"])) > 1e-6:
                bad.append(f"acc {rnd}")
            if abs(float(new[rnd]["val_loss"]) - float(old[rnd]["val_loss"])) > 1e-5:
                bad.append(f"loss {rnd}")
        old_clients = [
            (int(row["round"]), int(row["client_id"]), int(row["n_i"]), int(row["K_i"]))
            for row in rows_jsonl(PROJECT / "out" / "m7_overnight" / "confirm" / old_id / "clients.jsonl")
            if int(row["round"]) <= 20
        ]
        new_clients = [
            (int(row["round"]), int(row["client_id"]), int(row["n_i"]), int(row["K_i"]))
            for row in rows_jsonl(Path(job["dest"]) / "clients.jsonl")
        ]
        if old_clients != new_clients:
            bad.append("client sequence")
        replay_report.append({"run_id": job["run_id"], "ok": not bad, "bad": bad})
    dump(OUT / "REPLAY_CHECK.json", {"written_at": now(), "rows": replay_report})
    if not all(row["ok"] for row in replay_report):
        raise RuntimeError(f"replay mismatch {replay_report}")

    s_clients = rows_jsonl(OUT / "smoke" / "smoke_7001_S" / "clients.jsonl")
    m_clients = rows_jsonl(OUT / "smoke" / "smoke_7001_M" / "clients.jsonl")
    s_key = [(r["round"], r["client_id"], r["n_i"], r["K_i"]) for r in s_clients]
    m_key = [(r["round"], r["client_id"], r["n_i"], r["K_i"]) for r in m_clients]
    if s_key != m_key:
        raise RuntimeError("S/M smoke client steps differ")

    cont = _short_job("resume_cont", 7001, "S", "L1", "umean", "0.00125", 4, OUT / "precheck" / "resume_cont", smoke_dir / "partition_7001_S.npz")
    part = _short_job("resume_part", 7001, "S", "L1", "umean", "0.00125", 2, OUT / "precheck" / "resume_part", smoke_dir / "partition_7001_S.npz")
    for job in (cont, part):
        if not (Path(job["dest"]) / "DONE").exists():
            if run_one_blocking(job) != 0:
                raise RuntimeError(job["run_id"])
    cont_job = dict(part)
    cont_job["end"] = 4
    cont_job["start_round"] = 2
    cont_job["full_rounds"] = [0, 2, 4]
    cont_job["eval_rounds"] = [0, 2, 4]
    done_flag = Path(part["dest"]) / "DONE"
    if done_flag.exists():
        done_flag.unlink()
    qpath = OUT / "queue" / "resume_continue.json"
    qpath.parent.mkdir(parents=True, exist_ok=True)
    qpath.write_text(json.dumps(cont_job) + "\n", encoding="utf-8")
    proc = subprocess.run([str(PY), "-u", str(CODE / "skew_run.py"), "worker", str(qpath)], cwd=str(CODE))
    if proc.returncode != 0:
        raise RuntimeError("resume continue failed")
    import torch

    a = torch.load(OUT / "precheck" / "resume_cont" / "checkpoints" / "round_0004.pt", map_location="cpu", weights_only=False)
    b = torch.load(OUT / "precheck" / "resume_part" / "checkpoints" / "round_0004.pt", map_location="cpu", weights_only=False)
    if a["sha256"] != b["sha256"]:
        raise RuntimeError("resume digest differs from continuous run")

    from train import configure_runtime, get_device
    from skew_eval import load_model, _counts
    import pv_lib as pv
    import numpy as np

    configure_runtime()
    device = get_device()
    smoke_dest = OUT / "smoke" / "smoke_7001_S"
    blob = torch.load(smoke_dest / "eval_states" / "round_0020.pt", map_location="cpu", weights_only=False)
    model = load_model(blob, device, 7001)
    base = pv.load_base(include_test=False)
    val_idx = np.load(PROJECT / "out" / "preview" / "splits" / "val_idx.npy").astype(np.int64)
    clients_blob = np.load(smoke_dir / "partition_7001_S.npz")
    pack = pv.preview_pack(base, val_idx, [clients_blob[f"c{i}"] for i in range(100)])
    got = _counts(model, pack.x_val, pack.y_val)
    logged = {int(row["round"]): row for row in rows_jsonl(smoke_dest / "metrics.jsonl")}[20]
    if int(logged["val_correct"]) != got["correct"]:
        raise RuntimeError("offline val does not match online val")

    jobs = build_jobs(seeds)
    dump(OUT / "CODE_MANIFEST.json", code_manifest())
    dump(
        OUT / "DATA_MANIFEST.json",
        {
            "written_at": now(),
            "val_idx_sha256": pool["val_sha256"],
            "seeds": list(seeds),
            "partitions": {
                str(seed): json.loads((OUT / "splits" / f"seed_{seed}" / "summary.json").read_text(encoding="utf-8"))["meta"]
                for seed in seeds
            },
        },
    )
    dump(
        OUT / "FIXED_CONFIGS.json",
        {
            "written_at": now(),
            "python": str(PY),
            "seeds": list(seeds),
            "jobs": 128,
            "rounds": 500,
            "primary_window": list(range(410, 501, 10)),
            "primary_quantity": "Q",
            "practical_reference_pp": 0.50,
            "alpha": 0.05,
            "test": "two-sided one-sample t on 8 seed-level Q, df=7",
            "gamma": {"L1": "1.00", "Lt": "0.015625"},
            "eta": ["0.00125", "0.0025"],
        },
    )
    dump(OUT / "RUN_PLAN.json", {"written_at": now(), "jobs": jobs, "seeds": list(seeds)})
    (OUT / "PROTOCOL.md").write_text(
        "\n".join(
            [
                "# skew128 protocol",
                "",
                f"- locked_at: {now()}",
                f"- seeds: {list(seeds)} ({seed_reason})",
                "- 128 new 500-round SmallCNN runs. Partitions S and M. Aggregators umean and cwmed.",
                "- Formal training does not load the official test split.",
                "- Primary window: rounds 410,420,...,500 test accuracy mean.",
                "- Unique primary quantity: Q. Two-sided one-sample t test, df=7, alpha=0.05.",
                "- Practical writing reference: 0.50 pp. It is not the test threshold.",
                "- Spec original remains in temp. A copy is stored under audit at lock.",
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
                f"- {now()} historical test summaries were already known.",
                "- New seeds and partitions were fixed before any new accuracy was computed.",
                "- Smoke, replay, and formal training did not load the official test split.",
                "- Known historical directions used only as background: SmallCNN common-eta J and umean learning-rate reversal on seeds 10701-10708.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    audit = OUT / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    if SPEC_SRC.exists():
        shutil.copy2(SPEC_SRC, audit / "experiment_spec.md")
    dump(
        OUT / "FREEZE_LOCK.json",
        {
            "written_at": now(),
            "seeds": list(seeds),
            "seed_reason": seed_reason,
            "old_outputs_readonly": True,
            "new_code": str(CODE),
            "new_out": str(OUT),
            "spec_original": str(SPEC_SRC),
            "spec_original_left_in_temp": True,
            "code_manifest": sha256_file(OUT / "CODE_MANIFEST.json"),
            "primary": "Q",
        },
    )
    return {"status": "locked", "seeds": list(seeds), "replay": replay_report, "smoke": smoke_reports}

def supervisor():
    lock = OUT / "supervisor.lock"
    if lock.exists():
        old = lock.read_text(encoding="utf-8").strip()
        raise SystemExit(f"supervisor lock exists: {old}")
    if not (OUT / "FREEZE_LOCK.json").exists():
        raise SystemExit("freeze lock missing")
    lock.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    legacy_proc = None
    try:
        plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
        jobs = plan["jobs"]
        retries = {}
        active = []
        failed = 0
        limit = 3
        last_status = 0
        legacy_log = (OUT / "logs" / "legacy.log").open("a", encoding="utf-8")
        legacy_proc = subprocess.Popen(
            [str(PY), "-u", str(CODE / "skew_legacy.py")],
            cwd=str(CODE),
            stdout=legacy_log,
            stderr=subprocess.STDOUT,
        )
        log(f"supervisor start jobs={len(jobs)} limit={limit}")
        while True:
            still = []
            for item in active:
                code = item["proc"].poll()
                if code is None:
                    still.append(item)
                    continue
                item["handle"].close()
                dest = Path(item["job"]["dest"])
                run_id = item["job"]["run_id"]
                if code != 0 or not (dest / "DONE").exists():
                    if (dest / "STOP").exists():
                        failed += 1
                        log(f"stop {run_id}")
                    else:
                        retries[run_id] = retries.get(run_id, 0) + 1
                        if retries[run_id] <= 2:
                            failed_path = dest / "FAILED"
                            if failed_path.exists():
                                failed_path.rename(dest / f"FAILED_retry{retries[run_id]}")
                            log(f"retry {run_id} n={retries[run_id]}")
                            limit = max(1, limit - 1)
                        else:
                            failed += 1
                            log(f"fail {run_id} code={code}")
                else:
                    log(f"done {run_id}")
            active = still

            done = sum(1 for job in jobs if (Path(job["dest"]) / "DONE").exists())
            active_ids = {item["job"]["run_id"] for item in active}
            pending = []
            for job in jobs:
                dest = Path(job["dest"])
                if (dest / "DONE").exists() or (dest / "STOP").exists() or job["run_id"] in active_ids:
                    continue
                if (dest / "FAILED").exists() and retries.get(job["run_id"], 0) > 2:
                    continue
                pending.append(job)

            used, total, util = gpu()
            if total and used / total > 0.85:
                limit = max(1, min(limit, 2))
            elif done >= 3 and limit < 4 and total and used / total < 0.70:
                limit = 4

            launched = False
            while pending and len(active) < limit:
                job = pending.pop(0)
                active.append(launch(job))
                launched = True
                log(f"launch {job['run_id']}")

            if time.time() - last_status >= 300 or launched or not active:
                write_status(active, done, failed, "running", len(jobs))
                last_status = time.time()

            terminal = done + failed
            stopped = sum(1 for job in jobs if (Path(job["dest"]) / "STOP").exists())
            exhausted = sum(
                1
                for job in jobs
                if (Path(job["dest"]) / "FAILED").exists() and retries.get(job["run_id"], 0) > 2 and not (Path(job["dest"]) / "DONE").exists()
            )
            if not pending and not active:
                write_status(active, done, failed, "queue finished", len(jobs))
                log(f"supervisor finished done={done} failed={failed} stopped={stopped} exhausted={exhausted}")
                break
            time.sleep(5)
        if legacy_proc is not None:
            legacy_proc.wait(timeout=3600)
        legacy_log.close()
    finally:
        if lock.exists():
            lock.unlink()

def integrity_before_unlock():
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    bad = []
    for job in plan["jobs"]:
        dest = Path(job["dest"])
        if not (dest / "DONE").exists():
            bad.append(f"not done {job['run_id']}")
            continue
        metrics = rows_jsonl(dest / "metrics.jsonl")
        if any("test_acc" in row for row in metrics):
            bad.append(f"test field {job['run_id']}")
        if len(rows_jsonl(dest / "clients.jsonl")) != 5000:
            bad.append(f"clients {job['run_id']}")
    if bad:
        raise RuntimeError(bad[:12])
    return {"ok": True, "jobs": len(plan["jobs"])}

def unlock_and_eval():
    integrity_before_unlock()
    dump(OUT / "TEST_UNLOCK.json", {"written_at": now(), "reason": "all formal runs terminal and integrity checked"})
    from train import configure_runtime, get_device
    from skew_eval import eval_test_run, recompute_val

    configure_runtime()
    device = get_device()
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    val_reports = []
    for job in plan["jobs"]:
        report = recompute_val(job["dest"], device)
        val_reports.append(report)
        if not report["ok"]:
            raise RuntimeError(report)
        eval_test_run(job["dest"], device)
        log(f"tested {job['run_id']}")
    dump(OUT / "VAL_RECHECK.json", {"written_at": now(), "rows": [{"run_id": r["run_id"], "ok": r["ok"]} for r in val_reports]})
    return {"tested": len(plan["jobs"])}

def finish_analysis():
    from skew_analyze import analyze
    from skew_recompute import recompute
    from skew_report import write_report

    seeds = json.loads((OUT / "FREEZE_LOCK.json").read_text(encoding="utf-8"))["seeds"]
    analyze(seeds)
    recompute()
    write_report()
    return {"status": "reported"}

def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: skew_run.py prepare|supervisor|worker|unlock|analyze|all")
    cmd = sys.argv[1]
    if cmd == "prepare":
        print(json.dumps(prepare(), ensure_ascii=False, indent=2))
    elif cmd == "supervisor":
        supervisor()
    elif cmd == "worker":
        worker(sys.argv[2])
    elif cmd == "unlock":
        print(json.dumps(unlock_and_eval(), ensure_ascii=False, indent=2))
    elif cmd == "analyze":
        print(json.dumps(finish_analysis(), ensure_ascii=False, indent=2))
    elif cmd == "all":
        if not (OUT / "FREEZE_LOCK.json").exists():
            prepare()
        supervisor()
        plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
        done = sum(1 for job in plan["jobs"] if (Path(job["dest"]) / "DONE").exists())
        if done != 128:
            raise SystemExit(f"formal runs incomplete: {done}")
        unlock_and_eval()
        finish_analysis()
    else:
        raise SystemExit(cmd)

if __name__ == "__main__":
    main()
