import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "head_r"
PREVIEW = PROJECT / "out" / "preview"
CLS = PROJECT / "out" / "cls"
B_OUT = PROJECT / "out" / "B"
A_OUT = PROJECT / "out" / "mechA"
NEXT = PROJECT / "out" / "head_next"
F_OUT = PROJECT / "out" / "head_f"
TZ = timezone(timedelta(hours=8))
TRAIN_FILES = (
    "r_run.py", "mechA_lib.py", "model.py", "phaseE_lib.py", "pv_lib.py", "data.py",
    "train.py", "server.py", "aggregators.py", "derive.py", "gate_lib.py",
)
WINDOW = list(range(410, 501, 10))
SERVER = "R_nonhead_coord"

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def verify_code(manifest, root=CODE):
    files = manifest["files"] if isinstance(manifest, dict) and "files" in manifest else manifest
    for rel, expected in files.items():
        got = sha256(Path(root) / rel)
        if got != expected:
            raise SystemExit(f"hash mismatch {rel}")

def verify_data(manifest):
    files = manifest["files"] if isinstance(manifest, dict) and "files" in manifest else manifest
    for key, item in files.items():
        path = Path(item["path"])
        if not path.exists() or sha256(path) != item["sha256"]:
            raise SystemExit(f"hash mismatch {key}")

def verify_lock():
    lock = json.loads((OUT / "FREEZE_LOCK.json").read_text(encoding="utf-8"))
    for rel, expected in lock["texts"].items():
        if sha256(OUT / rel) != expected:
            raise SystemExit(f"hash mismatch {rel}")
    verify_data(json.loads((OUT / "DATA_MANIFEST.json").read_text(encoding="utf-8")))

def step_token(value):
    return format(float(value), ".10g")

def make_job(agg, step, seed, phase):
    token = step_token(step)
    folder = "tune" if phase == "tune" else "main"
    return {
        "run_id": f"{folder}_{SERVER}_smallcnn_{agg}_{token}_s{seed}",
        "server": SERVER,
        "model": "smallcnn",
        "agg": agg,
        "step": float(step),
        "step_token": token,
        "local_lr": 0.01,
        "full_seed": int(seed),
        "end": 500,
        "phase": phase,
        "record_diag": phase == "confirm",
        "dest": str(OUT / folder / f"{SERVER}_{agg}_{token}_s{seed}"),
    }

def planned_jobs():
    jobs = []
    for seed in (7501,):
        for agg, step in (("umean", 0.00125), ("cwmed", 0.0025)):
            jobs.append(make_job(agg, step, seed, "confirm"))
    for seed in range(7502, 7509):
        for agg, step in (("umean", 0.00125), ("cwmed", 0.0025)):
            jobs.append(make_job(agg, step, seed, "confirm"))
    for agg, grid in (("umean", (0.000625, 0.00125, 0.0025)), ("cwmed", (0.00125, 0.0025, 0.005))):
        for step in grid:
            for seed in (7001, 7002):
                jobs.append(make_job(agg, step, seed, "tune"))
    return jobs

def dormant_extensions():
    return [
        {"agg": "umean", "step": 0.0003125, "when": "chosen == 0.000625"},
        {"agg": "umean", "step": 0.005, "when": "chosen == 0.0025"},
        {"agg": "cwmed", "step": 0.000625, "when": "chosen == 0.00125"},
        {"agg": "cwmed", "step": 0.01, "when": "chosen == 0.005"},
    ]

def _event(kind, payload):
    path = OUT / "events.jsonl"
    row = {"time": now(), "kind": kind}
    row.update(payload)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

def _gpu_mem():
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    total, used = [int(part.strip()) for part in proc.stdout.strip().split(",")]
    return total, used

def _python_gpu_pids():
    myself = str(os.getpid())
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    found = []
    for line in proc.stdout.splitlines():
        if "python" not in line.lower():
            continue
        pid = line.split(",")[0].strip()
        if pid == myself:
            continue
        found.append(pid)
    return found

def _partition_path(full_seed):
    for folder in (CLS / "splits", B_OUT / "splits", PREVIEW / "splits", A_OUT / "splits", NEXT / "splits"):
        path = folder / f"partition_{int(full_seed)}.npz"
        if path.exists():
            return path
    raise RuntimeError(f"missing partition {full_seed}")

def load_pack(full_seed, include_test):
    sys.path.insert(0, str(CODE))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import numpy as np
    import pv_lib as pv
    base = pv.load_base(include_test=include_test)
    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy")
    blob = np.load(_partition_path(full_seed))
    clients = [blob[f"c{i}"] for i in range(100)]
    return pv.preview_pack(base, val_idx, clients)

def worker(qpath):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(CODE))
    manifest = json.loads((OUT / "CODE_MANIFEST.json").read_text(encoding="utf-8"))
    verify_code(manifest)
    verify_lock()
    import pandas as pd
    import mechA_lib as mech
    from train import configure_runtime, get_device
    if Path(mech.__file__).resolve().parent != CODE:
        raise SystemExit(f"import escaped the snapshot: {mech.__file__}")
    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    if job["server"] != SERVER:
        raise SystemExit(f"refusing server {job['server']}")
    dest = Path(job["dest"])
    if (dest / "DONE").exists() or (dest / "STOP").exists() or (dest / "FAILED").exists():
        print(f"keep {job['run_id']}", flush=True)
        return
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"partial directory left in place: {dest}")
    used = _partition_path(job["full_seed"])
    data_manifest = json.loads((OUT / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    expected = data_manifest["files"][f"partition_{int(job['full_seed'])}"]
    if str(Path(expected["path"]).resolve()) != str(used.resolve()) or sha256(used) != expected["sha256"]:
        raise SystemExit("partition hash mismatch")
    dest.mkdir(parents=True)
    job = dict(job)
    job["start_time"] = now()
    job["progress_path"] = str(dest / "progress.json")
    job["snapshot_dir"] = str(dest / "snapshots")
    if job["phase"] == "tune":
        os.environ["HEAD_FORBID_TEST"] = "1"
    else:
        os.environ.pop("HEAD_FORBID_TEST", None)
    (dest / "spec.json").write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (dest / "hash_check.json").write_text(json.dumps({
        "time": now(), "ok": True,
        "code_manifest": manifest.get("written_at"),
        "partition": str(used),
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        configure_runtime()
        pack = load_pack(job["full_seed"], include_test=job["phase"] != "tune")
        rows, clients, _dround, _dd, dlayer, _ties = mech.run_mecha(
            job, pack, get_device(), record_diag=bool(job["record_diag"]),
        )
        frame = pd.DataFrame(rows)
        if job["phase"] == "tune" and any("test" in name.lower() for name in frame.columns):
            raise RuntimeError("tune output contains a test column")
        if list(frame["round"]) != list(range(0, int(job["end"]) + 1)):
            raise RuntimeError("rounds are incomplete")
        needed = [r for r in range(10, int(job["end"]) + 1, 10)]
        if job["phase"] == "confirm":
            part = frame[frame["round"].isin(needed)]
            if len(part) != len(needed) or not part[["val_acc", "test_acc"]].notna().all().all():
                raise RuntimeError("evaluation points are incomplete")
        frame.to_parquet(dest / "metrics.parquet.tmp", index=False)
        os.replace(dest / "metrics.parquet.tmp", dest / "metrics.parquet")
        client_frame = pd.DataFrame(clients)
        for key in ("phase", "full_seed", "agg", "server", "run_id"):
            client_frame.insert(0, key, job[key] if key != "full_seed" else int(job[key]))
        client_frame.to_parquet(dest / "clients.parquet", index=False)
        if job["record_diag"]:
            layer = pd.DataFrame(dlayer)
            layer.insert(0, "full_seed", int(job["full_seed"]))
            layer.insert(0, "agg", job["agg"])
            layer.insert(0, "server", job["server"])
            layer.insert(0, "run_id", job["run_id"])
            layer.to_csv(dest / "diag_layer.csv", index=False)
            if "record_kind" in layer.columns:
                layer[layer["record_kind"] == "R"].to_csv(dest / "diag_head.csv", index=False)
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except mech.HeadStop as exc:
        (dest / "STOP").write_text(f"{exc.kind} {exc.detail}\n", encoding="utf-8")
        print(f"STOP {job['run_id']} {exc.kind}", flush=True)
        raise SystemExit(3)
    except mech.MechNan as exc:
        (dest / "STOP").write_text(f"nan or inf at round {exc.round_idx}\n", encoding="utf-8")
        print(f"STOP {job['run_id']} round {exc.round_idx}", flush=True)
        raise SystemExit(3)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        (dest / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise SystemExit(1)

def _launch(job):
    qpath = OUT / "queue" / f"{job['run_id']}.json"
    qpath.parent.mkdir(parents=True, exist_ok=True)
    qpath.write_text(json.dumps(job) + "\n", encoding="utf-8")
    log_dir = OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handle = (log_dir / f"{job['run_id']}.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).resolve()), "worker", str(qpath)],
        cwd=str(CODE), stdout=handle, stderr=subprocess.STDOUT,
    )
    return {"job": job, "proc": proc, "log": handle, "started": time.time()}

def _read_progress(job):
    path = Path(job["dest"]) / "progress.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None

def _rps(samples):
    if len(samples) < 2 or samples[-1][1] <= samples[0][1] or samples[-1][0] <= samples[0][0]:
        return None
    return (samples[-1][0] - samples[0][0]) / (samples[-1][1] - samples[0][1])

def _write_throughput(record):
    (OUT / "THROUGHPUT.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# THROUGHPUT", ""]
    for key, value in record.items():
        lines.append(f"- {key}: {value}")
    (OUT / "THROUGHPUT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def _write_eta(record, done_jobs, pool_started):
    width = int(record.get("chosen_width", 3))
    finished = [item for item in done_jobs if item.get("seconds")]
    if finished:
        mean_seconds = sum(item["seconds"] for item in finished) / len(finished)
    else:
        rate = record.get("combined_rps")
        mean_seconds = None if not rate else 500.0 * width / float(rate)
    if not mean_seconds:
        return
    remaining = max(0, 28 - len(done_jobs))
    wall_left = remaining * mean_seconds / width
    elapsed = time.time() - pool_started
    worker_seconds = sum(item.get("seconds", 0.0) for item in done_jobs)
    text = (
        "# ETA\n\n"
        f"并发 {width}。已结束 {len(done_jobs)} 个，平均墙钟 {mean_seconds:.0f} 秒/个。\n"
        f"队列已运行 {elapsed / 60:.1f} 分钟，累计 worker 时长 {worker_seconds / 60:.1f} 分钟。\n"
        f"smoke 20 个训练轮，失败开销见 ERRATA。剩余预定约 {remaining} 个，墙钟约 {wall_left / 60:.0f} 分钟。\n"
        "不含尚未触发的最多 4 个边界扩展。F 成功队列约 59 分钟只作参考。\n"
    )
    (OUT / "ETA.md").write_text(text, encoding="utf-8")

def run_pool(jobs):
    pending = list(jobs)
    active = []
    done = []
    samples = {}
    idle_total, idle_used = _gpu_mem()
    others = _python_gpu_pids()
    if others:
        target = 1
        reason = "another python compute process is already on the GPU"
    elif idle_used > 0.70 * idle_total:
        target = 1
        reason = "memory was already above 70 percent before launch"
    else:
        target = 3
        reason = "same card as F, where width 3 raised throughput; start at 3 and record the actual rate"
    record = {
        "device": "NVIDIA GeForce RTX 5060 Ti",
        "memory_total_mib": idle_total,
        "idle_used_mib": idle_used,
        "other_python_pids": others,
        "chosen_width": target,
        "reason": reason,
        "f_reference_triple_rps": 4.127760135583472,
    }
    _write_throughput(record)
    print(f"start width {target}", flush=True)
    paused = False
    measured = False
    pool_started = time.time()
    eta_after_three = False
    while pending or active:
        if (OUT / "PAUSE_R").exists():
            paused = True
        finished = []
        for item in active:
            code = item["proc"].poll()
            progress = _read_progress(item["job"])
            if progress:
                series = samples.setdefault(item["job"]["run_id"], [])
                point = (int(progress["round"]), float(progress["time"]))
                if not series or series[-1][0] != point[0]:
                    series.append(point)
            if code is None:
                continue
            item["log"].close()
            finished.append(item)
            seconds = time.time() - item["started"]
            print(f"exit {item['job']['run_id']} rc={code} seconds={seconds:.1f}", flush=True)
            _event("exit", {"run_id": item["job"]["run_id"], "rc": code, "seconds": seconds})
            if code == 3:
                paused = True
                (OUT / "PAUSE_R").write_text(now() + "\n", encoding="utf-8")
            elif code != 0:
                record["stage"] = "failure"
                record["chosen_width"] = 0
                target = 0
                pending.clear()
                _write_throughput(record)
            else:
                done.append({**item["job"], "seconds": seconds})
        for item in finished:
            active.remove(item)
        if not measured and len(active) >= min(3, target) and target >= 2 and "overlap_t0" not in record:
            record["overlap_t0"] = time.time()
        if not measured and target >= 2 and "overlap_t0" in record and len(active) >= min(3, target):
            group = active[:target]
            rates = []
            spans = []
            for item in group:
                pts = [(rnd, stamp) for rnd, stamp in samples.get(item["job"]["run_id"], []) if stamp >= record["overlap_t0"]]
                spans.append(0 if len(pts) < 2 else pts[-1][0] - pts[0][0])
                rate = _rps(pts)
                if rate:
                    rates.append(rate)
            if len(rates) == len(group) and min(spans) >= 30:
                total, used = _gpu_mem()
                combined = sum(rates)
                record.update({
                    "combined_rps": combined,
                    "overlap_rounds": min(spans),
                    "overlap_used_mib": used,
                    "measured_width": len(group),
                })
                drop = used > 0.90 * total or combined < 3.0
                if drop and target == 3:
                    target = 2
                    record["reason"] = "lowered to 2 after the overlap window because memory or combined throughput dropped"
                elif not drop:
                    record["reason"] = "kept the starting width after the overlap window"
                record["chosen_width"] = target
                measured = True
                print(f"throughput combined {combined:.4f} rounds/s width {record['chosen_width']}", flush=True)
                _write_throughput(record)
                _write_eta(record, done, pool_started)
        if not eta_after_three and sum(1 for item in done if item["phase"] == "confirm") >= 3:
            eta_after_three = True
            record["eta_after_three_mains"] = True
            _write_eta(record, done, pool_started)
            _write_throughput(record)
        while pending and len(active) < target and not paused:
            job = pending.pop(0)
            dest = Path(job["dest"])
            if (dest / "DONE").exists():
                done.append(job)
                continue
            if (dest / "STOP").exists() or (dest / "FAILED").exists():
                continue
            print(f"start {job['run_id']}", flush=True)
            _event("start", {"run_id": job["run_id"], "width_target": target})
            active.append(_launch(job))
        if active or pending:
            time.sleep(5)
    record["finished"] = len(done)
    record["worker_seconds"] = sum(item.get("seconds", 0.0) for item in done)
    record["pool_seconds"] = time.time() - pool_started
    _write_throughput(record)
    _write_eta(record, done, pool_started)
    return done, record

def _val_score(job):
    import pandas as pd
    frame = pd.read_parquet(Path(job["dest"]) / "metrics.parquet", columns=["round", "val_acc"])
    part = frame[frame["round"].isin(WINDOW)]["val_acc"].to_numpy(dtype=float)
    if len(part) != 10 or not (part == part).all():
        return None
    return float(part.mean())

def select_and_extend(jobs):
    cells = {
        "umean": [0.000625, 0.00125, 0.0025],
        "cwmed": [0.00125, 0.0025, 0.005],
    }
    by_key = {(job["agg"], job["step"], job["full_seed"]): job for job in jobs if job["phase"] == "tune"}
    chosen = []
    extra = []
    for agg, grid in cells.items():
        scores = []
        for step in grid:
            pair = []
            ok = True
            for seed in (7001, 7002):
                job = by_key.get((agg, step, seed))
                score = None if job is None or not (Path(job["dest"]) / "DONE").exists() else _val_score(job)
                pair.append(score)
                if score is None:
                    ok = False
            mean = None if not ok else (pair[0] + pair[1]) / 2
            scores.append({"step": step, "seed_7001": pair[0], "seed_7002": pair[1], "mean": mean, "finite": ok})
        finite = [item for item in scores if item["finite"]]
        best = None
        for item in finite:
            if best is None or item["mean"] > best["mean"] or (item["mean"] == best["mean"] and item["step"] < best["step"]):
                best = item
        on_edge = bool(best and (best["step"] == grid[0] or best["step"] == grid[-1]))
        extension = None
        if on_edge and best["step"] == grid[0]:
            extension = best["step"] / 2
        elif on_edge and best["step"] == grid[-1]:
            extension = best["step"] * 2
        chosen.append({
            "agg": agg, "scores": scores, "chosen_step": None if best is None else best["step"],
            "on_boundary": on_edge, "extension_step": extension, "unresolved": False,
            "matches_fixed_main_step": bool(best and ((agg == "umean" and best["step"] == 0.00125) or (agg == "cwmed" and best["step"] == 0.0025))),
        })
        if extension is not None:
            for seed in (7001, 7002):
                extra.append(make_job(agg, extension, seed, "tune"))
    return chosen, extra

def _baseline_rows():
    rows = []
    for seed in range(7501, 7509):
        for agg, step in (("umean", "0.00125"), ("cwmed", "0.0025")):
            for server in ("L", "C", "H_fc2"):
                path = CLS / "confirm" / f"{server}_{agg}_{step}_s{seed}" / "metrics.parquet"
                rows.append({
                    "role": "reused", "server": server, "agg": agg, "step": step,
                    "full_seed": seed, "path": str(path), "exists": path.exists(),
                    "sha256": sha256(path) if path.exists() else "",
                })
            for server, root in (
                ("N_head_tensornorm", NEXT / "main"),
                ("F_head_centerednorm", F_OUT / "main"),
            ):
                path = root / f"{server}_{agg}_{step}_s{seed}" / "metrics.parquet"
                rows.append({
                    "role": "background", "server": server, "agg": agg, "step": step,
                    "full_seed": seed, "path": str(path), "exists": path.exists(),
                    "sha256": sha256(path) if path.exists() else "",
                })
    return rows

def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {rel: sha256(CODE / rel) for rel in TRAIN_FILES}
    (OUT / "CODE_MANIFEST.json").write_text(json.dumps({"written_at": now(), "files": files}, indent=2) + "\n", encoding="utf-8")
    protocol = (
        "# PROTOCOL\n\n探索性扩展。方法 R_nonhead_coord：分类头用分层 RMS，其余参数用逐坐标分母。只跑 SmallCNN。\n"
        "主窗口 410 到 500，每 10 轮。种子 7501-7508。n=8。\n"
        "首要量 A = D(C)-D(R)，B = A - (D(H)-D(L))，Holm 族大小为 2。\n"
        "固定主步长 umean 0.00125、cwmed 0.0025，本地学习率 0.01。\n"
        "调参种子 7001、7002，不加载测试集。端点才扩一档。\n"
        "复用 CLS 的 L/C/H_fc2。不重跑 F 或旧基线。\n"
    )
    (OUT / "PROTOCOL.md").write_text(protocol, encoding="utf-8")
    (OUT / "FIXED_CONFIGS.json").write_text(json.dumps({
        "server": SERVER, "local_lr": 0.01, "beta1": 0.0, "beta2": 0.999, "eps": 0.001,
        "main": [{"agg": "umean", "step": 0.00125}, {"agg": "cwmed", "step": 0.0025}],
        "seeds": list(range(7501, 7509)), "rounds": 500, "model": "smallcnn",
    }, indent=2) + "\n", encoding="utf-8")
    (OUT / "RUN_PLAN.json").write_text(json.dumps({
        "written_at": now(), "jobs": planned_jobs(), "dormant_extensions": dormant_extensions(), "max_runs": 32,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    data_files = {
        "val_idx": {"path": str(PREVIEW / "splits" / "val_idx.npy"), "sha256": sha256(PREVIEW / "splits" / "val_idx.npy")},
    }
    for seed in (7001, 7002, *range(7501, 7509)):
        path = _partition_path(seed)
        data_files[f"partition_{seed}"] = {"path": str(path), "sha256": sha256(path)}
    (OUT / "DATA_MANIFEST.json").write_text(json.dumps({"written_at": now(), "files": data_files}, indent=2) + "\n", encoding="utf-8")
    texts = {
        "PROTOCOL.md": sha256(OUT / "PROTOCOL.md"),
        "FIXED_CONFIGS.json": sha256(OUT / "FIXED_CONFIGS.json"),
        "RUN_PLAN.json": sha256(OUT / "RUN_PLAN.json"),
        "DATA_MANIFEST.json": sha256(OUT / "DATA_MANIFEST.json"),
    }
    (OUT / "FREEZE_LOCK.json").write_text(json.dumps({"written_at": now(), "texts": texts}, indent=2) + "\n", encoding="utf-8")
    rows = _baseline_rows()
    blocked = [row for row in rows if row["role"] == "reused" and not row["exists"]]
    lines = ["role,server,agg,step,full_seed,exists,sha256,path"]
    for row in rows:
        lines.append(",".join([
            row["role"], row["server"], row["agg"], row["step"], str(row["full_seed"]),
            str(row["exists"]).lower(), row["sha256"], row["path"],
        ]))
    (OUT / "BASELINE_MAP.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "inventory.json").write_text(json.dumps({
        "written_at": now(),
        "code": str(CODE),
        "reused_blocked": blocked,
        "background_missing": [row["path"] for row in rows if row["role"] == "background" and not row["exists"]],
        "f_errata": str(F_OUT / "ERRATA.md"),
        "companion_v4_present": (Path(__file__).resolve().parent / "FedAdam_阶段性总结报告_接手修订版_2026-12-05_v4.md").exists(),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "EXPOSURE_LOG.md").write_text("# EXPOSURE\n\n冻结时还没有读取本轮 R 的测试指标。已有 L/C/H 和 F 的历史结果是已知的。\n", encoding="utf-8")
    (OUT / "ERRATA.md").write_text(
        "# ERRATA\n\n"
        "配套文件 FedAdam_阶段性总结报告_接手修订版_2026-12-05_v4.md 在启动时不在 . v2 和 v3。本轮不覆盖它们。\n\n"
        "F 的第一轮正式派发曾在第 10 轮诊断分位点上失败。复制到本轮的快照已带那次修复。R 的分位点张量再显式使用输入的 dtype 和 device，并由打开诊断的第 10 轮 smoke 覆盖。\n",
        encoding="utf-8",
    )
    if blocked:
        raise SystemExit(f"reused baselines missing: {len(blocked)}")

def cpu_checks():
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = subprocess.run([sys.executable, "-u", str(CODE / "tests" / "test_r.py")], cwd=str(CODE), env=env)
    return proc.returncode == 0

def smoke():
    sys.path.insert(0, str(CODE))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import pandas as pd
    import mechA_lib as mech
    from train import configure_runtime, get_device
    configure_runtime()
    notes = []
    rounds = 0
    smoke_dir = OUT / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)

    def once(server, agg, step, seed, diag, end, phase):
        spec = {
            "run_id": f"smoke_{server}_{agg}_{phase}_{end}",
            "server": server, "model": "smallcnn", "agg": agg, "step": float(step),
            "local_lr": 0.01, "full_seed": int(seed), "end": int(end), "phase": phase,
            "record_diag": diag,
            "snapshot_dir": str(smoke_dir / f"{server}_{agg}_s{seed}"),
        }
        if phase == "tune":
            os.environ["HEAD_FORBID_TEST"] = "1"
        else:
            os.environ.pop("HEAD_FORBID_TEST", None)
        rows, _clients, _a, _b, layers, _ties = mech.run_mecha(
            spec, load_pack(seed, include_test=phase != "tune"), get_device(), record_diag=diag,
        )
        frame = pd.DataFrame(rows)
        if phase == "tune" and any("test" in name.lower() for name in frame.columns):
            raise RuntimeError("smoke tune has a test column")
        return frame, layers

    on_u, _layers = once(SERVER, "umean", 0.00125, 7501, True, 2, "tune")
    rounds += 2
    once(SERVER, "cwmed", 0.0025, 7501, True, 2, "tune")
    rounds += 2
    off_u, _none = once(SERVER, "umean", 0.00125, 7501, False, 2, "tune")
    rounds += 2
    if not (off_u["probe_loss"].to_numpy() == on_u["probe_loss"].to_numpy()).all():
        raise RuntimeError("diagnostic switch changed probe_loss")
    notes.append("diag on/off probe PASS")
    for server, path in (
        ("L", CLS / "confirm" / "L_cwmed_0.0025_s7501" / "metrics.parquet"),
        ("C", CLS / "confirm" / "C_cwmed_0.0025_s7501" / "metrics.parquet"),
    ):
        got, _layers = once(server, "cwmed", 0.0025, 7501, False, 2, "tune")
        rounds += 2
        saved = pd.read_parquet(path, columns=["round", "probe_loss"])
        saved = saved[saved["round"] <= 2]["probe_loss"].to_numpy()
        same = got["probe_loss"].to_numpy().shape == saved.shape and bool((got["probe_loss"].to_numpy() == saved).all())
        notes.append(f"replay {server} {'PASS' if same else 'FAIL'}")
        if not same:
            raise RuntimeError(f"replay mismatch {server}")
    frame, layers = once(SERVER, "cwmed", 0.0025, 7001, True, 10, "tune")
    rounds += 10
    r_rows = [row for row in layers if row.get("record_kind") == "R"]
    if not r_rows:
        raise RuntimeError("round-10 diagnostic produced no R rows")
    if any(row["sqrt_v_q10"] != row["sqrt_v_q10"] or row["legacy_dim1_offset"] != "invalid" for row in r_rows):
        raise RuntimeError("round-10 quantiles are not finite")
    head_rows = [row for row in r_rows if row["is_head"]]
    if not head_rows or any(row["offset_sqfrac_dim0"] is None for row in head_rows):
        raise RuntimeError("round-10 head projection missing")
    if frame.loc[frame["round"] == 10, "val_acc"].isna().any():
        raise RuntimeError("round-10 validation missing")
    pd.DataFrame(r_rows).to_csv(smoke_dir / "diag_r_round10.csv", index=False)
    if rounds != 20:
        raise RuntimeError(f"smoke used {rounds}")
    notes.append("tune isolation and round-10 diag PASS")
    (OUT / "smoke_notes.txt").write_text("\n".join(notes) + f"\nrounds {rounds}\n", encoding="utf-8")
    print("SMOKE_OK", flush=True)

def _main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) >= 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
        return
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "status":
        jobs = planned_jobs()
        done = sum((Path(job["dest"]) / "DONE").exists() for job in jobs)
        print(json.dumps({"planned": len(jobs), "done": done, "pause_r": (OUT / "PAUSE_R").exists()}, ensure_ascii=False), flush=True)
        return
    if command != "start":
        print("commands: start, status", flush=True)
        return
    if not cpu_checks():
        raise SystemExit("cpu checks failed")
    print("CPU_OK", flush=True)
    if not (OUT / "smoke_notes.txt").exists():
        smoke()
    if not (OUT / "CODE_MANIFEST.json").exists():
        freeze()
    jobs = planned_jobs()
    done, record = run_pool(jobs)
    chosen, extra = select_and_extend(jobs)
    payload = {"written_at": now(), "cells": chosen, "extension_jobs": [job["run_id"] for job in extra]}
    inputs = []
    for job in jobs:
        if job["phase"] != "tune":
            continue
        path = Path(job["dest"]) / "metrics.parquet"
        if path.exists():
            inputs.append({"run_id": job["run_id"], "sha256": sha256(path)})
    payload["input_hashes"] = inputs
    (OUT / "TUNING_SELECTION.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _event("tuning_selection", {"extensions": len(extra), "input_files": len(inputs)})
    if extra:
        run_pool(extra)
        chosen, _again = select_and_extend(jobs + extra)
        for cell in chosen:
            if cell["on_boundary"]:
                cell["unresolved"] = True
        payload["cells"] = chosen
        payload["second_wave"] = False
        payload["written_at"] = now()
        (OUT / "TUNING_SELECTION.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("QUEUE_DONE", flush=True)
    print(json.dumps({"width": record.get("chosen_width"), "combined_rps": record.get("combined_rps"), "finished": record.get("finished")}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    _main()
