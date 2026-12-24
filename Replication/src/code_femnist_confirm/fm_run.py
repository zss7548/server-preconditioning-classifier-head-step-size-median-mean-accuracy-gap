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
OUT = PROJECT / "out" / "femnist_confirm"
OLD = PROJECT / "out" / "femnist_stability"
E1 = PROJECT / "out" / "femnist_external"
SEEDS = list(range(8101, 8109))
SERVERS = ("L", "C", "H", "R")
LOCKED_LR = 0.1
LOCKED_ETA = 0.003
DATA = PROJECT / "data" / "femnist"
C0 = PROJECT / "out" / "C0"
TZ = timezone(timedelta(hours=8))
TRAIN_FILES = (
    "fm_run.py", "loop.py", "data_fm.py", "model.py", "server_step.py", "agg.py", "derive.py",
)
DATA_PATHS = {
    "images": DATA / "images.npy",
    "labels": DATA / "labels.npy",
    "writers": DATA / "writers.npy",
    "splits": C0 / "indices" / "splits.json",
    "heldout_writers": C0 / "indices" / "heldout_writers.json",
    "heldout_images": C0 / "indices" / "heldout_images.npy",
}
E1_REPLAY = (
    ("C", "umean", 0.3, 0.01, 8002),
    ("L", "cwmed", 0.3, 0.01, 8001),
)

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def step_token(value):
    return format(float(value), ".10g")

def verify_code(manifest, root=CODE):
    files = manifest["files"] if isinstance(manifest, dict) and "files" in manifest else manifest
    for rel, expected in files.items():
        if sha256(Path(root) / rel) != expected:
            raise SystemExit(f"hash mismatch {rel}")

def verify_data(manifest):
    for key, item in manifest["files"].items():
        path = Path(item["path"])
        st = path.stat()
        if st.st_size == item["size"] and st.st_mtime_ns == item["mtime_ns"]:
            continue
        if sha256(path) != item["sha256"]:
            raise SystemExit(f"hash mismatch {key}")

def make_job(server, agg, lr, step, seed, end, phase, diag=True):
    token_lr = step_token(lr)
    token = step_token(step)
    folder = "audit_replay" if phase == "audit_replay" else phase
    return {
        "run_id": f"{phase}_{server}_smallcnn_{agg}_lr{token_lr}_e{token}_s{seed}",
        "server": server,
        "model": "tinycnn",
        "agg": agg,
        "local_lr": float(lr),
        "step": float(step),
        "full_seed": int(seed),
        "end": int(end),
        "phase": phase,
        "record_diag": bool(diag),
        "dest": str(OUT / folder / f"{server}_{agg}_lr{token_lr}_e{token}_s{seed}"),
        "code_manifest": str(OUT / "CODE_MANIFEST.json"),
    }

def confirm_jobs():
    jobs = []
    for seed in SEEDS:
        for server in SERVERS:
            for agg in ("umean", "cwmed"):
                jobs.append(make_job(server, agg, LOCKED_LR, LOCKED_ETA, seed, 500, "confirm", diag=True))
    return jobs

def check_lock(job, lock):
    if job["phase"] != "confirm":
        raise SystemExit("lock check is only for confirmation")
    if not lock.get("confirm"):
        raise SystemExit("confirmation is not locked")
    if abs(float(job["local_lr"]) - float(lock["local_lr"])) > 0 or abs(float(job["step"]) - float(lock["eta"])) > 0:
        raise SystemExit("job does not match CONFIRM_LOCK")
    if int(job["full_seed"]) not in lock["seeds"] or job["server"] not in lock["servers"] or job["agg"] not in lock["aggs"]:
        raise SystemExit("job is outside the locked list")
    manifest = json.loads((OUT / "CODE_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest["files"] != lock["code_files"]:
        raise SystemExit("code hash does not match CONFIRM_LOCK")

def _event(kind, payload):
    path = OUT / "events.jsonl"
    row = {"time": now(), "kind": kind}
    row.update(payload)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

def _gpu():
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used,name", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    total, used, name = [part.strip() for part in proc.stdout.strip().split(",")]
    return int(total), int(used), name

def _other_python():
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    myself = str(os.getpid())
    found = []
    for line in proc.stdout.splitlines():
        if "python" not in line.lower():
            continue
        pid = line.split(",")[0].strip()
        if pid and pid != myself:
            found.append(pid)
    return found

def torch_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _parquet_from_jsonl(dest):
    import pandas as pd
    metrics = dest / "metrics.jsonl"
    if metrics.exists() and not (dest / "metrics.parquet").exists():
        rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines() if line]
        if rows:
            pd.DataFrame(rows).to_parquet(dest / "metrics.parquet", index=False)
    clients = dest / "clients.jsonl"
    if clients.exists() and not (dest / "clients.parquet").exists():
        rows = [json.loads(line) for line in clients.read_text(encoding="utf-8").splitlines() if line]
        if rows:
            pd.DataFrame(rows).to_parquet(dest / "clients.parquet", index=False)

def worker(qpath):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(CODE))
    verify_code(json.loads((OUT / "CODE_MANIFEST.json").read_text(encoding="utf-8")))
    verify_data(json.loads((OUT / "DATA_MANIFEST.json").read_text(encoding="utf-8")))
    import pandas as pd
    import data_fm
    import loop
    from server_step import FiniteFault
    if Path(loop.__file__).resolve().parent != CODE or Path(data_fm.__file__).resolve().parent != CODE:
        raise SystemExit("import escaped the snapshot")
    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    if job["phase"] == "confirm":
        check_lock(job, json.loads((OUT / "CONFIRM_LOCK.json").read_text(encoding="utf-8")))
    elif job["phase"] not in ("dev", "smoke"):
        raise SystemExit(f"unexpected phase {job['phase']}")
    dest = Path(job["dest"])
    if (dest / "DONE").exists() or (dest / "STOP").exists() or (dest / "FAILED").exists():
        print(f"keep {job['run_id']}", flush=True)
        return
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"partial directory left in place: {dest}")
    dest.mkdir(parents=True)
    job = dict(job)
    job["progress_path"] = str(dest / "progress.json")
    job["start_time"] = now()
    (dest / "spec.json").write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (dest / "hash_check.json").write_text(json.dumps({"time": now(), "ok": True}, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        loop.configure_runtime()
        t0 = time.perf_counter()
        bundle = data_fm.make_bundle(include_test=job["phase"] == "confirm")
        prep = time.perf_counter() - t0
        rows, clients, diags, timing = loop.run_job(job, bundle, torch_device())
        timing["prep_seconds"] = prep
        frame = pd.DataFrame(rows)
        testish = [name for name in frame.columns if "test" in name.lower() or "held" in name.lower()]
        if job["phase"] == "confirm" and not testish:
            raise RuntimeError("confirmation output is missing the test columns")
        if job["phase"] != "confirm" and testish:
            raise RuntimeError("development output contains a test column")
        if list(frame["round"]) != list(range(0, int(job["end"]) + 1)):
            raise RuntimeError("rounds are incomplete")
        needed = [r for r in range(0, int(job["end"]) + 1, 10)]
        part = frame[frame["round"].isin(needed)]
        if len(part) != len(needed) or not part[["val_sample_acc", "val_user_acc"]].notna().all().all():
            raise RuntimeError("validation points are incomplete")
        if job["phase"] == "confirm":
            window = frame[frame["round"].isin(loop.WINDOW)]
            if len(window) != 10 or window[["test_sample_acc", "test_user_acc", "test_n"]].isna().any().any():
                raise RuntimeError("confirmation window is incomplete")
            other = frame[~frame["round"].isin(loop.WINDOW)]
            if other["test_sample_acc"].notna().any():
                raise RuntimeError("test accuracy appeared outside the window")
            final = frame[frame["round"] == int(job["end"])]
            if final[["heldout_sample_acc", "heldout_user_acc", "held_n"]].isna().any().any():
                raise RuntimeError("held-out evaluation is missing")
        frame.to_parquet(dest / "metrics.parquet.tmp", index=False)
        os.replace(dest / "metrics.parquet.tmp", dest / "metrics.parquet")
        pd.DataFrame(clients).to_parquet(dest / "clients.parquet", index=False)
        if diags:
            pd.DataFrame(diags).to_csv(dest / "diag_head.csv", index=False)
        (dest / "timing.json").write_text(json.dumps(timing) + "\n", encoding="utf-8")
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except FiniteFault as exc:
        _parquet_from_jsonl(dest)
        round_idx = exc.detail.get("round")
        (dest / "STOP").write_text(f"{exc.stage} round {round_idx}\n", encoding="utf-8")
        print(f"STOP {job['run_id']} {exc.stage} round {round_idx}", flush=True)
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
        [sys.executable, "-u", str(CODE / "fm_run.py"), "worker", str(qpath)],
        cwd=str(CODE), stdout=handle, stderr=subprocess.STDOUT,
    )
    return {"job": job, "proc": proc, "log": handle, "started": time.time()}

def _write_eta(text):
    (OUT / "ETA.md").write_text(text, encoding="utf-8")
    print(text, flush=True)

def run_pool(jobs, label, width):
    pending = list(jobs)
    active = []
    done = []
    total, used, name = _gpu()
    others = _other_python()
    target = 1 if others or used > 0.70 * total else int(width)
    reason = "another python compute process is on the GPU" if others else "memory was already above 70 percent" if used > 0.70 * total else f"start at width {target}"
    print(f"{label} start width {target} {reason}", flush=True)
    (OUT / "THROUGHPUT.json").write_text(json.dumps({
        "label": label, "device": name, "memory_total_mib": total, "idle_used_mib": used,
        "other_python_pids": others, "chosen_width": target, "reason": reason,
    }, indent=2) + "\n", encoding="utf-8")
    started = time.time()
    eta_written = False
    while active or pending:
        finished = []
        for item in active:
            code = item["proc"].poll()
            if code is None:
                continue
            item["log"].close()
            finished.append(item)
            seconds = time.time() - item["started"]
            print(f"exit {item['job']['run_id']} rc={code} seconds={seconds:.1f}", flush=True)
            _event("exit", {"run_id": item["job"]["run_id"], "rc": code, "seconds": seconds, "label": label})
            done.append({**item["job"], "seconds": seconds, "rc": code})
            if code not in (0, 3):
                pending.clear()
                target = 0
        for item in finished:
            active.remove(item)
        if finished:
            _total, busy, _name = _gpu()
            if busy > 0.90 * _total and target > 1:
                target -= 1
                print(f"lock width {target}", flush=True)
        while pending and len(active) < target:
            _total, busy, _name = _gpu()
            if active and busy > 0.90 * _total:
                break
            job = pending.pop(0)
            dest = Path(job["dest"])
            if (dest / "DONE").exists() or (dest / "STOP").exists() or (dest / "FAILED").exists():
                done.append(job)
                continue
            print(f"start {job['run_id']}", flush=True)
            _event("start", {"run_id": job["run_id"], "width_target": target, "label": label})
            active.append(_launch(job))
        if label == "confirm" and not eta_written:
            full = [item for item in done if item.get("rc") == 0 and int(item.get("end", 0)) == 500 and item.get("seconds")]
            if len(full) >= 3:
                mean_seconds = sum(item["seconds"] for item in full) / len(full)
                remain = len(pending) + len(active)
                hours = remain * mean_seconds / max(1, target) / 3600
                _write_eta(
                    "# ETA\n\n"
                    f"已有 {len(full)} 个完整 500 轮确认 run，平均墙钟 {mean_seconds:.0f} 秒。失败 run 没有计入这个平均。并发 {target}。\n"
                    f"剩余确认任务约 {remain} 个，按这个速度大约还要 {hours:.2f} 小时。\n"
                    "smoke 另行记账。这里不读取测试精度。\n"
                )
                eta_written = True
        if active or pending:
            time.sleep(5)
    record = {
        "label": label,
        "chosen_width": target,
        "finished_ok": len([item for item in done if item.get("rc") == 0 or (Path(item["dest"]) / "DONE").exists()]),
        "stops": len([item for item in done if item.get("rc") == 3 or (Path(item["dest"]) / "STOP").exists()]),
        "pool_seconds": time.time() - started,
        "worker_seconds": sum(item.get("seconds", 0.0) for item in done),
    }
    (OUT / f"POOL_{label}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return done, record

def compare_replay():
    import pandas as pd
    rows = []
    for server, agg, lr, step, seed in E1_REPLAY:
        new_dir = Path(make_job(server, agg, lr, step, seed, 500, "audit_replay")["dest"])
        old_dir = OLD / "dev" / new_dir.name.replace("audit_replay_", "")
        old_dir = OLD / "dev" / f"{server}_{agg}_lr{step_token(lr)}_e{step_token(step)}_s{seed}"
        new_metrics = _load_metrics(new_dir)
        old_metrics = pd.read_parquet(old_dir / "metrics.parquet") if (old_dir / "metrics.parquet").exists() else None
        row = {"config": new_dir.name, "old_dir": str(old_dir), "new_status": _status(new_dir)}
        if new_metrics is None or old_metrics is None:
            row["compare"] = "missing metrics"
            rows.append(row)
            continue
        merged = new_metrics.merge(old_metrics, on="round", suffixes=("_new", "_old"))
        usable = merged[merged["val_sample_acc_new"].notna() & merged["val_sample_acc_old"].notna()]
        mismatch = None
        max_abs = 0.0
        for _, item in usable.iterrows():
            diff = abs(float(item["val_sample_acc_new"]) - float(item["val_sample_acc_old"]))
            max_abs = max(max_abs, diff)
            if mismatch is None and float(item["val_sample_acc_new"]) != float(item["val_sample_acc_old"]):
                mismatch = int(item["round"])
        row.update({"compared_rounds": int(len(usable)), "max_abs_val": max_abs, "first_mismatch_round": mismatch})
        stop = new_dir / "STOP"
        row["stop"] = stop.read_text(encoding="utf-8").strip() if stop.exists() else ""
        row["evidence"] = "usable_until_stop_or_end" if mismatch is None else "trajectory_differs_do_not_treat_as_historical_state"
        rows.append(row)
    (OUT / "REPLAY_COMPARE.json").write_text(json.dumps({"written_at": now(), "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False), flush=True)

def _status(path):
    if (path / "DONE").exists():
        return "DONE"
    if (path / "STOP").exists():
        return "STOP"
    if (path / "FAILED").exists():
        return "FAILED"
    return "MISSING"

def _load_metrics(path):
    import pandas as pd
    if (path / "metrics.parquet").exists():
        return pd.read_parquet(path / "metrics.parquet")
    text = path / "metrics.jsonl"
    if not text.exists():
        return None
    rows = [json.loads(line) for line in text.read_text(encoding="utf-8").splitlines() if line]
    return pd.DataFrame(rows) if rows else None

def _seed_audit():
    used = []
    for root in (E1, OLD):
        if not root.exists():
            continue
        for path in root.rglob("spec.json"):
            spec = json.loads(path.read_text(encoding="utf-8"))
            if int(spec.get("full_seed", -1)) in SEEDS:
                used.append(str(path))
    return used

def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    used = _seed_audit()
    if used:
        raise SystemExit("confirmation seeds were already used: " + ", ".join(used))
    files = {rel: sha256(CODE / rel) for rel in TRAIN_FILES}
    (OUT / "CODE_MANIFEST.json").write_text(json.dumps({"written_at": now(), "files": files}, indent=2) + "\n", encoding="utf-8")
    old = json.loads((OLD / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    stamps = {}
    for key, path in DATA_PATHS.items():
        st = path.stat()
        digest = sha256(path)
        if digest != old["files"][key]["sha256"]:
            raise SystemExit(f"data identity differs from E-2: {key}")
        stamps[key] = {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest, "e2_sha256": old["files"][key]["sha256"]}
    (OUT / "DATA_MANIFEST.json").write_text(json.dumps({"written_at": now(), "files": stamps}, indent=2) + "\n", encoding="utf-8")
    import torch
    total, used_mem, name = _gpu()
    (OUT / "inventory.json").write_text(json.dumps({
        "written_at": now(), "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": name, "memory_total_mib": total, "memory_used_mib": used_mem,
        "source": json.loads((C0 / "source.json").read_text(encoding="utf-8")),
    }, indent=2) + "\n", encoding="utf-8")
    (OUT / "PROTOCOL.md").write_text(
        "# PROTOCOL\n\nFEMNIST 确认。本地学习率 0.1，服务器步长 0.003，方法 L/C/H/R，聚合器 umean/cwmed，种子 8101–8108，500 轮。\n"
        "主终点是同用户测试的样本平均精度，窗口 410 到 500。用户平均和未见用户是次要描述。\n"
        "首要族 T1=D(C)-D(L)，T2=D(H)-D(L)，T3=D(C)-D(R)，双侧配对 t，Holm 大小为 3。\n"
        "开发阶段和 smoke 不读取测试集。确认任务到达终态之后才汇总测试精度。\n",
        encoding="utf-8",
    )
    (OUT / "EXPOSURE_LOG.md").write_text(
        "# EXPOSURE\n\n旧 C0 smoke 已经写过同用户测试和未见用户的 loss。E-1 和 E-2 没有计算新的测试精度。\n"
        f"锁定时间 {now()}。已知开发结果是 E-2：lr=0.1 的 24 格都健康，共同验证最高点是 0.003。\n"
        "本文件在首个确认 run 之前写入。测试精度要等 64 个任务都到达终态后才读取。\n",
        encoding="utf-8",
    )
    (OUT / "ERRATA.md").write_text(
        "# ERRATA\n\nE-2 的 worker 和 run_job 拒绝 confirm，并且开发 bundle 不包含测试集。本目录按 phase 打开确认评估，smoke 和开发仍然拒绝测试访问。\n"
        "E-1 的 RUN_PLAN 列出过 8101–8108，但那些确认任务没有运行。本轮核对没有发现它们的开发 spec。\n",
        encoding="utf-8",
    )
    configs = {
        "local_lr": LOCKED_LR, "eta": LOCKED_ETA, "seeds": SEEDS,
        "servers": list(SERVERS), "aggs": ["umean", "cwmed"], "rounds": 500,
        "window": list(range(410, 501, 10)),
        "family": ["T1=D(C)-D(L)", "T2=D(H)-D(L)", "T3=D(C)-D(R)"],
    }
    (OUT / "FIXED_CONFIGS.json").write_text(json.dumps(configs, indent=2) + "\n", encoding="utf-8")
    jobs = confirm_jobs()
    (OUT / "RUN_PLAN.json").write_text(json.dumps({
        "written_at": now(), "confirm": [job["run_id"] for job in jobs], "count": len(jobs),
    }, indent=2) + "\n", encoding="utf-8")
    (OUT / "PREFLIGHT.md").write_text(
        "# PREFLIGHT\n\n8101–8108 没有 FEMNIST 开发 spec。E-1 的 RUN_PLAN 曾把它们列为未执行的确认种子。\n"
        "数据哈希与 E-2 的 DATA_MANIFEST 一致。本地 lr=0.1，eta=0.003，64 个任务。\n",
        encoding="utf-8",
    )
    lock = {
        "written_at": now(), "confirm": True, "local_lr": LOCKED_LR, "eta": LOCKED_ETA,
        "seeds": SEEDS, "servers": list(SERVERS), "aggs": ["umean", "cwmed"],
        "rounds": 500, "window": list(range(410, 501, 10)),
        "family": ["T1", "T2", "T3"], "code_files": files,
    }
    (OUT / "CONFIRM_LOCK.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")

def cpu_checks():
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = subprocess.run([sys.executable, "-u", str(CODE / "tests" / "test_confirm.py")], cwd=str(CODE), env=env)
    return proc.returncode == 0

def smoke():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(CODE))
    import pandas as pd
    import data_fm
    import loop
    import torch
    loop.configure_runtime()
    bundle = data_fm.make_bundle(include_test=False)
    device = torch_device()
    rounds = 0
    notes = []

    def once(server, agg, end, diag, diag_rounds=None):
        run_id = f"smoke_{server}_{agg}_{end}_{int(diag)}"
        spec = {
            "run_id": run_id, "server": server, "agg": agg, "local_lr": 0.1, "step": 0.003,
            "full_seed": 8001, "end": end, "phase": "smoke", "record_diag": diag, "model": "tinycnn",
            "dest": str(OUT / "smoke" / run_id),
        }
        if diag_rounds is not None:
            spec["diag_rounds"] = diag_rounds
        rows, clients, diags, _timing = loop.run_job(spec, bundle, device)
        frame = pd.DataFrame(rows)
        if any("test" in name.lower() or "held" in name.lower() for name in frame.columns):
            raise RuntimeError("smoke built a test column")
        return frame, clients, diags

    for server in ("H", "R"):
        for agg in ("umean", "cwmed"):
            _frame, clients, _diags = once(server, agg, 2, False)
            rounds += 2
            if max(row["norm_delta"] for row in clients) <= 0:
                raise RuntimeError(f"{server} {agg} delta is zero")
    frame, _clients, diags = once("H", "cwmed", 10, True)
    rounds += 10
    if not diags or any(row["sqrt_v_q10"] != row["sqrt_v_q10"] for row in diags):
        raise RuntimeError("round-10 diagnostic missing")
    if any(row["legacy_dim1_offset"] != "invalid" for row in diags):
        raise RuntimeError("legacy axis was not marked invalid")
    if frame.loc[frame["round"] == 10, "val_sample_acc"].isna().any():
        raise RuntimeError("round-10 validation missing")
    zero_path = OUT / "smoke" / "smoke_H_cwmed_10_1" / "zero_diag.jsonl"
    if not zero_path.exists():
        raise RuntimeError("round-10 zero diagnostic missing")
    notes.append("round-10 diag, zero diag and val PASS")
    _frame, clients, diags = once("H", "cwmed", 2, True, diag_rounds=[1])
    rounds += 2
    if not diags:
        raise RuntimeError("two-round diagnostic did not run")
    pure_g = torch.zeros(8)
    pure_eff = torch.zeros(8)
    parts = [("a", 1, torch.zeros(8)), ("b", 1, torch.ones(8))]
    before = pure_g.clone()
    rng = torch.random.get_rng_state().clone()
    loop._zero_diag(parts, pure_g, pure_eff, torch.zeros(8), torch.zeros(8), [("probe", 0, 8, (8,))], 1)
    if not torch.equal(pure_g, before) or not torch.equal(rng, torch.random.get_rng_state()):
        raise RuntimeError("pure diagnostic changed inputs or torch RNG")
    notes.append("pure zero diagnostic leaves inputs unchanged")
    if rounds != 20:
        raise RuntimeError(f"smoke used {rounds}")
    (OUT / "smoke").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diags).to_csv(OUT / "smoke" / "diag_round2.csv", index=False)
    (OUT / "smoke_notes.txt").write_text("\n".join(notes) + f"\nrounds {rounds}\n", encoding="utf-8")
    print("SMOKE_OK", flush=True)

def _main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) >= 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
        return
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "status":
        print(json.dumps({
            "confirm_done": _count("confirm", "DONE"),
            "confirm_stop": _count("confirm", "STOP"),
            "confirm_failed": _count("confirm", "FAILED"),
        }, ensure_ascii=False), flush=True)
        return
    if command == "summarize":
        raise SystemExit("summarize runs only after the queue reaches a terminal state")
    if command != "start":
        print("commands: start, status", flush=True)
        return
    if not cpu_checks():
        raise SystemExit("cpu checks failed")
    print("CPU_OK", flush=True)
    if not (OUT / "smoke_notes.txt").exists():
        smoke()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not (OUT / "CODE_MANIFEST.json").exists():
        freeze()
    if not (OUT / "CONFIRM_LOCK.json").exists():
        raise SystemExit("CONFIRM_LOCK is missing")
    done, _record = run_pool(confirm_jobs(), "confirm", 3)
    print("QUEUE_DONE", flush=True)
    print(json.dumps({"confirm": len(done)}, ensure_ascii=False), flush=True)

def _count(phase, marker):
    root = OUT / phase
    if not root.exists():
        return 0
    return sum((path / marker).exists() for path in root.iterdir() if path.is_dir())

if __name__ == "__main__":
    _main()
