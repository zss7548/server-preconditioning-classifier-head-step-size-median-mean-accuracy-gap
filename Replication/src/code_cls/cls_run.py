import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "cls"
PREVIEW = PROJECT / "out" / "preview"
A_PROTOCOL = PROJECT / "out" / "mechA" / "protocol_constants_mechA.json"
B_OUT = PROJECT / "out" / "B"
C0_OUT = PROJECT / "out" / "C0"
SPEC = Path(__file__).resolve().parent / "config.yaml"
DESKTOP = Path(__file__).resolve().parent
PY = Path(sys.executable)
TZ = timezone(timedelta(hours=8))
WIDTH = 3
SEEDS_TUNE = (7001, 7002)
SEEDS_CONFIRM = tuple(range(7501, 7509))
GRID = (0.000625, 0.00125, 0.0025, 0.005)
HYBRIDS = ("H_fc2", "H_fc1", "H_conv")
SERVERS = ("S0", "C", "L", "H_fc2", "H_fc1", "H_conv")
WINDOW = list(range(410, 501, 10))
LOCKED = {
    ("S0", "umean"): "1",
    ("S0", "cwmed"): "1",
    ("C", "umean"): "0.00125",
    ("C", "cwmed"): "0.0025",
    ("L", "umean"): "0.00125",
    ("L", "cwmed"): "0.0025",
}
NOTES = []

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def step_token(value):
    return format(float(value), ".10g")

def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def _section(text, start, end):
    return text[text.index(start):text.index(end)]

def _pid_alive(pid):
    if pid <= 0:
        return False
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", f"Get-Process -Id {pid} -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"],
        capture_output=True, text=True,
    )
    return str(pid) in proc.stdout.split()

def _other_runner():
    path = OUT / "runner.pid"
    if not path.exists():
        return False
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except ValueError:
        return False
    return pid != os.getpid() and _pid_alive(pid)

def _gpu_busy():
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return True, f"nvidia-smi exit {proc.returncode}: {proc.stderr.strip()}"
    training = [line.strip() for line in proc.stdout.splitlines() if "python" in line.lower()]
    if training:
        return True, "训练进程：" + " | ".join(training)
    return False, "nvidia-smi 没有 python 训练进程"

def start_ready():
    lines = []
    ok = True
    zip_path = B_OUT / "B_pkg.zip"
    sha_path = B_OUT / "B_pkg.sha256"
    if not zip_path.exists() or not sha_path.exists():
        ok = False
        lines.append("B_pkg.zip 或 B_pkg.sha256 还不存在。")
    else:
        token = sha_path.read_text(encoding="utf-8").split()[0]
        digest = _sha(zip_path)
        match = token == digest
        ok = ok and match
        lines.append(f"B_pkg.sha256 {'一致' if match else '不一致'}：文件 {digest}，记录 {token}。")
    c0_zip = C0_OUT / "C0_pkg.zip"
    questions = (B_OUT / "QUESTIONS_B.md").read_text(encoding="utf-8") if (B_OUT / "QUESTIONS_B.md").exists() else ""
    stopped = "C0-smoke" in questions and "停止" in questions
    if c0_zip.exists():
        lines.append("C0_pkg.zip 存在。")
    elif stopped:
        lines.append("QUESTIONS_B.md 写明 B 在 C0-smoke 之前已停止。")
    else:
        ok = False
        lines.append("C0_pkg.zip 不存在，QUESTIONS_B.md 也没有写明在 C0-smoke 之前停止。")
    busy, gpu_text = _gpu_busy()
    if busy:
        ok = False
        lines.append(f"GPU 仍有计算进程：{gpu_text}")
    else:
        lines.append(gpu_text)
    return ok, lines

def _job(server, agg, step, seed, phase, diag, pred_sha="", proto_sha=""):
    token = step_token(step)
    folder = "tune" if phase == "tune" else "confirm"
    return {
        "run_id": f"{folder}_{server}_{agg}_{token}_s{seed}",
        "server": server,
        "agg": agg,
        "step": float(step),
        "step_token": token,
        "full_seed": int(seed),
        "end": 500,
        "phase": phase,
        "record_diag": bool(diag),
        "model": "smallcnn",
        "predictions_sha256": pred_sha,
        "protocol_sha256": proto_sha,
        "dest": str(OUT / folder / f"{server}_{agg}_{token}_s{seed}"),
    }

def load_pack(full_seed):
    sys.path.insert(0, str(CODE))
    import numpy as np
    import pv_lib as pv
    base = pv.load_base()
    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy")
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    y_pool = base["y_numpy"][np.flatnonzero(pool).astype(np.int64)]
    saved = OUT / "splits" / f"partition_{int(full_seed)}.npz"
    preview = PREVIEW / "splits" / f"partition_{int(full_seed)}.npz"
    path = saved if saved.exists() else preview
    if path.exists():
        blob = np.load(path)
        clients = [blob[f"c{i}"] for i in range(100)]
    else:
        clients, _moved = pv.build_partition(y_pool, int(full_seed))
    return pv.preview_pack(base, val_idx, clients)

def save_partitions():
    sys.path.insert(0, str(CODE))
    import numpy as np
    import pv_lib as pv
    rows = []
    for seed in SEEDS_CONFIRM:
        base = pv.load_base()
        val_idx = np.load(PREVIEW / "splits" / "val_idx.npy")
        pool = np.ones(50000, dtype=bool)
        pool[val_idx] = False
        y_pool = base["y_numpy"][np.flatnonzero(pool).astype(np.int64)]
        clients, moved = pv.build_partition(y_pool, int(seed))
        dest = OUT / "splits"
        dest.mkdir(parents=True, exist_ok=True)
        payload = {f"c{i}": clients[i] for i in range(100)}
        counts = np.asarray([int(a.shape[0]) for a in clients], dtype=np.int64)
        payload["counts"] = counts
        np.savez_compressed(dest / f"partition_{seed}.npz", **payload)
        ks = [pv.k_of(int(n)) for n in counts.tolist()]
        ent = [pv.label_entropy(y_pool[clients[i]]) for i in range(100)]
        rows.append({
            "full_seed": int(seed),
            "n_min": int(counts.min()), "n_median": float(np.median(counts)), "n_max": int(counts.max()),
            "k_min": int(min(ks)), "k_median": float(np.median(ks)), "k_max": int(max(ks)),
            "entropy_median": float(np.median(ent)), "moved": int(moved),
        })
    import pandas as pd
    (OUT / "csv").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "csv" / "splits_stats.csv", index=False)
    return rows

def worker(qpath):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(CODE))
    import pandas as pd
    import mechA_lib as mech
    from train import configure_runtime, get_device

    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    dest = Path(job["dest"])
    if (dest / "DONE").exists() or (dest / "STOP").exists():
        return
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    job = dict(job)
    job["start_time"] = now()
    (dest / "spec.json").write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        if job["phase"] == "confirm":
            if _sha(OUT / "predictions_cls.json") != job.get("predictions_sha256"):
                raise SystemExit("predictions hash mismatch")
            if _sha(OUT / "protocol_constants_cls.json") != job.get("protocol_sha256"):
                raise SystemExit("protocol hash mismatch")
        configure_runtime()
        pack = load_pack(job["full_seed"])
        rows, clients, dround, ddenom, dlayer, _ties = mech.run_mecha(
            job, pack, get_device(), record_diag=bool(job["record_diag"]),
        )
        frame = pd.DataFrame(rows)
        if job["phase"] == "tune" and any("test" in name.lower() for name in frame.columns):
            raise RuntimeError("tune output contains a test column")
        frame.to_parquet(dest / "metrics.parquet", index=False)
        if job["record_diag"]:
            pd.DataFrame(clients).to_parquet(dest / "clients.parquet", index=False)
            tables = {"diag_round": dround, "diag_layer": dlayer}
            if job["server"] in mech.ADAM_DIAG:
                tables["diag_denom"] = ddenom
            for name, table in tables.items():
                out = pd.DataFrame(table)
                out.insert(0, "full_seed", int(job["full_seed"]))
                out.insert(0, "agg", job["agg"])
                out.insert(0, "server", job["server"])
                out.insert(0, "run_id", job["run_id"])
                out.to_csv(dest / f"{name}.csv", index=False)
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except mech.MechNan as exc:
        (dest / "STOP").write_text(f"nan or inf at round {exc.round_idx}\n", encoding="utf-8")
        print(f"STOP {job['run_id']} round {exc.round_idx}", flush=True)
        raise SystemExit(3)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)

def run_pool(jobs):
    pending = []
    for job in jobs:
        dest = Path(job["dest"])
        if (dest / "DONE").exists() or (dest / "STOP").exists():
            print(f"skip {job['run_id']}", flush=True)
            continue
        pending.append((job, 0))
    active = []
    finished = []
    while pending or active:
        while pending and len(active) < WIDTH:
            job, attempt = pending.pop(0)
            qpath = OUT / "queue" / f"{job['run_id']}.json"
            qpath.parent.mkdir(parents=True, exist_ok=True)
            qpath.write_text(json.dumps(job, ensure_ascii=False) + "\n", encoding="utf-8")
            if job["phase"] == "confirm" and not (OUT / "confirm_started.txt").exists():
                (OUT / "confirm_started.txt").write_text(now() + "\n", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "worker", str(qpath)],
                cwd=str(CODE),
            )
            active.append((job, proc, time.time(), attempt))
            print(f"start {job['run_id']}", flush=True)
        if not active:
            break
        time.sleep(2)
        still = []
        for job, proc, started, attempt in active:
            code = proc.poll()
            if code is None:
                still.append((job, proc, started, attempt))
                continue
            seconds = time.time() - started
            print(f"exit {job['run_id']} rc={code} seconds={seconds:.1f}", flush=True)
            if code == 0 or code == 3:
                finished.append((job, seconds))
                if code == 3:
                    NOTES.append(f"{job['run_id']}: {(Path(job['dest']) / 'STOP').read_text(encoding='utf-8').strip()}")
            elif attempt == 0 and not (Path(job["dest"]) / "STOP").exists():
                dest = Path(job["dest"])
                if dest.exists():
                    shutil.rmtree(dest)
                pending.append((job, 1))
            else:
                raise RuntimeError(f"{job['run_id']} failed twice")
        active = still
    return finished

def _val_outcome(path):
    import numpy as np
    import pandas as pd
    dest = Path(path).parent
    if (dest / "STOP").exists():
        return {"value": None, "unstable": True, "reason": (dest / "STOP").read_text(encoding="utf-8").strip()}
    frame = pd.read_parquet(path, columns=["round", "val_acc"])
    rows = frame[frame["round"].isin(WINDOW)]
    if len(rows) != 10 or rows["val_acc"].isna().any() or not np.isfinite(rows["val_acc"]).all():
        raise RuntimeError(f"missing val window in {path}")
    value = float(rows["val_acc"].mean())
    at_end = float(rows.loc[rows["round"] == 500, "val_acc"].iloc[0])
    if at_end < 0.15:
        return {"value": value, "unstable": True, "reason": "round 500 val_acc < 0.15"}
    return {"value": value, "unstable": False, "reason": ""}

def _best(rows):
    stable = [row for row in rows if not row["unstable"] and row["mean"] is not None]
    if not stable:
        return None
    return sorted(stable, key=lambda row: (-row["mean"], float(row["token"])))[0]

def _direction(rows):
    best = _best(rows)
    if best is None:
        return None
    ordered = sorted(rows, key=lambda row: float(row["token"]))
    if best["token"] == ordered[0]["token"]:
        return "low"
    if best["token"] == ordered[-1]["token"]:
        return "high"
    return ""

def _tune_row(server, agg, token):
    import numpy as np
    stats = []
    reasons = []
    for seed in SEEDS_TUNE:
        dest = OUT / "tune" / f"{server}_{agg}_{token}_s{seed}"
        if not ((dest / "DONE").exists() or (dest / "STOP").exists()):
            raise RuntimeError(f"missing tune result {dest}")
        outcome = _val_outcome(dest / "metrics.parquet")
        stats.append(outcome)
        if outcome["reason"]:
            reasons.append(outcome["reason"])
    unstable = any(item["unstable"] for item in stats)
    return {
        "token": token,
        "v7001": stats[0]["value"],
        "v7002": stats[1]["value"],
        "mean": None if unstable else float(np.mean([item["value"] for item in stats])),
        "unstable": unstable,
        "reason": "；".join(reasons),
    }

def locked_steps():
    payload = json.loads(A_PROTOCOL.read_text(encoding="utf-8"))
    found = {}
    for item in payload["steps"]:
        key = (item["server"], item["agg"])
        if key in LOCKED:
            found[key] = item["step_token"]
    if found != LOCKED:
        raise RuntimeError(f"A locked steps do not match the cls spec: {found}")
    return {key: float(token) for key, token in LOCKED.items()}

def tune(locked):
    import numpy as np
    cells = []
    jobs = []
    for server in HYBRIDS:
        for agg in ("umean", "cwmed"):
            tokens = [step_token(value) for value in GRID]
            cells.append({"server": server, "agg": agg, "tokens": tokens, "extensions": 0})
            for token in tokens:
                for seed in SEEDS_TUNE:
                    jobs.append(_job(server, agg, float(token), seed, "tune", False))
    if not (OUT / "ETA.md").exists():
        timed = run_pool(jobs[:3])
        samples = [seconds for _job_item, seconds in timed if seconds]
        if len(samples) >= 3:
            mean = float(np.mean(samples[:3]))
            lines = [
                "# ETA", "",
                f"前 3 个调参 run 用时（秒）：{', '.join(f'{v:.1f}' for v in samples[:3])}。平均 {mean:.1f}。",
                "",
                "下面按 N=3、不含补档估计。",
                f"- 调参：48 个 run，约 {48 * mean / WIDTH / 3600.0:.2f} 小时。",
                f"- 确认：96 个 run，约 {96 * mean / WIDTH / 3600.0:.2f} 小时。",
            ]
            (OUT / "ETA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        run_pool(jobs[3:])
    else:
        run_pool(jobs)
    while True:
        extra = []
        growing = False
        for cell in cells:
            rows = [_tune_row(cell["server"], cell["agg"], token) for token in cell["tokens"]]
            cell["rows"] = rows
            direction = _direction(rows)
            if direction in ("low", "high") and cell["extensions"] < 2 and _best(rows) is not None:
                new_value = float(_best(rows)["token"]) / 2.0 if direction == "low" else float(_best(rows)["token"]) * 2.0
                token = step_token(new_value)
                if token not in cell["tokens"]:
                    cell["tokens"].append(token)
                    cell["extensions"] += 1
                    growing = True
                    for seed in SEEDS_TUNE:
                        extra.append(_job(cell["server"], cell["agg"], new_value, seed, "tune", False))
        if not growing:
            break
        run_pool(extra)
    selection = []
    for cell in cells:
        rows = [_tune_row(cell["server"], cell["agg"], token) for token in cell["tokens"]]
        chosen = _best(rows)
        if chosen is None:
            raise RuntimeError(f"{cell['server']} {cell['agg']} 全部失稳")
        selection.append({
            "server": cell["server"],
            "agg": cell["agg"],
            "rows": rows,
            "chosen": chosen["token"],
            "extensions": cell["extensions"],
            "unresolved": _direction(rows) != "",
        })
    (OUT / "selection_cls.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return selection

def write_predictions():
    text = SPEC.read_text(encoding="utf-8")
    parts = [
        _section(text, "## 1. 绝对不能做的事", "## 2. 何时开始"),
        _section(text, "## 3. 服务器优化器", "## 4. 代码与测试"),
        _section(text, "## 5. 调参", "## 6. 预登记与锁参"),
        _section(text, "## 7. 确认", "## 8. 统计判据"),
        _section(text, "## 8. 统计判据", "## 9. 报告"),
    ]
    body = "\n".join(parts)
    payload = {"written_at": now(), "sha256": _sha_text(body), "text": body}
    path = OUT / "predictions_cls.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return _sha(path)

def write_protocol(locked, selection):
    steps = []
    for server in ("S0", "C", "L"):
        for agg in ("umean", "cwmed"):
            token = LOCKED[(server, agg)]
            steps.append({
                "server": server, "agg": agg, "step_token": token, "step": float(token),
                "extended": False, "unresolved": False, "unstable": False,
                "source": "out/mechA/protocol_constants_mechA.json",
            })
    by_key = {(item["server"], item["agg"]): item for item in selection}
    for server in HYBRIDS:
        for agg in ("umean", "cwmed"):
            item = by_key[(server, agg)]
            unstable = any(row["unstable"] for row in item["rows"])
            steps.append({
                "server": server, "agg": agg, "step_token": item["chosen"], "step": float(item["chosen"]),
                "extended": item["extensions"] > 0, "unresolved": item["unresolved"],
                "unstable": unstable, "source": "out/cls/selection_cls.json",
            })
    payload = {"written_at": now(), "steps": steps}
    path = OUT / "protocol_constants_cls.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return _sha(path), steps

def confirm(pred_sha, proto_sha, steps):
    save_partitions()
    jobs = []
    for item in steps:
        for seed in SEEDS_CONFIRM:
            jobs.append(_job(item["server"], item["agg"], item["step"], seed, "confirm", True, pred_sha, proto_sha))
    run_pool(jobs)
    return jobs

def _confirm_ok(jobs):
    for job in jobs:
        dest = Path(job["dest"])
        if not (dest / "DONE").exists() or (dest / "DONE").read_text(encoding="utf-8").strip() != "ok":
            return False
        if not (dest / "clients.parquet").exists():
            return False
    return True

def assemble(jobs):
    import pandas as pd
    csv_dir = OUT / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    tune_jobs = []
    tune_root = OUT / "tune"
    if tune_root.exists():
        for spec_path in tune_root.glob("*/spec.json"):
            tune_jobs.append(json.loads(spec_path.read_text(encoding="utf-8")))
    jobs = list(tune_jobs) + list(jobs)
    runs = []
    metrics = []
    clients = []
    drounds = []
    dlayers = []
    for job in jobs:
        dest = Path(job["dest"])
        if not (dest / "metrics.parquet").exists():
            continue
        frame = pd.read_parquet(dest / "metrics.parquet")
        frame.insert(0, "full_seed", int(job["full_seed"]))
        frame.insert(0, "agg", job["agg"])
        frame.insert(0, "server", job["server"])
        frame.insert(0, "phase", job["phase"])
        frame.insert(0, "run_id", job["run_id"])
        metrics.append(frame)
        runs.append({
            "run_id": job["run_id"], "phase": job["phase"], "server": job["server"],
            "agg": job["agg"], "step_token": job["step_token"], "full_seed": job["full_seed"],
            "status": "STOP" if (dest / "STOP").exists() else "DONE",
        })
        if (dest / "clients.parquet").exists():
            clients.append(pd.read_parquet(dest / "clients.parquet"))
        for name, bucket in (("diag_round", drounds), ("diag_layer", dlayers)):
            path = dest / f"{name}.csv"
            if path.exists():
                bucket.append(pd.read_csv(path))
    pd.DataFrame(runs).to_csv(csv_dir / "runs.csv", index=False)
    if metrics:
        pd.concat(metrics, ignore_index=True).to_csv(csv_dir / "metrics.csv", index=False)
    if clients:
        all_clients = pd.concat(clients, ignore_index=True)
        all_clients.to_csv(csv_dir / "clients.csv", index=False)
        if "full_seed" in all_clients.columns:
            for seed, group in all_clients.groupby("full_seed"):
                group.to_csv(csv_dir / f"clients_{int(seed)}.csv", index=False)
    if drounds:
        pd.concat(drounds, ignore_index=True).to_csv(csv_dir / "diag_round.csv", index=False)
    if dlayers:
        pd.concat(dlayers, ignore_index=True).to_csv(csv_dir / "diag_layer.csv", index=False)

def pack():
    smoke_root = OUT / "_smoke"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    smoke_code = smoke_root / "code"
    smoke_code.mkdir(parents=True)
    for path in CODE.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(CODE)
        if rel.parts[0] in {"data", "out", "__pycache__"} or "__pycache__" in rel.parts:
            continue
        target = smoke_code / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(smoke_code / "data"), str(PROJECT / "data")], check=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    proc = subprocess.run([sys.executable, "-u", "smoke.py"], cwd=str(smoke_code), capture_output=True, text=True, env=env)
    (OUT / "smoke_out.txt").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if "SMOKE_OK" not in proc.stdout:
        raise RuntimeError("smoke.py did not print SMOKE_OK")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (OUT / "pip_freeze.txt").write_text(freeze.stdout, encoding="utf-8")
    zip_path = OUT / "cls_pkg.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in CODE.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(CODE)
            if rel.parts[0] in {"data", "out", "__pycache__"} or "__pycache__" in rel.parts:
                continue
            handle.write(path, Path("code_cls") / rel)
        for name in (
            "CLS_REPORT.md", "START.md", "QUESTIONS_cls.md", "predictions_cls.json",
            "protocol_constants_cls.json", "ETA.md", "pip_freeze.txt", "tests_cls_cpu.json",
            "tests_cls_gpu.json", "selection_cls.json",
        ):
            src = OUT / name
            if src.exists():
                handle.write(src, Path("cls") / name)
        csv_dir = OUT / "csv"
        if csv_dir.exists():
            for src in csv_dir.glob("*.csv"):
                handle.write(src, Path("cls") / "csv" / src.name)
    digest = _sha(zip_path)
    (OUT / "cls_pkg.sha256").write_text(f"{digest}  cls_pkg.zip\n", encoding="utf-8")
    report = OUT / "CLS_REPORT.md"
    if report.exists():
        text = report.read_text(encoding="utf-8")
        if "cls_pkg.sha256" not in text:
            report.write_text(text.rstrip() + f"\n\n打包 sha256：{digest}。打包前的报告没有这一行。\n", encoding="utf-8")
    for name in ("CLS_REPORT.md", "cls_pkg.zip"):
        src = OUT / name
        if src.exists():
            shutil.copy2(src, DESKTOP / name)
    print(digest, flush=True)

def _questions(text):
    (OUT / "QUESTIONS_cls.md").write_text(text + "\n", encoding="utf-8")

def _cpu_tests():
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = subprocess.run(
        [sys.executable, "-u", str(CODE / "tests" / "test_cls.py"), "--with-z3"],
        cwd=str(CODE), env=env,
    )
    return proc.returncode == 0

def _gpu_tests():
    env = os.environ.copy()
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = subprocess.run(
        [sys.executable, "-u", str(CODE / "tests" / "test_cls_gpu.py")],
        cwd=str(CODE), env=env,
    )
    return proc.returncode == 0

def _main():
    if len(sys.argv) >= 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
        return
    if len(sys.argv) < 2 or sys.argv[1] != "start":
        print("cls is not started", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "cls_pkg.zip").exists() and (OUT / "CLS_REPORT.md").exists():
        print("cls already packed", flush=True)
        return
    if _other_runner():
        print("cls runner already active", flush=True)
        return
    ready, lines = start_ready()
    if not ready:
        print("NOT READY", flush=True)
        print("\n".join(lines), flush=True)
        return
    (OUT / "runner.pid").write_text(str(os.getpid()), encoding="utf-8")
    (OUT / "START.md").write_text(
        "# START\n\n" + f"开始时间：{now()}\n\n" + "\n".join(f"- {line}" for line in lines) + "\n",
        encoding="utf-8",
    )
    print("START", flush=True)
    try:
        if not _cpu_tests() or not _gpu_tests():
            _questions("Z1–Z5 或 X1–X5 没有全部通过，训练没有开始。")
            raise RuntimeError("tests failed")
        locked = locked_steps()
        if not (OUT / "protocol_constants_cls.json").exists():
            selection = tune(locked)
            pred_sha = write_predictions()
            proto_sha, steps = write_protocol(locked, selection)
        else:
            pred_sha = _sha(OUT / "predictions_cls.json")
            proto_sha = _sha(OUT / "protocol_constants_cls.json")
            steps = json.loads((OUT / "protocol_constants_cls.json").read_text(encoding="utf-8"))["steps"]
        jobs = confirm(pred_sha, proto_sha, steps)
        ok = _confirm_ok(jobs)
        assemble(jobs)
        if ok:
            import cls_report
            cls_report.write_report()
            if not (OUT / "QUESTIONS_cls.md").exists():
                _questions("没有")
        else:
            _questions("确认阶段有 run 停止，没有重跑，也没有做 n 的汇总。\n" + "\n".join(NOTES))
            (OUT / "CLS_REPORT.md").write_text(
                "确认 run 没有全部完成，因此没有汇总。\n\n" + "\n".join(NOTES) + "\n",
                encoding="utf-8",
            )
        pack()
    except Exception as exc:
        if not (OUT / "QUESTIONS_cls.md").exists():
            _questions(f"停在：{exc}")
        if not (OUT / "CLS_REPORT.md").exists():
            (OUT / "CLS_REPORT.md").write_text(f"停在：{exc}\n", encoding="utf-8")
        try:
            pack()
        except Exception:
            traceback.print_exc()
        raise

if __name__ == "__main__":
    _main()
