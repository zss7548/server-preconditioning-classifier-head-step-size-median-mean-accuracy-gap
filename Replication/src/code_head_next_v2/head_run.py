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
OUT = PROJECT / "out" / "head_next"
PREVIEW = PROJECT / "out" / "preview"
CLS = PROJECT / "out" / "cls"
B_OUT = PROJECT / "out" / "B"
A_OUT = PROJECT / "out" / "mechA"
SPEC_DOC = Path(__file__).resolve().parent / "config.yaml"
DESKTOP = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=8))
WIDTH = 1

CNN_MAIN = [
    ("umean", 0.00125),
    ("cwmed", 0.0025),
]
RN_MAIN = [
    ("umean", 0.005),
    ("cwmed", 0.005),
]
TUNE = [
    ("N_head_tensornorm", "smallcnn", 0.01, "umean", (0.000625, 0.00125, 0.0025)),
    ("N_head_tensornorm", "smallcnn", 0.01, "cwmed", (0.00125, 0.0025, 0.005)),
    ("H_head_rn", "rn8gn", 0.2, "umean", (0.0025, 0.005, 0.01)),
    ("H_head_rn", "rn8gn", 0.2, "cwmed", (0.0025, 0.005, 0.01)),
]
SEEDS_CNN = tuple(range(7501, 7509))
SEEDS_RN = tuple(range(7401, 7411))
SEEDS_TUNE = (7001, 7002)
WINDOW = list(range(410, 501, 10))

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def step_token(value):
    return format(float(value), ".10g")

def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _job(server, model, local_lr, agg, step, seed, phase):
    token = step_token(step)
    folder = "tune" if phase == "tune" else "main"
    run_id = f"{folder}_{server}_{model}_{agg}_{token}_s{seed}"
    return {
        "run_id": run_id,
        "server": server,
        "model": model,
        "agg": agg,
        "step": float(step),
        "step_token": token,
        "local_lr": float(local_lr),
        "full_seed": int(seed),
        "end": 500,
        "phase": phase,
        "record_diag": phase == "confirm",
        "dest": str(OUT / folder / f"{server}_{agg}_{token}_s{seed}"),
    }

def planned_jobs():
    jobs = []
    for seed in (7501,):
        for agg, step in CNN_MAIN:
            jobs.append(_job("N_head_tensornorm", "smallcnn", 0.01, agg, step, seed, "confirm"))
    for seed in (7401,):
        for agg, step in RN_MAIN:
            jobs.append(_job("H_head_rn", "rn8gn", 0.2, agg, step, seed, "confirm"))
    for seed in SEEDS_CNN:
        if seed == 7501:
            continue
        for agg, step in CNN_MAIN:
            jobs.append(_job("N_head_tensornorm", "smallcnn", 0.01, agg, step, seed, "confirm"))
    for seed in SEEDS_RN:
        if seed == 7401:
            continue
        for agg, step in RN_MAIN:
            jobs.append(_job("H_head_rn", "rn8gn", 0.2, agg, step, seed, "confirm"))
    for server, model, lr, agg, grid in TUNE:
        for step in grid:
            for seed in SEEDS_TUNE:
                jobs.append(_job(server, model, lr, agg, step, seed, "tune"))
    return jobs

def _assert_imports():
    import mechA_lib
    import model
    import phaseE_lib
    import pv_lib
    for module in (mechA_lib, model, phaseE_lib, pv_lib):
        parent = Path(module.__file__).resolve().parent
        if parent != CODE:
            raise RuntimeError(f"{module.__name__} loaded from {parent}")

def _gpu_training_pids():
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return ["nvidia-smi failed"]
    me = str(os.getpid())
    found = []
    for line in proc.stdout.splitlines():
        if "python" not in line.lower():
            continue
        pid = line.split(",")[0].strip()
        if pid != me:
            found.append(line.strip())
    return found

def worker(qpath):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(CODE))
    _assert_imports()
    import pandas as pd
    import mechA_lib as mech
    from train import configure_runtime, get_device
    from head_run import load_pack

    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    dest = Path(job["dest"])
    if (dest / "DONE").exists():
        print(f"skip {job['run_id']}", flush=True)
        return
    if (dest / "STOP").exists() or (dest / "FAILED").exists():
        print(f"keep {job['run_id']}", flush=True)
        return
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"partial directory left in place: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    job = dict(job)
    job["start_time"] = now()
    (dest / "spec.json").write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        configure_runtime()
        pack = load_pack(job["full_seed"])
        rows, clients, dround, _dd, dlayer, _ties = mech.run_mecha(
            job, pack, get_device(), record_diag=bool(job["record_diag"]),
        )
        frame = pd.DataFrame(rows)
        if job["phase"] == "tune" and any("test" in name.lower() for name in frame.columns):
            raise RuntimeError("tune output contains a test column")
        if frame["round"].duplicated().any() or not frame["probe_loss"].map(lambda v: v == v).all():
            raise RuntimeError("metrics failed integrity check")
        frame.to_parquet(dest / "metrics.parquet", index=False)
        client_frame = pd.DataFrame(clients)
        for key in ("run_id", "server", "agg", "full_seed", "phase"):
            client_frame.insert(0, key, job[key] if key != "full_seed" else int(job[key]))
        client_frame.to_parquet(dest / "clients.parquet", index=False)
        if job["record_diag"]:
            for name, table in (("diag_round", dround), ("diag_layer", dlayer)):
                out = pd.DataFrame(table)
                out.insert(0, "full_seed", int(job["full_seed"]))
                out.insert(0, "agg", job["agg"])
                out.insert(0, "server", job["server"])
                out.insert(0, "run_id", job["run_id"])
                out.to_csv(dest / f"{name}.csv", index=False)
            if "record_kind" in pd.DataFrame(dlayer).columns:
                head = pd.DataFrame(dlayer)
                head = head[head["record_kind"] == "head"] if "record_kind" in head.columns else head.iloc[0:0]
                head.to_csv(dest / "diag_head.csv", index=False)
        (dest / "elapsed.txt").write_text(job.get("start_time", "") + "\n", encoding="utf-8")
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except mech.HeadStop as exc:
        (dest / "STOP").write_text(f"{exc.detail}\n", encoding="utf-8")
        print(f"STOP {job['run_id']} {exc.detail}", flush=True)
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

def load_pack(full_seed):
    sys.path.insert(0, str(CODE))
    import numpy as np
    import pv_lib as pv
    base = pv.load_base()
    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy")
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    y_pool = base["y_numpy"][np.flatnonzero(pool).astype(np.int64)]
    saved = _partition_path(int(full_seed))
    if saved is None:
        clients, _moved = pv.build_partition(y_pool, int(full_seed))
    else:
        blob = np.load(saved)
        clients = [blob[f"c{i}"] for i in range(100)]
    return pv.preview_pack(base, val_idx, clients)

def _partition_path(seed):
    for folder in (CLS / "splits", B_OUT / "splits", PREVIEW / "splits", A_OUT / "splits"):
        path = folder / f"partition_{int(seed)}.npz"
        if path.exists():
            return path
    return None

def _pause():
    return (OUT / "PAUSE_NEW_JOBS").exists()

def _yield():
    return (OUT / "YIELD_GPU").exists()

def run_pool(jobs):
    pending = [(job, 0) for job in jobs]
    finished = []
    stopped_servers = set()
    while pending:
        if _pause() or _yield():
            print("hold new jobs", flush=True)
            while _pause() or _yield():
                time.sleep(10)
        if _gpu_training_pids():
            print("other python gpu process present; waiting", flush=True)
            while _gpu_training_pids():
                time.sleep(20)
        job, attempt = pending.pop(0)
        if job["server"] in stopped_servers:
            print(f"block {job['run_id']}", flush=True)
            continue
        dest = Path(job["dest"])
        if (dest / "DONE").exists():
            print(f"skip {job['run_id']}", flush=True)
            finished.append((job, 0.0))
            continue
        if (dest / "STOP").exists() or (dest / "FAILED").exists():
            print(f"keep {job['run_id']}", flush=True)
            continue
        qpath = OUT / "queue" / f"{job['run_id']}.json"
        qpath.parent.mkdir(parents=True, exist_ok=True)
        qpath.write_text(json.dumps(job, ensure_ascii=False) + "\n", encoding="utf-8")
        started = time.time()
        print(f"start {job['run_id']}", flush=True)
        proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "worker", str(qpath)], cwd=str(CODE))
        code = proc.wait()
        seconds = time.time() - started
        print(f"exit {job['run_id']} rc={code} seconds={seconds:.1f}", flush=True)
        if code == 0 or code == 3:
            finished.append((job, seconds))
            _note_time(job, seconds)
            if code == 3:
                stopped_servers.add(job["server"])
        elif attempt == 0 and not (dest / "STOP").exists():
            if (dest / "FAILED").exists():
                (dest / "FAILED").unlink()
            pending.insert(0, (job, 1))
        else:
            raise RuntimeError(f"{job['run_id']} failed")
    return finished

def _note_time(job, seconds):
    if seconds <= 0:
        return
    path = OUT / "timings.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"run_id": job["run_id"], "model": job["model"], "seconds": seconds}) + "\n")
    _write_eta()

def _write_eta():
    lines = []
    path = OUT / "timings.jsonl"
    if not path.exists():
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    text = ["# ETA", ""]
    for model in ("smallcnn", "rn8gn"):
        samples = [row["seconds"] for row in rows if row["model"] == model][:3]
        if len(samples) < 3:
            text.append(f"- {model}：已完成计时 {len(samples)} / 3。")
            continue
        mean = sum(samples) / len(samples)
        text.append(f"- {model} 前 3 个正式 run 秒数：{', '.join(f'{v:.1f}' for v in samples)}。平均 {mean:.1f}。")
    (OUT / "ETA.md").write_text("\n".join(text) + "\n", encoding="utf-8")

def cpu_checks():
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = subprocess.run([sys.executable, "-u", str(CODE / "tests" / "test_head.py")], cwd=str(CODE), env=env)
    return proc.returncode == 0

def _probe(server, model, local_lr, agg, step, seed, diag, end=2):
    sys.path.insert(0, str(CODE))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import pandas as pd
    import torch
    import mechA_lib as mech
    from train import configure_runtime, get_device
    configure_runtime()
    spec = {
        "run_id": f"smoke_{server}_{agg}",
        "server": server,
        "model": model,
        "agg": agg,
        "step": float(step),
        "local_lr": float(local_lr),
        "full_seed": int(seed),
        "end": int(end),
        "phase": "tune",
    }
    rows, *_rest = mech.run_mecha(spec, load_pack(seed), get_device(), record_diag=diag)
    frame = pd.DataFrame(rows)
    if any("test" in name.lower() for name in frame.columns):
        raise RuntimeError("smoke tune leaked a test column")
    return frame

def _saved_probe(path):
    import pandas as pd
    frame = pd.read_parquet(path, columns=["round", "probe_loss"])
    return frame[frame["round"] <= 2]["probe_loss"].to_numpy()

def _tune_isolation():
    sys.path.insert(0, str(CODE))
    import mechA_lib as mech
    from train import configure_runtime, get_device

    class Watch:
        def __init__(self, pack):
            object.__setattr__(self, "_pack", pack)

        def __getattr__(self, name):
            if name in ("x_test", "y_test"):
                raise RuntimeError("tune read the test set")
            return getattr(object.__getattribute__(self, "_pack"), name)

        def __setattr__(self, name, value):
            if name in ("x_test", "y_test"):
                if value is not None:
                    raise RuntimeError("tune stored the test set")
                object.__setattr__(self, name, None)
                return
            setattr(object.__getattribute__(self, "_pack"), name, value)

    configure_runtime()
    spec = {
        "run_id": "tune_isolation",
        "server": "N_head_tensornorm",
        "model": "smallcnn",
        "agg": "umean",
        "step": 0.00125,
        "local_lr": 0.01,
        "full_seed": 7501,
        "end": 0,
        "phase": "tune",
    }
    rows, *_rest = mech.run_mecha(spec, Watch(load_pack(7501)), get_device(), record_diag=False)
    names = set(rows[0])
    if any("test" in name.lower() for name in names):
        raise RuntimeError(f"tune schema contains a test column: {sorted(names)}")

def smoke():
    rounds = 0
    notes = [
        "prior attempt counted 24 rounds because diagnostic-off was trained a second time and stopped before the comparison; those arrays were not saved",
    ]
    saved_off = {}
    pairs = [
        ("N_head_tensornorm", "smallcnn", 0.01, "umean", 0.00125, 7501),
        ("N_head_tensornorm", "smallcnn", 0.01, "cwmed", 0.0025, 7501),
        ("H_head_rn", "rn8gn", 0.2, "umean", 0.005, 7401),
        ("H_head_rn", "rn8gn", 0.2, "cwmed", 0.005, 7401),
    ]
    for server, model, lr, agg, step, seed in pairs:
        frame = _probe(server, model, lr, agg, step, seed, False, 2)
        rounds += 2
        saved_off[(server, agg)] = frame
        if not frame["probe_loss"].map(float).map(lambda v: v == v).all():
            raise RuntimeError(f"smoke nonfinite {server} {agg}")
        notes.append(f"{server} {agg} smoke finite")
    replays = [
        ("C", "smallcnn", 0.01, "cwmed", 0.0025, 7301, A_OUT / "confirm" / "C_cwmed_0.0025_s7301" / "metrics.parquet"),
        ("L", "smallcnn", 0.01, "cwmed", 0.0025, 7301, A_OUT / "confirm" / "L_cwmed_0.0025_s7301" / "metrics.parquet"),
        ("C", "rn8gn", 0.2, "cwmed", 0.005, 7401, B_OUT / "confirm" / "C_cwmed_0.005_s7401" / "metrics.parquet"),
        ("L", "rn8gn", 0.2, "cwmed", 0.005, 7401, B_OUT / "confirm" / "L_cwmed_0.005_s7401" / "metrics.parquet"),
    ]
    for server, model, lr, agg, step, seed, path in replays:
        if not path.exists():
            notes.append(f"BLOCK {model} {server} {agg}: missing historical probe {path.name}")
            continue
        got = _probe(server, model, lr, agg, step, seed, False, 2)
        rounds += 2
        saved = _saved_probe(path)
        same = got["probe_loss"].to_numpy().shape == saved.shape and bool((got["probe_loss"].to_numpy() == saved).all())
        notes.append(f"replay {model} {server} {agg} {'PASS' if same else 'FAIL'}")
        if not same:
            raise RuntimeError(f"replay mismatch {model} {server}")
    on = _probe("N_head_tensornorm", "smallcnn", 0.01, "umean", 0.00125, 7501, True, 2)
    rounds += 2
    rn_on = _probe("H_head_rn", "rn8gn", 0.2, "umean", 0.005, 7401, True, 2)
    rounds += 2
    _tune_isolation()
    notes.append("tune isolation PASS")
    if rounds != 20:
        raise RuntimeError(f"smoke used {rounds} rounds")
    off = saved_off[("N_head_tensornorm", "umean")]
    rn_off = saved_off[("H_head_rn", "umean")]
    same_cnn = bool((on["probe_loss"].to_numpy() == off["probe_loss"].to_numpy()).all())
    same_rn = bool((rn_on["probe_loss"].to_numpy() == rn_off["probe_loss"].to_numpy()).all())
    notes.append(f"diag cnn {'PASS' if same_cnn else 'FAIL'}")
    notes.append(f"diag rn {'PASS' if same_rn else 'FAIL'}")
    if not (same_cnn and same_rn):
        raise RuntimeError("diagnostic switch changed probe_loss")
    (OUT / "smoke_notes.txt").write_text("\n".join(notes) + f"\nrounds {rounds}\n", encoding="utf-8")
    print("SMOKE_OK", flush=True)
    return True

def write_inventory():
    sys.path.insert(0, str(CODE))
    import torch
    files = {}
    for path in CODE.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".md", ".yaml"}:
            files[str(path.relative_to(CODE))] = _sha(path)
    payload = {
        "written_at": now(),
        "project": str(PROJECT),
        "code": str(CODE),
        "output": str(OUT),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
        "v1_started": False,
        "baselines": {
            "cls_protocol": str(CLS / "protocol_constants_cls.json"),
            "b_protocol": str(B_OUT / "protocol_constants_B.json"),
            "cls_protocol_sha256": _sha(CLS / "protocol_constants_cls.json"),
            "b_protocol_sha256": _sha(B_OUT / "protocol_constants_B.json"),
            "val_idx_sha256": _sha(PREVIEW / "splits" / "val_idx.npy"),
        },
        "source_sha256": files,
        "errata_b_local_lr": {
            "actual": 0.2,
            "logged_constant": 0.01,
            "on_disk_clients_corrected": True,
            "original_package_sha256": "d2a2ff2cc2defb4e6fb4652cf6d1797d47e9707390b65c9837a207e1a3d2e2b9",
            "note": "B_pkg.zip still holds the pre-correction client table. out/B client files were corrected in place on request and were not repacked.",
        },
    }
    (OUT / "inventory.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def write_plan():
    jobs = planned_jobs()
    payload = {
        "written_at": now(),
        "new_runs": len(jobs),
        "hard_cap": 68,
        "width": WIDTH,
        "jobs": jobs,
        "reused": [
            {"role": "CNN L/C/H_fc2", "path": str(CLS / "confirm"), "seeds": list(SEEDS_CNN)},
            {"role": "RN L/C", "path": str(B_OUT / "confirm"), "seeds": list(SEEDS_RN)},
        ],
        "dormant_extensions": "one step beyond a boundary, at most one extension per method-aggregator cell",
    }
    (OUT / "RUN_PLAN.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "FIXED_CONFIGS.json").write_text(json.dumps({
        "written_at": now(),
        "cnn_main": {"server": "N_head_tensornorm", "local_lr": 0.01, "steps": CNN_MAIN, "seeds": list(SEEDS_CNN)},
        "rn_main": {"server": "H_head_rn", "local_lr": 0.2, "steps": RN_MAIN, "seeds": list(SEEDS_RN)},
        "tune_grids": [
            {"server": s, "model": m, "local_lr": lr, "agg": a, "grid": list(g)}
            for s, m, lr, a, g in TUNE
        ],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    protocol = (
        "# PROTOCOL\n\n"
        "探索性扩展，不是外部预注册，也不是新种子确认。\n\n"
        "CNN 首要比较是 D(H_fc2) - D(N)。RN 首要比较是 D(H_head_rn) - D(L)。\n"
        "窗口是第 410 到 500 轮里每隔 10 轮的测试准确率平均，单位 pp。\n"
        "固定主队列不由本轮调参结果改学习率。调参不加载测试集。\n"
        "边界最多向外扩一档。不自动跑调优后的测试矩阵。\n"
        f"新增完整 run {len(jobs)}，硬上限 68。并发 1。\n"
    )
    (OUT / "PROTOCOL.md").write_text(protocol, encoding="utf-8")
    (OUT / "EXPOSURE_LOG.md").write_text(
        "# EXPOSURE\n\n到写出本文件时，没有读取本轮新增主 run 的测试指标。历史基线的测试结果在设计本轮之前已经存在。\n",
        encoding="utf-8",
    )
    if not (OUT / "QUESTIONS_HEAD_NEXT.md").exists():
        (OUT / "QUESTIONS_HEAD_NEXT.md").write_text("没有\n", encoding="utf-8")

def status():
    jobs = planned_jobs()
    counts = {}
    for job in jobs:
        dest = Path(job["dest"])
        if (dest / "DONE").exists():
            key = "done"
        elif (dest / "STOP").exists():
            key = "stop"
        elif (dest / "FAILED").exists():
            key = "failed"
        else:
            key = "pending"
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"counts": counts, "planned": len(jobs), "pause": _pause(), "yield": _yield()}, ensure_ascii=False), flush=True)

def _main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) >= 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
        return
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "status":
        status()
        return
    if command == "pause":
        (OUT / "PAUSE_NEW_JOBS").write_text(now() + "\n", encoding="utf-8")
        print("PAUSE_NEW_JOBS", flush=True)
        return
    if command == "yield":
        (OUT / "YIELD_GPU").write_text(now() + "\n", encoding="utf-8")
        print("YIELD_GPU", flush=True)
        return
    if command == "resume":
        for name in ("PAUSE_NEW_JOBS", "YIELD_GPU"):
            path = OUT / name
            if path.exists():
                path.unlink()
        print("resumed", flush=True)
        return
    if command != "start":
        print("commands: start, status, pause, yield, resume", flush=True)
        return
    if not (OUT / "inventory.json").exists():
        write_inventory()
    if not cpu_checks():
        raise SystemExit("cpu checks failed")
    if not (OUT / "smoke_notes.txt").exists():
        smoke()
    if not (OUT / "RUN_PLAN.json").exists():
        write_plan()
        (OUT / "START.md").write_text(
            f"# START\n\n开始时间：{now()}\n\nGPU：一张 RTX 5060 Ti。并发 1。没有其他 python 训练进程。\nCPU 检查和 20 轮以内的 smoke 已通过。\n",
            encoding="utf-8",
        )
    run_pool(planned_jobs())
    print("QUEUE_DONE", flush=True)

if __name__ == "__main__":
    _main()
