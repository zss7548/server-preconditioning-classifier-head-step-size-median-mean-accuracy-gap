import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd

import mechA_lib as mech
import pv_lib as pv
from server import configure_runtime
from train import get_device

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "B"
PREVIEW = PROJECT / "out" / "preview"
SPEC = Path(__file__).resolve().parent / "config.yaml"
DESKTOP = Path(__file__).resolve().parent
WIDTH = 3
SEEDS_TUNE = (7001, 7002)
SEEDS_CONFIRM = tuple(range(7401, 7411))
WINDOW = list(range(410, 501, 10))
B0_GRID = (0.005, 0.01, 0.02, 0.05)
B1_GRIDS = {
    "S0": (0.25, 0.5, 1.0, 2.0),
    "C": (0.000625, 0.00125, 0.0025, 0.005),
    "L": (0.000625, 0.00125, 0.0025, 0.005),
    "G": (0.000625, 0.00125, 0.0025, 0.005),
    "S3": (0.000625, 0.00125, 0.0025, 0.005),
}
NOTES = []

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")

def step_token(value):
    return format(float(value), ".10g")

def _questions(text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "QUESTIONS_B.md").write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")

def _sha(path):
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()

def load_pack(full_seed):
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

def _job(folder, server, agg, step, seed, phase, local_lr, diag, pred_sha=None, protocol_sha=None):
    token = step_token(step)
    lr_token = step_token(local_lr)
    name = f"{server}_{agg}_{token}_s{seed}"
    if folder == "b0":
        name = f"lr{lr_token}_{name}"
    return {
        "run_id": f"{folder}_{name}",
        "dest": str(OUT / folder / name),
        "server": server, "agg": agg, "step": float(step), "step_token": token,
        "full_seed": int(seed), "end": 500, "phase": phase,
        "model": "rn8gn", "local_lr": float(local_lr), "local_lr_token": lr_token,
        "record_diag": bool(diag),
        "predictions_sha256": pred_sha, "protocol_sha256": protocol_sha,
    }

def worker():
    job = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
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
            if _sha(OUT / "predictions_B.json") != job.get("predictions_sha256"):
                raise SystemExit("predictions hash mismatch")
            if _sha(OUT / "protocol_constants_B.json") != job.get("protocol_sha256"):
                raise SystemExit("protocol hash mismatch")
        configure_runtime()
        pack = load_pack(job["full_seed"])
        rows, clients, dround, ddenom, dlayer, dtie = mech.run_mecha(
            job, pack, get_device(), record_diag=bool(job["record_diag"]),
        )
        frame = pd.DataFrame(rows)
        if job["phase"] == "tune" and any("test" in name.lower() for name in frame.columns):
            raise RuntimeError("tune output contains a test column")
        frame.to_parquet(dest / "metrics.parquet", index=False)
        if job["record_diag"]:
            pd.DataFrame(clients).to_parquet(dest / "clients.parquet", index=False)
            tables = {"diag_round": dround, "diag_layer": dlayer, "diag_ties": dtie}
            if job["server"] in ("C", "L", "G", "S3"):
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

def _mean(stats):
    unstable = any(item["unstable"] for item in stats)
    if unstable or any(item["value"] is None for item in stats):
        return None
    return float(np.mean([item["value"] for item in stats]))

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

def _section(text, start, end):
    return text[text.index(start):text.index(end)]

def write_eta(samples, n_servers):
    mean = float(np.mean(samples))
    batches = {
        "B0": 16,
        "B1": n_servers * 2 * 4 * 2,
        "B3": n_servers * 2 * 10,
    }
    lines = ["# ETA", "", f"前 3 个 B0 run 用时（秒）：{', '.join(f'{v:.1f}' for v in samples)}。平均 {mean:.1f}。", ""]
    lines.append("下面按 N=3、不含补档估计。")
    for name, count in batches.items():
        hours = count * mean / WIDTH / 3600.0
        lines.append(f"- {name}：{count} 个 run，约 {hours:.2f} 小时。")
    (OUT / "ETA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def b0(n_servers):
    jobs = []
    for lr in B0_GRID:
        for server, step in (("S0", 1.0), ("S3", 0.005)):
            for seed in SEEDS_TUNE:
                jobs.append(_job("b0", server, "umean", step, seed, "tune", lr, False))
    if not (OUT / "ETA.md").exists():
        timed = run_pool(jobs[:3])
        samples = [seconds for job, seconds in timed if (Path(job["dest"]) / "DONE").exists()]
        if len(samples) >= 3:
            write_eta(samples[:3], n_servers)
        run_pool(jobs[3:])
    else:
        run_pool(jobs)
    tokens = [step_token(value) for value in B0_GRID]
    extensions = 0
    while True:
        rows = [_b0_row(token) for token in tokens]
        if _best(rows) is None:
            raise RuntimeError("B0 全部本地学习率失稳")
        direction = _direction(rows)
        if direction == "" or extensions >= 2:
            break
        new_value = float(_best(rows)["token"]) / 2.0 if direction == "low" else float(_best(rows)["token"]) * 2.0
        token = step_token(new_value)
        if token not in tokens:
            tokens.append(token)
            extensions += 1
            extra = []
            for server, step in (("S0", 1.0), ("S3", 0.005)):
                for seed in SEEDS_TUNE:
                    extra.append(_job("b0", server, "umean", step, seed, "tune", new_value, False))
            run_pool(extra)
    rows = [_b0_row(token) for token in tokens]
    chosen = _best(rows)
    payload = {
        "cells": [{
            "kind": "b0", "rows": rows, "chosen": chosen["token"],
            "extensions": extensions, "unresolved": _direction(rows) != "",
        }]
    }
    (OUT / "selection_b0.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    local = {
        "local_lr": float(chosen["token"]),
        "local_lr_token": chosen["token"],
        "note": "这一步只用 umean 选本地学习率。",
        "unresolved": payload["cells"][0]["unresolved"],
        "extensions": extensions,
    }
    (OUT / "local_lr.json").write_text(json.dumps(local, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return local

def _b0_row(token):
    grouped = {7001: [], 7002: []}
    reasons = []
    for server in ("S0", "S3"):
        for seed in SEEDS_TUNE:
            dest = OUT / "b0" / f"lr{token}_{server}_umean_{step_token(1.0 if server == 'S0' else 0.005)}_s{seed}"
            if not ((dest / "DONE").exists() or (dest / "STOP").exists()):
                raise RuntimeError(f"missing B0 result {dest}")
            outcome = _val_outcome(dest / "metrics.parquet")
            grouped[seed].append(outcome)
            if outcome["reason"]:
                reasons.append(outcome["reason"])
    unstable = any(item["unstable"] for item in grouped[7001] + grouped[7002])
    return {
        "token": token,
        "v7001": _mean(grouped[7001]),
        "v7002": _mean(grouped[7002]),
        "mean": None if unstable else _mean(grouped[7001] + grouped[7002]),
        "unstable": unstable,
        "reason": "；".join(reasons),
    }

def b1(plan, local_lr):
    grid = dict(B1_GRIDS)
    grid["S1"] = tuple(plan["s1_grid"])
    cells = []
    jobs = []
    for server in plan["servers"]:
        for agg in ("umean", "cwmed"):
            tokens = [step_token(value) for value in grid[server]]
            cells.append({"server": server, "agg": agg, "tokens": tokens, "extensions": 0, "unresolved": False})
            for token in tokens:
                for seed in SEEDS_TUNE:
                    jobs.append(_job("b1", server, agg, float(token), seed, "tune", local_lr, False))
    run_pool(jobs)
    while True:
        extra = []
        for cell in cells:
            rows = [_b1_row(cell, token) for token in cell["tokens"]]
            cell["rows"] = rows
            if _best(rows) is None:
                raise RuntimeError(f"{cell['server']} {cell['agg']} 全部步长失稳")
            direction = _direction(rows)
            if direction == "":
                cell["unresolved"] = False
                continue
            if cell["extensions"] >= 2:
                cell["unresolved"] = True
                continue
            new_value = float(_best(rows)["token"]) / 2.0 if direction == "low" else float(_best(rows)["token"]) * 2.0
            token = step_token(new_value)
            if token not in cell["tokens"]:
                cell["tokens"].append(token)
                cell["extensions"] += 1
                for seed in SEEDS_TUNE:
                    extra.append(_job("b1", cell["server"], cell["agg"], new_value, seed, "tune", local_lr, False))
        if not extra:
            break
        run_pool(extra)
    for cell in cells:
        cell["rows"] = [_b1_row(cell, token) for token in cell["tokens"]]
        cell["chosen"] = _best(cell["rows"])["token"]
        cell["unresolved"] = _direction(cell["rows"]) != ""
    payload = {"cells": cells}
    (OUT / "selection_b1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload

def _b1_row(cell, token):
    stats = []
    for seed in SEEDS_TUNE:
        dest = OUT / "b1" / f"{cell['server']}_{cell['agg']}_{token}_s{seed}"
        if not ((dest / "DONE").exists() or (dest / "STOP").exists()):
            raise RuntimeError(f"missing B1 result {dest}")
        stats.append(_val_outcome(dest / "metrics.parquet"))
    unstable = any(item["unstable"] for item in stats)
    return {
        "token": token,
        "v7001": stats[0]["value"],
        "v7002": stats[1]["value"],
        "mean": None if unstable else (stats[0]["value"] + stats[1]["value"]) / 2.0,
        "unstable": unstable,
        "reason": "；".join(item["reason"] for item in stats if item["reason"]),
    }

def write_predictions(local_lr):
    source = SPEC.read_text(encoding="utf-8")
    payload = {
        "sections": {
            "1": _section(source, "## 1. 绝对不能做的事", "## 2. B-gate"),
            "3": _section(source, "## 3. 新架构", "## 4. B-dev"),
            "6": _section(source, "## 6. B1：服务器步长调参", "## 7. B2"),
            "8": _section(source, "## 8. B3：确认", "## 9. C0"),
            "10": _section(source, "## 10. B 的统计判据", "## 11. B4"),
        },
        "B_PLAN": json.loads((OUT / "B_PLAN.json").read_text(encoding="utf-8")),
        "local_lr": local_lr,
    }
    path = OUT / "predictions_B.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = {"sha256": _sha(path), "written_at": now()}
    (OUT / "predictions_B.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta["sha256"]

def write_protocol(selection, local_lr):
    steps = []
    for cell in selection["cells"]:
        steps.append({
            "server": cell["server"], "agg": cell["agg"], "step_token": cell["chosen"],
            "step": float(cell["chosen"]), "extended": int(cell["extensions"]) > 0,
            "unresolved": bool(cell["unresolved"]),
            "unstable": any(row["unstable"] for row in cell["rows"]),
            "local_lr_token": local_lr["local_lr_token"],
            "source": "out/B/selection_b1.json",
        })
    path = OUT / "protocol_constants_B.json"
    path.write_text(json.dumps({"written_at": now(), "steps": steps}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = {"sha256": _sha(path), "written_at": now()}
    (OUT / "protocol_constants_B.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta["sha256"]

def save_partition(seed):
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
    return {
        "full_seed": int(seed),
        "n_min": int(counts.min()), "n_median": float(np.median(counts)), "n_max": int(counts.max()),
        "k_min": int(min(ks)), "k_median": float(np.median(ks)), "k_max": int(max(ks)),
        "entropy_median": float(np.median(ent)), "moved": int(moved),
    }

def confirm_jobs(local_lr, pred_sha, protocol_sha):
    protocol = json.loads((OUT / "protocol_constants_B.json").read_text(encoding="utf-8"))
    jobs = []
    for row in protocol["steps"]:
        for seed in SEEDS_CONFIRM:
            jobs.append(_job(
                "confirm", row["server"], row["agg"], row["step"], seed, "confirm",
                local_lr["local_lr"], True, pred_sha, protocol_sha,
            ))
    return jobs

def assemble_csv():
    csv_dir = OUT / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    run_rows = []
    metric_rows = []
    for phase, folder in (("b0", "b0"), ("b1", "b1"), ("confirm", "confirm")):
        root = OUT / folder
        if not root.exists():
            continue
        for path in sorted(p for p in root.iterdir() if p.is_dir()):
            spec_path = path / "spec.json"
            if not spec_path.exists():
                continue
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if (path / "DONE").exists():
                status = "ok"
            elif (path / "STOP").exists():
                status = "stopped"
            else:
                status = "missing"
            run_rows.append({
                "run_id": spec["run_id"], "server": spec["server"], "agg": spec["agg"],
                "step": spec["step"], "local_lr": spec.get("local_lr"),
                "full_seed": spec["full_seed"], "phase": phase,
                "R": spec["end"], "status": status, "start_time": spec.get("start_time", ""),
            })
            metrics = path / "metrics.parquet"
            if not metrics.exists():
                continue
            frame = pd.read_parquet(metrics)
            if phase != "confirm" and any("test" in name.lower() for name in frame.columns):
                raise RuntimeError(f"tune file has a test column: {metrics}")
            part = frame[(frame["round"] > 0) & (frame["round"] % 10 == 0)]
            for record in part.itertuples(index=False):
                item = {
                    "run_id": spec["run_id"], "round": int(record.round),
                    "val_acc": record.val_acc, "val_loss": record.val_loss,
                    "probe_loss": record.probe_loss,
                }
                if phase == "confirm":
                    item["test_acc"] = record.test_acc
                    item["test_loss"] = record.test_loss
                metric_rows.append(item)
    pd.DataFrame(run_rows).to_csv(csv_dir / "runs.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(csv_dir / "metrics.csv", index=False)
    for name in ("diag_round", "diag_denom", "diag_layer", "diag_ties"):
        frames = list((OUT / "confirm").glob(f"*/{name}.csv")) if (OUT / "confirm").exists() else []
        if frames:
            pd.concat([pd.read_csv(path) for path in frames], ignore_index=True).to_csv(csv_dir / f"{name}.csv", index=False)
    grouped = {}
    if (OUT / "confirm").exists():
        for path in (OUT / "confirm").iterdir():
            if path.is_dir() and (path / "clients.parquet").exists():
                spec = json.loads((path / "spec.json").read_text(encoding="utf-8"))
                grouped.setdefault(int(spec["full_seed"]), []).append(path)
    client_rows = []
    same_all = True
    notes = []
    for seed, paths in sorted(grouped.items()):
        loaded = []
        for path in paths:
            frame = pd.read_parquet(path / "clients.parquet", columns=["round", "client_id", "n_i"])
            loaded.append(frame.sort_values(["round", "client_id"]).reset_index(drop=True))
        base = loaded[0]
        same = all(base.equals(other) for other in loaded[1:])
        same_all = same_all and same
        notes.append({"full_seed": seed, "runs": len(paths), "same": same})
        frame = pd.read_parquet(paths[0] / "clients.parquet")
        frame.insert(0, "full_seed", seed)
        client_rows.append(frame)
    if client_rows:
        pd.concat(client_rows, ignore_index=True).to_csv(csv_dir / "clients.csv", index=False)
    (OUT / "client_check.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return same_all, run_rows

def _gpu_tests():
    import importlib.util
    path = CODE / "tests" / "test_B.py"
    spec = importlib.util.spec_from_file_location("test_B_gpu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.run_gpu()

def pack():
    (OUT / "pip_freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8",
    )
    if not (OUT / "QUESTIONS_B.md").exists():
        _questions("没有\n")
    fresh = OUT / "_smoke"
    if fresh.exists():
        shutil.rmtree(fresh)
    fresh.mkdir()
    for dirpath, dirnames, filenames in os.walk(CODE, followlinks=False):
        dirnames[:] = [name for name in dirnames if name not in {"data", "out", "__pycache__"}]
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.suffix not in {".py", ".md", ".yaml", ".yml"}:
                continue
            target = fresh / path.relative_to(CODE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    data_link = fresh / "data"
    if not data_link.exists():
        os.symlink(PROJECT / "data", data_link, target_is_directory=True) if os.name != "nt" else subprocess.check_call(["cmd", "/c", "mklink", "/J", str(data_link), str(PROJECT / "data")])
    proc = subprocess.run([sys.executable, "-u", "smoke.py"], cwd=str(fresh), capture_output=True, text=True)
    (OUT / "smoke_out.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    shutil.rmtree(fresh)
    if "SMOKE_OK" not in (OUT / "smoke_out.txt").read_text(encoding="utf-8"):
        raise RuntimeError("smoke failed")
    zip_path = OUT / "B_pkg.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for dirpath, dirnames, filenames in os.walk(CODE, followlinks=False):
            dirnames[:] = [name for name in dirnames if name not in {"data", "out", "__pycache__"}]
            for filename in filenames:
                path = Path(dirpath) / filename
                if path.suffix == ".pyc":
                    continue
                handle.write(path, Path("code_B") / path.relative_to(CODE))
        for name in (
            "B_REPORT.md", "B_PLAN.json", "C_PLAN.json", "predictions_B.json", "predictions_B.meta.json",
            "protocol_constants_B.json", "protocol_constants_B.meta.json", "local_lr.json",
            "QUESTIONS_B.md", "ETA.md", "pip_freeze.txt", "tests_B_cpu.json", "tests_B_cpu.md",
            "tests_B_gpu.json", "FACTS_B.md", "smoke_out.txt",
        ):
            file_path = OUT / name
            if file_path.exists():
                handle.write(file_path, name)
        csv_dir = OUT / "csv"
        if csv_dir.exists():
            for file_path in csv_dir.glob("*.csv"):
                handle.write(file_path, Path("csv") / file_path.name)
    digest = _sha(zip_path)
    (OUT / "B_pkg.sha256").write_text(digest + "\n", encoding="utf-8")
    report = OUT / "B_REPORT.md"
    if report.exists():
        text = report.read_text(encoding="utf-8")
        if digest not in text:
            report.write_text(text + f"\n压缩包 sha256 `{digest}`。打包进去的报告没有这一行。\n", encoding="utf-8")
    DESKTOP.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(report, DESKTOP / "B_REPORT.md")
    shutil.copyfile(zip_path, DESKTOP / "B_pkg.zip")
    print(digest, flush=True)

def _main():
    import decide_from_A
    decide_from_A.write_plans()
    _gpu_tests()
    plan = json.loads((OUT / "B_PLAN.json").read_text(encoding="utf-8"))
    protocol_path = OUT / "protocol_constants_B.json"
    if not protocol_path.exists():
        local = b0(len(plan["servers"]))
        selection = b1(plan, local["local_lr"])
        (OUT / "csv").mkdir(parents=True, exist_ok=True)
        stats = [save_partition(seed) for seed in SEEDS_CONFIRM]
        pd.DataFrame(stats).to_csv(OUT / "csv" / "splits_stats.csv", index=False)
        pred_sha = write_predictions(local)
        protocol_sha = write_protocol(selection, local)
    else:
        local = json.loads((OUT / "local_lr.json").read_text(encoding="utf-8"))
        pred_sha = json.loads((OUT / "predictions_B.meta.json").read_text(encoding="utf-8"))["sha256"]
        protocol_sha = json.loads((OUT / "protocol_constants_B.meta.json").read_text(encoding="utf-8"))["sha256"]
        if _sha(OUT / "predictions_B.json") != pred_sha or _sha(protocol_path) != protocol_sha:
            _questions("预登记或锁参文件与写入时的 sha256 不一致。\n")
            return
    run_pool(confirm_jobs(local, pred_sha, protocol_sha))
    same, run_rows = assemble_csv()
    confirm = [row for row in run_rows if row["phase"] == "confirm"]
    expected = len(plan["servers"]) * 2 * len(SEEDS_CONFIRM)
    ok = len(confirm) == expected and all(row["status"] == "ok" for row in confirm) and same
    if not ok:
        (OUT / "B_REPORT.md").write_text("确认 run 没有全部完成或客户端记录不一致，因此没有汇总。\n", encoding="utf-8")
    else:
        import b_report
        b_report.write_report()
    pack()
    c0 = PROJECT / "code_C0" / "smoke_c0.py"
    subprocess.run([sys.executable, "-u", str(c0)], cwd=str(PROJECT / "code_C0"), check=False)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        try:
            _main()
        except Exception as exc:
            _questions(f"{type(exc).__name__}: {exc}\n")
            raise
        return
    print("B 的训练未启动。A 完成且收到开始命令后，再运行 python b_run.py start", flush=True)

if __name__ == "__main__":
    main()
