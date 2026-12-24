import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import json
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import gate_lib as gate
import pv_lib as pv
from data import ROOT
from model import SmallCNN
from phase_record import file_sha256
from server import configure_runtime
from train import get_device

OUT = ROOT / "out" / "gate"
PREVIEW = ROOT / "out" / "preview"
SPEC = Path(__file__).resolve().parent / "config.yaml"
WIDTH = 3
SEEDS_SELECT = (7001, 7002)
SEEDS_STAGE1 = tuple(range(7201, 7209))
SEEDS_STAGE2 = tuple(range(7209, 7219))
GRIDS = {
    "S1": (0.025, 0.05, 0.1, 0.2),
    "S2": (0.000625, 0.00125, 0.0025, 0.005),
}
LOCKED = {("S0", "umean"): "1", ("S0", "cwmed"): "1", ("S3", "umean"): "0.005", ("S3", "cwmed"): "0.005"}
PREVIEW_HEAD = {
    ("S0", "umean"): "### sgd E umean",
    ("S0", "cwmed"): "### sgd E cwmed",
    ("S3", "umean"): "### fedadam E umean",
    ("S3", "cwmed"): "### fedadam E cwmed",
}

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")

def step_token(value):
    return format(float(value), ".10g")

def _questions(text):
    (OUT / "QUESTIONS.md").write_text(text, encoding="utf-8")

def _sha(path):
    return file_sha256(Path(path))

def write_facts():
    model = SmallCNN()
    rows = [(name, int(param.numel())) for name, param in model.named_parameters()]
    total = sum(n for _name, n in rows)
    lines = ["# gate 事实核查", "", f"写入时间：{now()}", ""]
    lines.append("1. 服务器 SGD 在 `pv_lib.py` 的 `server_sgd_step`（第 272–279 行）：eff = η·g，θ ← θ + eff。g 直接来自聚合后的 Δ，符号与 Δ 相同。")
    lines.append("2. FedAdam 在 `server.py` 的 `fedadam_step`（第 64–86 行）。β1 默认 0.9，β2 默认 0.999，ε 默认 1e-3，见 `pv_lib.py` 第 51–53 行和 `initial_state`（`server.py` 第 49–61 行）。eff = τ·m̂/(sqrt(v̂)+ε)，ε 在平方根外。偏差修正是 m̂ = m/(1−β1^t)，v̂ = v/(1−β2^t)。t 存在状态里，初始为 0；每次更新先把 t 加 1，所以第一次更新用 t=1。")
    lines.append("3. β1 来自 `state.beta1`，`fedadam_step` 第 73 行读取，不另写死。β1=0 且 t≥1 时 β1^t = 0，1−β1^t = 1，因此 m̂ = m；此时 m = g，所以 m̂ = g。")
    lines.append("4. 本实验的配置由 `pv_lib.make_cfg` 写入 `server.rounds`（第 190 行）。训练循环的上界用的是调用者传入的 end，不从别的公式再读 rounds。客户端抽样在 `phaseE_lib.py` 第 298–307 行，种子是 `derive(\"client_sample\", round, full_seed)`，不含总轮数。本地顺序的种子也不含总轮数。没有学习率调度。评估间隔在 `gate_lib._observe` 里写成每 10 轮，不随总轮数改变。`data.assert_spec` 第 53 行会检查旧配置文件里的 rounds 是否为 600，本实验的运行器不调用它。")
    lines.append("5. 参数张量按 `model.parameters()` 的顺序：")
    for name, n in rows:
        lines.append(f"   - `{name}`：{n}，占 {100.0 * n / total:.4f}%。")
    lines.append(f"   合计 {total}。")
    lines.append("6. `train.evaluate`（第 163–184 行）用交叉熵求和再除以张数，返回损失和准确率。`gate_lib._observe` 每轮计算 probe_loss；round>0 且 round 能被 10 整除时计算 val_loss、val_acc、test_loss、test_acc。")
    lines.append("")
    (OUT / "FACTS_gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def _check_locked():
    protocol = json.loads((PREVIEW / "protocol_constants_pv.json").read_text(encoding="utf-8"))
    found = {}
    for row in protocol["choices"]:
        if row["mode"] != "E":
            continue
        key = {"sgd": "S0", "fedadam": "S3"}.get(row["server"])
        if key and row["agg"] in ("umean", "cwmed"):
            found[(key, row["agg"])] = row["step_token"]
    report = (PREVIEW / "PREVIEW_REPORT.md").read_text(encoding="utf-8")
    for key, token in LOCKED.items():
        if found.get(key) != token:
            return f"预演协议里 {key} 的步长是 {found.get(key)}，说明书写的是 {token}。"
        heading = PREVIEW_HEAD[key]
        block = report.split(heading, 1)[1].split("### ", 1)[0]
        selected = [line for line in block.splitlines() if "选定" in line]
        if len(selected) != 1 or f"步长 {token}:" not in selected[0]:
            return f"PREVIEW_REPORT 里 {heading} 的选定行与 {token} 不一致。"
    return ""

def _backup_reports():
    kept = {}
    for path in (
        ROOT / "out" / "fix1" / "tests_fix1.json",
        ROOT / "out" / "fix1" / "tests_fix1_report.md",
        PREVIEW / "tests_report.json",
        PREVIEW / "tests_report.md",
    ):
        if path.exists():
            kept[path] = path.read_bytes()
    return kept

def _restore_reports(kept):
    for path, data in kept.items():
        path.write_bytes(data)

def run_tests():
    kept = _backup_reports()
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        first = subprocess.run([sys.executable, "-u", "tests/test_fix1.py"], cwd=str(ROOT), env=env)
        if (ROOT / "out" / "fix1" / "tests_fix1.json").exists():
            shutil.copyfile(ROOT / "out" / "fix1" / "tests_fix1.json", OUT / "tests_fix1.json")
            shutil.copyfile(ROOT / "out" / "fix1" / "tests_fix1_report.md", OUT / "tests_fix1_report.md")
        if first.returncode != 0:
            return False
        second = subprocess.run([sys.executable, "-u", "tests/test_gate.py"], cwd=str(ROOT), env=env)
        return second.returncode == 0
    finally:
        _restore_reports(kept)

def _section(text, start, end):
    return text[text.index(start):text.index(end)]

def write_predictions():
    source = SPEC.read_text(encoding="utf-8")
    payload = {
        "sections": {
            "1": _section(source, "## 1. 禁止事项", "## 2. G0"),
            "4": _section(source, "## 4. 服务器优化器", "## 5. 实验设置"),
            "5": _section(source, "## 5. 实验设置", "## 6. G2"),
            "8": _section(source, "## 8. 确认 run 与诊断量", "## 9. 统计判据"),
            "9": _section(source, "## 9. 统计判据", "## 10. G7"),
        }
    }
    path = OUT / "predictions_gate.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = {"sha256": _sha(path), "written_at": now()}
    (OUT / "predictions_gate.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta["sha256"]

def write_protocol(selection):
    steps = []
    for (server, agg), token in LOCKED.items():
        steps.append({
            "server": server, "agg": agg, "step_token": token, "step": float(token),
            "extended": False, "source": "out/preview/protocol_constants_pv.json 与 PREVIEW_REPORT 的 PV-1 选定行",
        })
    for cell in selection["cells"]:
        steps.append({
            "server": cell["server"], "agg": cell["agg"], "step_token": cell["chosen"],
            "step": float(cell["chosen"]), "extended": bool(cell["extended"]),
            "source": "out/gate/selection_gate.json",
        })
    path = OUT / "protocol_constants_gate.json"
    path.write_text(json.dumps({"written_at": now(), "steps": steps}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = {"sha256": _sha(path), "written_at": now()}
    (OUT / "protocol_constants_gate.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta["sha256"]

def _job(server, agg, step, seed, phase, end, diag, pred_sha=None, protocol_sha=None):
    token = step_token(step)
    run_id = f"{phase}_{server}_{agg}_{token}_s{seed}"
    return {
        "run_id": run_id, "dest": f"out/gate/{phase}/{server}_{agg}_{token}_s{seed}",
        "server": server, "agg": agg, "step": float(step), "step_token": token,
        "full_seed": int(seed), "end": int(end), "phase": phase,
        "record_diag": bool(diag), "predictions_sha256": pred_sha, "protocol_sha256": protocol_sha,
    }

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

def _val_mean(path):
    frame = pd.read_parquet(path, columns=["round", "val_acc"])
    rows = frame[frame["round"].isin(range(410, 501, 10))]
    if len(rows) != 10 or rows["val_acc"].isna().any():
        raise RuntimeError(f"missing val window in {path}")
    return float(rows["val_acc"].mean())

def select(jobs):
    cells = []
    by_key = {}
    for job in jobs:
        by_key.setdefault((job["server"], job["agg"]), []).append(job)
    for (server, agg), group in by_key.items():
        tokens = []
        for job in group:
            if job["step_token"] not in tokens:
                tokens.append(job["step_token"])
        tokens.sort(key=float)
        rows = []
        for token in tokens:
            vals = []
            for seed in SEEDS_SELECT:
                path = OUT / "g2" / f"{server}_{agg}_{token}_s{seed}" / "metrics.parquet"
                vals.append(_val_mean(path))
            rows.append({"token": token, "v7001": vals[0], "v7002": vals[1], "mean": (vals[0] + vals[1]) / 2})
        best = sorted(rows, key=lambda row: (-row["mean"], float(row["token"])))[0]
        cells.append({"server": server, "agg": agg, "rows": rows, "chosen": best["token"], "extended": False, "base_tokens": tokens})
    return {"cells": cells}

def extend_jobs(selection):
    extra = []
    for cell in selection["cells"]:
        tokens = cell["base_tokens"]
        chosen = cell["chosen"]
        if chosen == tokens[0]:
            step = float(tokens[0]) / 2
        elif chosen == tokens[-1]:
            step = float(tokens[-1]) * 2
        else:
            continue
        token = step_token(step)
        cell["extended"] = True
        cell["extend_token"] = token
        for seed in SEEDS_SELECT:
            extra.append(_job(cell["server"], cell["agg"], step, seed, "g2", 500, False))
    return extra

def reselect(selection):
    for cell in selection["cells"]:
        if not cell["extended"]:
            continue
        token = cell["extend_token"]
        vals = []
        for seed in SEEDS_SELECT:
            path = OUT / "g2" / f"{cell['server']}_{cell['agg']}_{token}_s{seed}" / "metrics.parquet"
            vals.append(_val_mean(path))
        cell["rows"].append({"token": token, "v7001": vals[0], "v7002": vals[1], "mean": (vals[0] + vals[1]) / 2})
        best = sorted(cell["rows"], key=lambda row: (-row["mean"], float(row["token"])))[0]
        cell["chosen"] = best["token"]
    (OUT / "selection_gate.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return selection

def worker():
    job = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    dest = ROOT / job["dest"]
    if (dest / "DONE").exists() or (dest / "STOP").exists():
        return
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    job = dict(job)
    job["start_time"] = now()
    (dest / "spec.json").write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        if job.get("protocol_sha256"):
            if _sha(OUT / "predictions_gate.json") != job.get("predictions_sha256"):
                raise SystemExit("predictions hash mismatch")
            if _sha(OUT / "protocol_constants_gate.json") != job.get("protocol_sha256"):
                raise SystemExit("protocol hash mismatch")
        configure_runtime()
        device = get_device()
        pack, _clients, _y, _moved = gate.load_pack(job["full_seed"])
        rows, clients, dround, dlayer, dtie = gate.run_gate(job, pack, device, record_diag=job["record_diag"])
        pd.DataFrame(rows).to_parquet(dest / "metrics.parquet", index=False)
        if job["record_diag"]:
            pd.DataFrame(clients).to_parquet(dest / "clients.parquet", index=False)
            for name, table in (("diag_round", dround), ("diag_layer", dlayer), ("diag_ties", dtie)):
                frame = pd.DataFrame(table)
                frame.insert(0, "full_seed", int(job["full_seed"]))
                frame.insert(0, "agg", job["agg"])
                frame.insert(0, "server", job["server"])
                frame.insert(0, "run_id", job["run_id"])
                frame.to_csv(dest / f"{name}.csv", index=False)
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except gate.GateNan as exc:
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
        dest = ROOT / job["dest"]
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
            proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "worker", str(qpath)], cwd=str(ROOT))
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
            if code == 0:
                finished.append((job, seconds))
            elif code == 3:
                finished.append((job, seconds))
            elif attempt == 0 and not (ROOT / job["dest"] / "STOP").exists():
                dest = ROOT / job["dest"]
                if dest.exists():
                    shutil.rmtree(dest)
                pending.append((job, 1))
            else:
                finished.append((job, seconds))
        active = still
    return finished

def write_eta(samples):
    mean_long = float(np.mean(samples))
    mean_short = mean_long * 0.5
    text = [
        "# ETA",
        "",
        f"写入时间：{now()}",
        f"先完成的 3 条 1000 轮墙钟秒数：{', '.join(f'{v:.1f}' for v in samples)}",
        f"1000 轮平均 {mean_long:.1f} 秒/条。500 轮按一半估计 {mean_short:.1f} 秒/条。并发 {WIDTH}。",
        "第一阶段其余 1000 轮 run 与 500 轮 run 用这两个数估计。",
        "若第二阶段继续，40 条 1000 轮用同一个 1000 轮秒数估计。",
        "",
    ]
    (OUT / "ETA.md").write_text("\n".join(text), encoding="utf-8")

def assemble_csv():
    csv_dir = OUT / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    run_rows = []
    metric_rows = []
    for phase in ("g2", "g4", "g6"):
        root = OUT / phase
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
                "step": spec["step"], "full_seed": spec["full_seed"], "phase": phase,
                "R": spec["end"], "status": status, "start_time": spec.get("start_time", ""),
            })
            metrics = path / "metrics.parquet"
            if metrics.exists():
                frame = pd.read_parquet(metrics)
                part = frame[(frame["round"] > 0) & (frame["round"] % 10 == 0)]
                for record in part.itertuples(index=False):
                    metric_rows.append({
                        "run_id": spec["run_id"], "round": int(record.round),
                        "val_acc": record.val_acc, "val_loss": record.val_loss,
                        "test_acc": record.test_acc, "test_loss": record.test_loss,
                        "probe_loss": record.probe_loss,
                    })
    pd.DataFrame(run_rows).to_csv(csv_dir / "runs.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(csv_dir / "metrics.csv", index=False)
    main = pd.DataFrame(metric_rows)
    if not main.empty:
        keep = main[main["run_id"].str.contains(r"_S0_|_S3_")]
        keep.to_csv(csv_dir / "val_loss_main.csv", index=False)
    for name in ("diag_round", "diag_layer", "diag_ties"):
        frames = [pd.read_csv(path) for path in list((OUT / "g4").glob(f"*/{name}.csv")) + list((OUT / "g6").glob(f"*/{name}.csv")) if path.parent.exists()]
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(csv_dir / f"{name}.csv", index=False)
    client_rows = []
    notes = []
    for phase in ("g4", "g6"):
        root = OUT / phase
        if not root.exists():
            continue
        grouped = {}
        for path in root.iterdir():
            if path.is_dir() and (path / "clients.parquet").exists():
                spec = json.loads((path / "spec.json").read_text(encoding="utf-8"))
                grouped.setdefault(int(spec["full_seed"]), []).append(path)
        for seed, paths in sorted(grouped.items()):
            loaded = []
            for path in paths:
                frame = pd.read_parquet(path / "clients.parquet", columns=["round", "client_id", "n_i"])
                loaded.append((path, frame.sort_values(["round", "client_id"]).reset_index(drop=True)))
            base_path, base = max(loaded, key=lambda item: len(item[1]))
            same = True
            for path, other in loaded:
                if path == base_path:
                    continue
                covered = base[base["round"].isin(other["round"])].reset_index(drop=True)
                if not covered.equals(other):
                    same = False
            notes.append((seed, len(paths), same, base_path.name))
            frame = pd.read_parquet(base_path / "clients.parquet")
            frame.insert(0, "full_seed", seed)
            client_rows.append(frame)
    if client_rows:
        pd.concat(client_rows, ignore_index=True).to_csv(csv_dir / "clients.csv", index=False)
    (OUT / "client_check.json").write_text(json.dumps([
        {"full_seed": s, "runs": n, "same": same, "exported": name} for s, n, same, name in notes
    ], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if any(not same for _s, _n, same, _name in notes):
        return False
    return True

def pack(zip_name):
    import zipfile
    freeze = OUT / "pip_freeze.txt"
    freeze.write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    if not (OUT / "QUESTIONS.md").exists():
        _questions("没有\n")
    zip_path = OUT / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for src, dest in (
            (ROOT / "aggregators.py", "code/aggregators.py"),
            (ROOT / "pv_lib.py", "code/pv_lib.py"),
            (ROOT / "pv_run.py", "code/pv_run.py"),
            (ROOT / "server.py", "code/server.py"),
            (ROOT / "fix1_run.py", "code/fix1_run.py"),
            (ROOT / "gate_lib.py", "code/gate_lib.py"),
            (ROOT / "gate_run.py", "code/gate_run.py"),
            (ROOT / "gate_stage1.py", "code/gate_stage1.py"),
            (ROOT / "gate_report.py", "code/gate_report.py"),
            (ROOT / "tests" / "test_fix1.py", "code/tests/test_fix1.py"),
            (ROOT / "tests" / "test_gate.py", "code/tests/test_gate.py"),
            (ROOT / "tests" / "test_pv.py", "code/tests/test_pv.py"),
            (OUT / "aggregators.py.orig", "code/aggregators.py.orig"),
            (OUT / "test_fix1.py.orig", "code/tests/test_fix1.py.orig"),
        ):
            if src.exists():
                handle.write(src, dest)
        for path in OUT.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix == ".zip" or path.parent.name == "queue":
                continue
            handle.write(path, Path("gate") / path.relative_to(OUT))
    digest = _sha(zip_path)
    (OUT / f"{Path(zip_name).stem}.sha256").write_text(digest + f"  {zip_name}\n", encoding="utf-8")
    return digest

def _confirm_jobs(seeds, pred_sha, protocol_sha):
    protocol = json.loads((OUT / "protocol_constants_gate.json").read_text(encoding="utf-8"))
    token = {(row["server"], row["agg"]): row["step"] for row in protocol["steps"]}
    phase = "g4" if seeds[0] <= 7208 else "g6"
    jobs = []
    for server, agg in (("S0", "umean"), ("S0", "cwmed"), ("S3", "umean"), ("S3", "cwmed")):
        for seed in seeds:
            jobs.append(_job(server, agg, token[(server, agg)], seed, phase, 1000, True, pred_sha, protocol_sha))
    if phase == "g4":
        for server, agg in (("S1", "umean"), ("S1", "cwmed"), ("S2", "umean"), ("S2", "cwmed")):
            for seed in seeds:
                jobs.append(_job(server, agg, token[(server, agg)], seed, phase, 500, True, pred_sha, protocol_sha))
    return jobs

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "resume":
        resume()
        return
    try:
        _main()
    except Exception as exc:
        _questions(f"{type(exc).__name__}: {exc}\n")
        raise

def _main():
    write_facts()
    if not run_tests():
        _questions("单元检查没有通过。\n")
        print("tests failed", flush=True)
        return
    mismatch = _check_locked()
    if mismatch:
        _questions(mismatch + "\n")
        print(mismatch, flush=True)
        return
    _questions("没有\n")
    select_jobs = []
    for server, grid in GRIDS.items():
        for agg in ("umean", "cwmed"):
            for step in grid:
                for seed in SEEDS_SELECT:
                    select_jobs.append(_job(server, agg, step, seed, "g2", 500, False))
    run_pool(select_jobs)
    selection = select(select_jobs)
    extra = extend_jobs(selection)
    if extra:
        run_pool(extra)
    selection = reselect(selection)
    (OUT / "csv").mkdir(parents=True, exist_ok=True)
    stats = []
    for seed in SEEDS_STAGE1:
        row = save_partition(seed)
        stats.append(row)
        print(row, flush=True)
    pd.DataFrame(stats).to_csv(OUT / "csv" / "splits_stats.csv", index=False)
    pred_sha = write_predictions()
    protocol_sha = write_protocol(selection)
    jobs = _confirm_jobs(SEEDS_STAGE1, pred_sha, protocol_sha)
    timed = run_pool(jobs[:3])
    samples = [seconds for job, seconds in timed if job["end"] == 1000 and (ROOT / job["dest"] / "DONE").exists()]
    if len(samples) >= 3 and not (OUT / "ETA.md").exists():
        write_eta(samples[:3])
    run_pool(jobs[3:])
    _finish(pred_sha, protocol_sha)

def resume():
    pred_meta = json.loads((OUT / "predictions_gate.meta.json").read_text(encoding="utf-8"))
    protocol_meta = json.loads((OUT / "protocol_constants_gate.meta.json").read_text(encoding="utf-8"))
    if _sha(OUT / "predictions_gate.json") != pred_meta["sha256"]:
        _questions("预登记文件与写入时的 sha256 不一致。\n")
        return
    if _sha(OUT / "protocol_constants_gate.json") != protocol_meta["sha256"]:
        _questions("锁参文件与写入时的 sha256 不一致。\n")
        return
    _finish(pred_meta["sha256"], protocol_meta["sha256"])

def _finish(pred_sha, protocol_sha):
    if not (OUT / "STAGE1_DECISION.json").exists():
        if not assemble_csv():
            _questions("同一 full_seed 的客户端记录不相同。\n")
            return
        subprocess.run([sys.executable, "-u", "gate_stage1.py"], cwd=str(ROOT), check=True)
        pack("gate_stage1_pkg.zip")
    decision = json.loads((OUT / "STAGE1_DECISION.json").read_text(encoding="utf-8"))["decision"]
    print(f"stage1 {decision}", flush=True)
    if decision == "continue":
        previous = pd.read_csv(OUT / "csv" / "splits_stats.csv")
        have = set(int(v) for v in previous["full_seed"].tolist())
        more = [save_partition(seed) for seed in SEEDS_STAGE2 if seed not in have]
        if more:
            pd.concat([previous, pd.DataFrame(more)], ignore_index=True).to_csv(OUT / "csv" / "splits_stats.csv", index=False)
        run_pool(_confirm_jobs(SEEDS_STAGE2, pred_sha, protocol_sha))
    same = assemble_csv()
    notes = []
    for path in list((OUT / "g2").glob("*/STOP")) + list((OUT / "g4").glob("*/STOP")) + list((OUT / "g6").glob("*/STOP")):
        notes.append(f"{path.parent.name}: {path.read_text(encoding='utf-8').strip()}")
    if not same:
        notes.append("同一 full_seed 的客户端记录不相同。")
    _questions("没有\n" if not notes else "\n".join(notes) + "\n")
    import gate_report
    gate_report.write_report()
    digest = pack("gate_pkg.zip")
    report = OUT / "GATE_REPORT.md"
    report.write_text(report.read_text(encoding="utf-8") + f"\n`gate_pkg.zip` 的 sha256 是 `{digest}`。这一行写在打包之后，包内的报告不含这一行。\n", encoding="utf-8")
    desktop = Path(__file__).resolve().parent
    shutil.copyfile(report, desktop / "GATE_REPORT.md")
    shutil.copyfile(OUT / "gate_pkg.zip", desktop / "gate_pkg.zip")
    print(digest, flush=True)

if __name__ == "__main__":
    main()
