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

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd

import mechA_lib as mech
import pv_lib as pv
from data import ROOT
from model import SmallCNN
from server import configure_runtime
from train import get_device

OUT = ROOT / "out" / "mechA"
PREVIEW = ROOT / "out" / "preview"
GATE = ROOT / "out" / "gate"
SPEC = Path(__file__).resolve().parent / "config.yaml"
WIDTH = 3
SEEDS_TUNE = (7001, 7002)
SEEDS_CONFIRM = tuple(range(7301, 7317))
WINDOW = list(range(410, 501, 10))
GRID = (0.000625, 0.00125, 0.0025, 0.005)
S1_OLD = ("0.025", "0.05", "0.1", "0.2", "0.4")
LOCKED = {
    ("S0", "umean"): "1",
    ("S0", "cwmed"): "1",
    ("C", "umean"): "0.00125",
    ("C", "cwmed"): "0.0025",
    ("S3", "umean"): "0.005",
    ("S3", "cwmed"): "0.005",
}
PREVIEW_HEAD = {
    ("S0", "umean"): "### sgd E umean",
    ("S0", "cwmed"): "### sgd E cwmed",
    ("S3", "umean"): "### fedadam E umean",
    ("S3", "cwmed"): "### fedadam E cwmed",
}
NOTES = []

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")

def step_token(value):
    return format(float(value), ".10g")

def _questions(text):
    (OUT / "QUESTIONS.md").write_text(text, encoding="utf-8")

def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _lineno(path, text):
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if text in line:
            return number
    raise RuntimeError(f"{text} not in {path}")

def write_facts():
    model = SmallCNN()
    rows = [(name, int(param.numel())) for name, param in model.named_parameters()]
    server_py = ROOT / "server.py"
    lib = ROOT / "mechA_lib.py"
    lines = ["# mechA 事实核查", "", f"写入时间：{now()}", ""]
    fed_start = _lineno(server_py, "def fedadam_step")
    beta_line = _lineno(lib, 'if spec["server"] in ("C", "L", "G")')
    lines.append(
        f"1. C 走 `server.py` 的 `fedadam_step`（第 {fed_start} 行起）。"
        "v ← β2·v + (1−β2)·g²，v̂ = v/(1−β2^t)，ε 在平方根外。"
        f"β1 在 `mechA_lib.py` 第 {beta_line} 行写成 0，因此 m̂ = g。"
        "t 从 0 开始，更新时先加 1。"
    )
    lines.append(
        f"2. L 在 `layer_rms_step`（第 {_lineno(lib, 'def layer_rms_step')} 行），"
        f"G 在 `global_rms_step`（第 {_lineno(lib, 'def global_rms_step')} 行）。"
        f"两者都调用 `adam_beta1_zero`（第 {_lineno(lib, 'def adam_beta1_zero')} 行）更新 m 和 v。"
        "C 不调用这个函数，它调用原来的 `fedadam_step`。三套 v 都是逐坐标保存的。"
    )
    lines.append("3. 参数张量按 `model.parameters()` 的顺序：")
    total = sum(n for _name, n in rows)
    for name, n in rows:
        lines.append(f"   - `{name}`：{n}，占 {100.0 * n / total:.4f}%。")
    lines.append(f"   合计 {total}。本实验的层就是这 {len(rows)} 个张量，weight 和 bias 分开。")
    lines.append(
        f"4. 调参评估在 `_observe_tune`（第 {_lineno(lib, 'def _observe_tune')} 行），只调用 probe 和 val。"
        f"`run_mecha` 第 {_lineno(lib, 'pack.x_test = None')} 行在调参时丢掉测试张量。"
    )
    lines.append(
        "5. 锁定步长：S0 umean 1、S0 cwmed 1、S3 umean 0.005、S3 cwmed 0.005，"
        "来自 `out/preview/protocol_constants_pv.json`，并与 PREVIEW_REPORT 的 PV-1 选定行核对。"
        "C umean 0.00125、C cwmed 0.0025，来自 `out/gate/protocol_constants_gate.json` 里的 S2，"
        "并与 GATE_REPORT 的 S2 选定行核对。"
    )
    lines.append("分位数抽样阈值是 1000000。本模型最大张量是 262144，不会触发抽样。")
    lines.append("")
    (OUT / "FACTS_mechA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def _selected_token(report_text, heading, token):
    block = report_text.split(heading, 1)[1].split("### ", 1)[0]
    selected = [line for line in block.splitlines() if line.startswith("- 步长") and "选定" in line]
    return len(selected) == 1 and f"步长 {token}:" in selected[0]

def _check_locked():
    preview = json.loads((PREVIEW / "protocol_constants_pv.json").read_text(encoding="utf-8"))
    found = {}
    for row in preview["choices"]:
        if row["mode"] != "E":
            continue
        key = {"sgd": "S0", "fedadam": "S3"}.get(row["server"])
        if key and row["agg"] in ("umean", "cwmed"):
            found[(key, row["agg"])] = row["step_token"]
    gate = json.loads((GATE / "protocol_constants_gate.json").read_text(encoding="utf-8"))
    for row in gate["steps"]:
        if row["server"] == "S2" and row["agg"] in ("umean", "cwmed"):
            found[("C", row["agg"])] = row["step_token"]
    preview_report = (PREVIEW / "PREVIEW_REPORT.md").read_text(encoding="utf-8")
    gate_report = (GATE / "GATE_REPORT.md").read_text(encoding="utf-8")
    for key, token in LOCKED.items():
        if found.get(key) != token:
            return f"协议里 {key[0]} {key[1]} 的步长不是 {token}。"
        if key[0] == "C":
            heading = f"### S2 {key[1]}"
            if not _selected_token(gate_report, heading, token):
                return f"GATE_REPORT 里 S2 {key[1]} 的选定步长不是 {token}。"
        else:
            if not _selected_token(preview_report, PREVIEW_HEAD[key], token):
                return f"PREVIEW_REPORT 里 {PREVIEW_HEAD[key]} 的选定步长不是 {token}。"
    return ""

def run_tests():
    report = OUT / "tests_mechA.json"
    if report.exists():
        payload = json.loads(report.read_text(encoding="utf-8"))
        newer = report.stat().st_mtime >= (ROOT / "mechA_lib.py").stat().st_mtime
        if payload.get("pass") and newer:
            print("tests already passed", flush=True)
            return True
    env = os.environ.copy()
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = subprocess.run([sys.executable, "-u", "tests/test_mechA.py"], cwd=str(ROOT), env=env)
    return proc.returncode == 0

def _project_modules(dest):
    root = ROOT.resolve()
    for module in list(sys.modules.values()):
        raw = getattr(module, "__file__", None)
        if not raw:
            continue
        path = Path(raw).resolve()
        if path.suffix != ".py" or not path.is_file():
            continue
        if path != root and root not in path.parents:
            continue
        target = dest / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_bytes() != path.read_bytes():
            shutil.copyfile(path, target)
    for name in ("config.yaml", "smoke.py", "README_run.md", "mechA_lib.py", "mechA_run.py", "mechA_report.py"):
        shutil.copyfile(ROOT / name, dest / name)
    tests = dest / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "tests" / "test_mechA.py", tests / "test_mechA.py")
    changed = True
    while changed:
        changed = False
        for path in dest.rglob("*.py"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for quoted in ('"', "'"):
                needle = "ROOT / " + quoted
                start = 0
                while True:
                    at = text.find(needle, start)
                    if at < 0:
                        break
                    end = text.find(quoted, at + len(needle))
                    name = text[at + len(needle):end] if end > at else ""
                    start = end + 1 if end > at else at + len(needle)
                    if not name.endswith(".py"):
                        continue
                    src = ROOT / name
                    target = dest / name
                    if src.is_file() and not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src, target)
                        changed = True

def run_smoke():
    dest = OUT / "_smoke"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    _project_modules(dest)
    link = dest / "data"
    subprocess.check_call(["cmd", "/c", "mklink", "/J", str(link), str(ROOT / "data")])
    env = os.environ.copy()
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = subprocess.run(
        [sys.executable, "-u", "smoke.py"], cwd=str(dest), env=env,
        text=True, capture_output=True,
    )
    text = (proc.stdout or "") + (proc.stderr or "")
    (OUT / "smoke_out.txt").write_text(text, encoding="utf-8")
    shutil.rmtree(dest, ignore_errors=True)
    if proc.returncode != 0 or "SMOKE_OK" not in text:
        NOTES.append("冒烟测试没有通过。")
        return False
    return True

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

def _job(server, agg, step, seed, phase, end, diag, pred_sha=None, protocol_sha=None):
    token = step_token(step)
    folder = "tune" if phase == "tune" else "confirm"
    return {
        "run_id": f"{phase}_{server}_{agg}_{token}_s{seed}",
        "dest": f"out/mechA/{folder}/{server}_{agg}_{token}_s{seed}",
        "server": server, "agg": agg, "step": float(step), "step_token": token,
        "full_seed": int(seed), "end": int(end), "phase": phase,
        "record_diag": bool(diag),
        "predictions_sha256": pred_sha, "protocol_sha256": protocol_sha,
    }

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

def _combine(token, left, right, source):
    unstable = bool(left["unstable"] or right["unstable"])
    mean = None if unstable or left["value"] is None or right["value"] is None else (left["value"] + right["value"]) / 2.0
    reason = "；".join(item for item in (left["reason"], right["reason"]) if item)
    return {
        "token": token, "v7001": left["value"], "v7002": right["value"],
        "mean": mean, "unstable": unstable, "reason": reason, "source": source,
    }

def _gate_row(agg, token):
    stats = []
    for seed in SEEDS_TUNE:
        stats.append(_val_outcome(GATE / "g2" / f"S1_{agg}_{token}_s{seed}" / "metrics.parquet"))
    return _combine(token, stats[0], stats[1], "out/gate/g2")

def _tune_row(server, agg, token):
    stats = []
    for seed in SEEDS_TUNE:
        dest = OUT / "tune" / f"{server}_{agg}_{token}_s{seed}"
        if (dest / "STOP").exists():
            stats.append(_val_outcome(dest / "metrics.parquet"))
        elif (dest / "DONE").exists():
            stats.append(_val_outcome(dest / "metrics.parquet"))
        else:
            return None
    return _combine(token, stats[0], stats[1], "out/mechA/tune")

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
        if job["phase"] == "confirm":
            if _sha(OUT / "predictions_mechA.json") != job.get("predictions_sha256"):
                raise SystemExit("predictions hash mismatch")
            if _sha(OUT / "protocol_constants_mechA.json") != job.get("protocol_sha256"):
                raise SystemExit("protocol hash mismatch")
        configure_runtime()
        device = get_device()
        pack = load_pack(job["full_seed"])
        rows, clients, dround, ddenom, dlayer, dtie = mech.run_mecha(
            job, pack, device, record_diag=bool(job["record_diag"]),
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
            proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "worker", str(qpath)],
                cwd=str(ROOT),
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
                    NOTES.append(f"{job['run_id']}: {(ROOT / job['dest'] / 'STOP').read_text(encoding='utf-8').strip()}")
            elif attempt == 0 and not (ROOT / job["dest"] / "STOP").exists():
                dest = ROOT / job["dest"]
                if dest.exists():
                    shutil.rmtree(dest)
                pending.append((job, 1))
            else:
                raise RuntimeError(f"{job['run_id']} failed twice")
        active = still
    return finished

def _cell_rows(cell):
    rows = []
    for token in cell["tokens"]:
        if cell["server"] == "S1" and token in S1_OLD:
            rows.append(_gate_row(cell["agg"], token))
        else:
            got = _tune_row(cell["server"], cell["agg"], token)
            if got is None:
                raise RuntimeError(f"missing tune result {cell['server']} {cell['agg']} {token}")
            rows.append(got)
    return rows

def tune():
    cells = []
    for server in ("L", "G"):
        for agg in ("umean", "cwmed"):
            cells.append({
                "server": server, "agg": agg,
                "tokens": [step_token(value) for value in GRID],
                "extensions": 0, "unresolved": False,
            })
    for agg in ("umean", "cwmed"):
        cells.append({
            "server": "S1", "agg": agg, "tokens": list(S1_OLD),
            "extensions": 0, "unresolved": False,
        })
    base = []
    for cell in cells:
        if cell["server"] == "S1":
            continue
        for token in cell["tokens"]:
            for seed in SEEDS_TUNE:
                base.append(_job(cell["server"], cell["agg"], float(token), seed, "tune", 500, False))
    run_pool(base)
    while True:
        extra = []
        for cell in cells:
            rows = _cell_rows(cell)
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
            best = _best(rows)
            new_value = float(best["token"]) / 2.0 if direction == "low" else float(best["token"]) * 2.0
            token = step_token(new_value)
            if token not in cell["tokens"]:
                cell["tokens"].append(token)
                cell["extensions"] += 1
                for seed in SEEDS_TUNE:
                    extra.append(_job(cell["server"], cell["agg"], new_value, seed, "tune", 500, False))
        if not extra:
            break
        run_pool(extra)
    for cell in cells:
        cell["rows"] = _cell_rows(cell)
        best = _best(cell["rows"])
        cell["chosen"] = best["token"]
        cell["unresolved"] = _direction(cell["rows"]) != ""
    payload = {"cells": cells}
    (OUT / "selection_mechA.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload

def _section(text, start, end):
    return text[text.index(start):text.index(end)]

def write_predictions():
    source = SPEC.read_text(encoding="utf-8")
    payload = {
        "sections": {
            "1": _section(source, "## 1. 禁止事项", "## 2. 服务器优化器"),
            "2": _section(source, "## 2. 服务器优化器", "## 3. MA0"),
            "5": _section(source, "## 5. MA2", "## 6. 确认 run"),
            "6": _section(source, "## 6. 确认 run", "## 7. MA3"),
            "8": _section(source, "## 8. 统计判据", "## 9. MA5"),
        }
    }
    path = OUT / "predictions_mechA.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = {"sha256": _sha(path), "written_at": now()}
    (OUT / "predictions_mechA.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta["sha256"]

def write_protocol(selection):
    steps = []
    for (server, agg), token in LOCKED.items():
        source = "out/gate/protocol_constants_gate.json 的 S2" if server == "C" else "out/preview/protocol_constants_pv.json"
        steps.append({
            "server": server, "agg": agg, "step_token": token, "step": float(token),
            "extended": False, "unresolved": False, "unstable": False, "source": source,
        })
    for cell in selection["cells"]:
        steps.append({
            "server": cell["server"], "agg": cell["agg"], "step_token": cell["chosen"],
            "step": float(cell["chosen"]), "extended": int(cell["extensions"]) > 0,
            "unresolved": bool(cell["unresolved"]),
            "unstable": any(row["unstable"] for row in cell["rows"]),
            "source": "out/mechA/selection_mechA.json",
        })
    path = OUT / "protocol_constants_mechA.json"
    path.write_text(json.dumps({"written_at": now(), "steps": steps}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = {"sha256": _sha(path), "written_at": now()}
    (OUT / "protocol_constants_mechA.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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

def confirm_jobs(pred_sha, protocol_sha):
    protocol = json.loads((OUT / "protocol_constants_mechA.json").read_text(encoding="utf-8"))
    jobs = []
    for row in protocol["steps"]:
        for seed in SEEDS_CONFIRM:
            jobs.append(_job(row["server"], row["agg"], row["step"], seed, "confirm", 500, True, pred_sha, protocol_sha))
    return jobs

def write_eta(samples):
    mean = float(np.mean(samples))
    rest = 192 - len(samples)
    lines = [
        "# ETA",
        "",
        f"写入时间：{now()}",
        f"先完成的 {len(samples)} 条 500 轮墙钟秒数：{', '.join(f'{v:.1f}' for v in samples)}",
        f"平均 {mean:.1f} 秒/条。并发 {WIDTH}。",
        f"其余约 {rest} 条按这个秒数估计。",
        "",
    ]
    (OUT / "ETA.md").write_text("\n".join(lines), encoding="utf-8")

def assemble_csv():
    csv_dir = OUT / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    run_rows = []
    metric_rows = []
    for phase, folder in (("tune", "tune"), ("confirm", "confirm")):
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
                "step": spec["step"], "full_seed": spec["full_seed"], "phase": phase,
                "R": spec["end"], "status": status, "start_time": spec.get("start_time", ""),
            })
            metrics = path / "metrics.parquet"
            if not metrics.exists():
                continue
            columns = ["round", "val_acc", "val_loss", "probe_loss"]
            frame = pd.read_parquet(metrics)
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
    notes = []
    grouped = {}
    if (OUT / "confirm").exists():
        for path in (OUT / "confirm").iterdir():
            if path.is_dir() and (path / "clients.parquet").exists():
                spec = json.loads((path / "spec.json").read_text(encoding="utf-8"))
                grouped.setdefault(int(spec["full_seed"]), []).append(path)
    client_rows = []
    same_all = True
    for seed, paths in sorted(grouped.items()):
        loaded = []
        for path in paths:
            frame = pd.read_parquet(path / "clients.parquet", columns=["round", "client_id", "n_i"])
            loaded.append((path, frame.sort_values(["round", "client_id"]).reset_index(drop=True)))
        _base_path, base = loaded[0]
        same = True
        for _path, other in loaded[1:]:
            if not base.equals(other):
                same = False
        same_all = same_all and same
        notes.append({"full_seed": seed, "runs": len(paths), "same": same, "exported": paths[0].name})
        frame = pd.read_parquet(paths[0] / "clients.parquet")
        frame.insert(0, "full_seed", seed)
        client_rows.append(frame)
    if client_rows:
        pd.concat(client_rows, ignore_index=True).to_csv(csv_dir / "clients.csv", index=False)
    (OUT / "client_check.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return same_all

def pack(zip_name):
    import zipfile
    (OUT / "pip_freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8",
    )
    if not (OUT / "QUESTIONS.md").exists():
        _questions("没有\n")
    zip_path = OUT / zip_name
    code_dir = OUT / "_code"
    if code_dir.exists():
        shutil.rmtree(code_dir)
    _project_modules(code_dir)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in code_dir.rglob("*"):
            if path.is_file():
                handle.write(path, Path("code") / path.relative_to(code_dir))
        for path in OUT.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix == ".zip" or "queue" in path.parts or "_smoke" in path.parts or "_code" in path.parts:
                continue
            handle.write(path, Path("mechA") / path.relative_to(OUT))
    shutil.rmtree(code_dir, ignore_errors=True)
    digest = _sha(zip_path)
    (OUT / "mechA_pkg.sha256").write_text(digest + f"  {zip_name}\n", encoding="utf-8")
    return digest

def _finish():
    same = assemble_csv()
    runs = pd.read_csv(OUT / "csv" / "runs.csv")
    confirm = runs[runs["phase"] == "confirm"]
    bad = confirm[confirm["status"] != "ok"]
    if len(bad):
        NOTES.append("确认 run 没有全部完成。")
    if not same:
        NOTES.append("同一 full_seed 的客户端记录不相同。")
    for folder in ("tune", "confirm"):
        root = OUT / folder
        if not root.exists():
            continue
        for path in root.glob("*/STOP"):
            NOTES.append(f"{path.parent.name}: {path.read_text(encoding='utf-8').strip()}")
    unique = []
    for item in NOTES:
        if item not in unique:
            unique.append(item)
    _questions("没有\n" if not unique else "\n".join(unique) + "\n")
    if len(bad) or not same:
        (OUT / "MECHA_REPORT.md").write_text("确认结果不完整，汇总没有生成。\n", encoding="utf-8")
        return
    import mechA_report
    mechA_report.write_report()
    digest = pack("mechA_pkg.zip")
    report = OUT / "MECHA_REPORT.md"
    report.write_text(
        report.read_text(encoding="utf-8")
        + f"\n`mechA_pkg.zip` 的 sha256 是 `{digest}`。这一行写在打包之后，包内的报告不含这一行。\n",
        encoding="utf-8",
    )
    desktop = Path(__file__).resolve().parent
    shutil.copyfile(report, desktop / "MECHA_REPORT.md")
    shutil.copyfile(OUT / "mechA_pkg.zip", desktop / "mechA_pkg.zip")
    print(digest, flush=True)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker()
        return
    try:
        _main()
    except Exception as exc:
        _questions(f"{type(exc).__name__}: {exc}\n")
        raise

def _main():
    if not run_tests():
        _questions("单元检查没有通过。\n")
        print("tests failed", flush=True)
        return
    write_facts()
    mismatch = _check_locked()
    if mismatch:
        _questions(mismatch + "\n")
        print(mismatch, flush=True)
        return
    if not (OUT / "smoke_out.txt").exists() or "SMOKE_OK" not in (OUT / "smoke_out.txt").read_text(encoding="utf-8"):
        if not run_smoke():
            _questions("冒烟测试没有通过。\n")
            print("smoke failed", flush=True)
            return
    protocol_path = OUT / "protocol_constants_mechA.json"
    if not protocol_path.exists():
        selection = tune()
        (OUT / "csv").mkdir(parents=True, exist_ok=True)
        stats = [save_partition(seed) for seed in SEEDS_CONFIRM]
        pd.DataFrame(stats).to_csv(OUT / "csv" / "splits_stats.csv", index=False)
        pred_sha = write_predictions()
        protocol_sha = write_protocol(selection)
    else:
        pred_sha = json.loads((OUT / "predictions_mechA.meta.json").read_text(encoding="utf-8"))["sha256"]
        protocol_sha = json.loads((OUT / "protocol_constants_mechA.meta.json").read_text(encoding="utf-8"))["sha256"]
        if _sha(OUT / "predictions_mechA.json") != pred_sha or _sha(protocol_path) != protocol_sha:
            _questions("预登记或锁参文件与写入时的 sha256 不一致。\n")
            return
    jobs = confirm_jobs(pred_sha, protocol_sha)
    if not (OUT / "ETA.md").exists():
        timed = run_pool(jobs[:3])
        samples = [seconds for job, seconds in timed if (ROOT / job["dest"] / "DONE").exists()]
        if len(samples) >= 3:
            write_eta(samples[:3])
        run_pool(jobs[3:])
    else:
        run_pool(jobs)
    _finish()

if __name__ == "__main__":
    main()
