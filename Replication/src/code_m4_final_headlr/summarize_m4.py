import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

import m4_run as runner
from m4_stats import (
    AGGS,
    METHODS,
    WINDOW,
    compensation_call,
    confirm_jobs,
    effects_from_window,
    gkey,
    mean_sd_se_ci,
    select_cell,
    window_mean,
)

CODE = runner.CODE
OUT = runner.OUT
TEMP = Path(__file__).resolve().parent
MAIN = Path(__file__).resolve().parent
LABELS = {
    "compensated_within_0.5pp": "在既定设置与有限搜索预算下，L_star 达到对 H_star 的 0.5 pp 实际补偿标准。",
    "H_still_above_0.5pp": "相当有限头部调参后，H 仍有超过容差的选择性优势。",
    "unresolved_within_0.5pp": "未能分辨是否在 0.5 pp 内补偿。",
}

def _records(path):
    frame = pd.read_parquet(path)
    return frame.to_dict("records")

def _dev_score(job):
    path = Path(job["historical_path"]) if job.get("reused_historical") else Path(job["dest"])
    if not (path / "DONE").exists():
        return None, None
    metrics = path / "metrics.parquet"
    try:
        score = window_mean(_records(metrics), "val_acc") * 100.0
    except RuntimeError:
        return None, sha256_file(metrics)
    return score, sha256_file(metrics)

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def select_and_confirm_plan():
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    by_cell = {}
    provenance = []
    for job in plan["jobs"]:
        score, digest = _dev_score(job)
        key = (job["method"], job["agg"])
        by_cell.setdefault(key, {})
        by_cell[key].setdefault(float(job["gamma"]), {})[int(job["full_seed"])] = score
        provenance.append({
            "run_id": job["run_id"],
            "gamma": job["gamma"],
            "score_pct": score,
            "metrics_sha256": digest,
            "reused_historical": bool(job.get("reused_historical")),
        })
    selection = {}
    for method in METHODS:
        for agg in AGGS:
            selection[f"{method}_{agg}"] = select_cell(by_cell[(method, agg)])
    payload = {
        "written_at": runner.now(),
        "cells": selection,
        "inputs": provenance,
    }
    text = json.dumps(payload, indent=2) + "\n"
    path = OUT / "TUNING_SELECTION.json"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise RuntimeError("TUNING_SELECTION.json already frozen with different contents")
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    seeds = json.loads((OUT / "SEED_LOCK.json").read_text(encoding="utf-8"))["confirm_seeds"]
    keyed = {(method, agg): selection[f"{method}_{agg}"] for method in METHODS for agg in AGGS}
    specs = confirm_jobs(keyed, seeds)
    jobs = []
    for spec in specs:
        run_id = runner.confirm_run_id(spec["method"], spec["agg"], spec["gamma"], spec["full_seed"])
        jobs.append({
            "run_id": run_id,
            "method": spec["method"],
            "agg": spec["agg"],
            "gamma": spec["gamma"],
            "step": spec["step"],
            "local_lr": 0.01,
            "full_seed": int(spec["full_seed"]),
            "end": 500,
            "phase": "confirm",
            "record_diag": True,
            "model": "smallcnn",
            "dest": str(OUT / "confirm" / run_id),
        })
    lock = {
        "written_at": runner.now(),
        "seeds": seeds,
        "cells": selection,
        "job_count": len(jobs),
        "rule": "per cell run gamma_star and 1.00; run gamma 1 once when it is selected; blocked cells run only gamma 1 and cannot pass the formal rule",
    }
    runner._write_frozen(OUT / "CONFIRM_LOCK.json", lock)
    runner._write_frozen(OUT / "CONFIRM_RUN_PLAN.json", {"written_at": runner.now(), "jobs": jobs})
    print(f"CONFIRM_PLAN jobs={len(jobs)}", flush=True)
    return jobs

def _load_confirm_score(job, field):
    dest = Path(job["dest"])
    if not (dest / "DONE").exists():
        return None
    return window_mean(_records(dest / "metrics.parquet"), field) * 100.0

def _ci_row(values, tcrit):
    stats = mean_sd_se_ci(values, tcrit)
    if stats["sd"] == 0.0:
        pvalue = 1.0 if stats["mean"] == 0.0 else 0.0
    else:
        tstat = stats["mean"] / stats["se"]
        pvalue = float(2.0 * student_t.sf(abs(tstat), stats["n"] - 1))
    stats["exploratory_p_two_sided"] = pvalue
    return stats

def summarize():
    summary = OUT / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    selection = json.loads((OUT / "TUNING_SELECTION.json").read_text(encoding="utf-8"))
    confirm = json.loads((OUT / "CONFIRM_RUN_PLAN.json").read_text(encoding="utf-8"))
    jobs = confirm["jobs"]
    rows = []
    for job in jobs:
        rows.append({
            **{k: job[k] for k in ("run_id", "method", "agg", "gamma", "full_seed")},
            "done": (Path(job["dest"]) / "DONE").exists(),
            "stop": (Path(job["dest"]) / "STOP").exists(),
            "test_pct": _load_confirm_score(job, "test_acc"),
            "val_pct": _load_confirm_score(job, "val_acc"),
        })
    per_run = pd.DataFrame(rows)
    per_run.to_csv(summary / "confirm_windows.csv", index=False)
    _assert_client_identity(jobs)
    planned = len(jobs)
    stopped = int(per_run["stop"].sum())
    finished = int(per_run["done"].sum())
    blocked = [name for name, cell in selection["cells"].items() if cell["status"] != "selected"]
    formal_ok = finished == planned and stopped == 0 and not blocked
    seeds = sorted(per_run["full_seed"].unique())
    tcrit = float(student_t.ppf(0.975, 7))
    star = {}
    anchor = {}
    seed_rows = []
    complete_seeds = []
    for seed in seeds:
        part = per_run[per_run["full_seed"] == seed]
        ok = True
        record = {"seed": int(seed)}
        for method in METHODS:
            for agg in AGGS:
                cell = selection["cells"][f"{method}_{agg}"]
                gamma_star = cell.get("selected_gamma")
                for tag, gamma in (("1", "1.00"), ("star", gamma_star)):
                    if gamma is None:
                        ok = False
                        record[f"A_{method}_{agg}_{tag}"] = None
                        continue
                    hit = part[(part["method"] == method) & (part["agg"] == agg) & (part["gamma"] == gamma)]
                    value = None if hit.empty else hit.iloc[0]["test_pct"]
                    record[f"A_{method}_{agg}_{tag}"] = value
                    if value is None:
                        ok = False
                    elif tag == "1":
                        anchor[(method, agg, int(seed))] = float(value)
                    else:
                        star[(method, agg, int(seed))] = float(value)
        seed_rows.append(record)
        if ok:
            complete_seeds.append(int(seed))
    effects = []
    if complete_seeds and not blocked:
        e0 = effects_from_window({key: anchor[key] for key in anchor if key[2] in complete_seeds})
        estar = effects_from_window({key: star[key] for key in star if key[2] in complete_seeds})
        by_seed_0 = {row["seed"]: row for row in e0}
        by_seed_star = {row["seed"]: row for row in estar}
        for seed in complete_seeds:
            effects.append({
                "seed": seed,
                "D_H1": by_seed_0[seed]["D_H"],
                "D_L1": by_seed_0[seed]["D_L"],
                "E0": by_seed_0[seed]["E"],
                "D_Hstar": by_seed_star[seed]["D_H"],
                "D_Lstar": by_seed_star[seed]["D_L"],
                "Estar": by_seed_star[seed]["E"],
                "B": by_seed_0[seed]["E"] - by_seed_star[seed]["E"],
                "Gm": by_seed_star[seed]["Gm"],
                "Gu": by_seed_star[seed]["Gu"],
                **{key: seed_rows[seeds.index(seed)][key] for key in seed_rows[0] if key != "seed"},
            })
    effect_frame = pd.DataFrame(effects)
    effect_frame.to_csv(summary / "per_seed_effects.csv", index=False)
    stats = {}
    call = None
    if formal_ok and len(effect_frame) == 8:
        for name, column in (("E0", "E0"), ("E*", "Estar"), ("B", "B"), ("Gm", "Gm"), ("Gu", "Gu")):
            stats[name] = _ci_row([float(v) for v in effect_frame[column].tolist()], tcrit)
        call = compensation_call(stats)
        call["formal"] = True
    else:
        call = {"label": "not_applicable", "attribute_to_head_tuning": False, "formal": False}
    (summary / "decision.json").write_text(json.dumps({
        "tcrit_df7": tcrit,
        "formal": formal_ok and len(effect_frame) == 8,
        "planned_confirm": planned,
        "done_confirm": finished,
        "stop_confirm": stopped,
        "blocked_cells": blocked,
        "call": call,
        "stats": stats,
    }, indent=2) + "\n", encoding="utf-8")
    _plot(effect_frame)
    _write_report(selection, per_run, effect_frame, call, stats, tcrit, planned, finished, stopped, blocked)
    _write_followups(call, stats)
    _package()

def _assert_client_identity(jobs):
    cols = ["round", "client_id", "n_i", "K_i", "local_lr", "cum_lr"]
    baseline = {}
    for job in jobs:
        dest = Path(job["dest"])
        if not (dest / "clients.parquet").exists() or not (dest / "DONE").exists():
            continue
        frame = pd.read_parquet(dest / "clients.parquet")[cols].reset_index(drop=True)
        seed = int(job["full_seed"])
        if seed not in baseline:
            baseline[seed] = frame
        elif not frame.equals(baseline[seed]):
            raise RuntimeError(f"client stream mismatch for seed {seed}: {job['run_id']}")

def _plot(frame):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        (OUT / "summary" / "figure_note.txt").write_text(f"matplotlib unavailable: {exc}\n", encoding="utf-8")
        return
    if frame.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(int(s)) for s in frame["seed"]], frame["Estar"], color="#4C78A8")
    ax.axhline(0.5, color="#E45756", linestyle="--", label="0.5 pp")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("confirm seed")
    ax.set_ylabel("E* (pp)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "summary" / "Estar_by_seed.png", dpi=120)
    plt.close(fig)

def _fmt(stats, name):
    row = stats[name]
    return f"{row['mean']:+.3f} [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]"

def _write_report(selection, per_run, effects, call, stats, tcrit, planned, finished, stopped, blocked):
    lines = [
        "# M4 完整训练头部步幅收尾报告",
        "",
        "> 开发种子 7001/7002 选 gamma。确认主窗口是官方测试集第 410 到 500 轮、每 10 轮一个点。0.5 pp 是这次预先写下的容差，不是通用发表门槛。历史测试集和验证集都已暴露。",
        "",
        "## 1. 完成度",
        "",
        f"- 确认计划 {planned} 条，完成 {finished} 条，数值停止 {stopped} 条。",
        f"- 被阻断、不能选出 gamma 的格子：{blocked or '无'}。",
        f"- 配对 t 的 df=7 临界值（scipy）：{tcrit:.6f}。",
        "",
        "## 2. 开发选参",
        "",
    ]
    for name, cell in selection["cells"].items():
        lines.append(
            f"- `{name}`：{cell['status']}，选中 `{cell.get('selected_gamma')}`，"
            f"边界 `{cell.get('boundary')}`，无效档 `{cell.get('invalid')}`。"
        )
    lines.extend(["", "## 3. 逐种子主窗口测试精度（%）", ""])
    if not effects.empty:
        cols = [c for c in effects.columns if c == "seed" or c.startswith("A_") or c in ("E0", "Estar", "B", "Gm", "Gu", "D_H1", "D_L1", "D_Hstar", "D_Lstar")]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---:"] * len(cols)) + "|")
        for _, row in effects.iterrows():
            vals = []
            for col in cols:
                value = row[col]
                vals.append(str(int(value)) if col == "seed" else f"{float(value):.3f}")
            lines.append("| " + " | ".join(vals) + " |")
    else:
        lines.append("没有足够的完整配对可以填主表。")
    lines.extend(["", "## 4. 区间和预先规则", ""])
    if call.get("formal") and stats:
        lines.append(f"- E0：{_fmt(stats, 'E0')}")
        lines.append(f"- E*：{_fmt(stats, 'E*')}")
        lines.append(f"- B：{_fmt(stats, 'B')}")
        lines.append(f"- Gm：{_fmt(stats, 'Gm')}")
        lines.append(f"- Gu：{_fmt(stats, 'Gu')}")
        lines.append("")
        lines.append(LABELS[call["label"]])
        if call["label"] == "compensated_within_0.5pp":
            if call["attribute_to_head_tuning"]:
                lines.append("同时 E0 的区间下界大于 0.5 且 B 的区间下界大于 0，所以这次头部调参把原有实质差距缩小到了容差内。")
            else:
                lines.append("E0 的区间下界并未大于 0.5，或 B 的区间下界并未大于 0。不能把调参后的接近归功于这次调参。")
        elif call["label"] == "H_still_above_0.5pp":
            lines.append("这里同时看了两种聚合器的绝对精度；D 的变化不单独被写成 H/cwmed 变好。")
        lines.append("下面这些对零的双侧 p 值只是探索性列表，不代替上面的容差判断。")
        for name in ("E0", "E*", "B", "Gm", "Gu"):
            lines.append(f"- {name} exploratory p={stats[name]['exploratory_p_two_sided']:.4g}")
    else:
        lines.append(
            f"正式规则不适用：计划 {planned}，完成 {finished}，数值停止 {stopped}，阻断格子 {blocked or '无'}。"
            "下面不使用幸存子集通过补偿规则。"
        )
    lines.extend([
        "",
        "非头部 eta 仍是原来的 umean 0.00125 和 cwmed 0.0025。gamma 只有四档。这不是对所有学习率的搜索。",
        "",
    ])
    (OUT / "REPORT_M4_FINAL_HEADLR.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    del per_run

def _write_followups(call, stats):
    draft = OUT / "paper_draft" / "draft.md"
    draft.parent.mkdir(parents=True, exist_ok=True)
    result = "M4 主结果：pending。"
    if call.get("formal"):
        result = "M4 主结果：" + LABELS.get(call["label"], call["label"])
        if stats:
            result += f" E* 均值 {stats['E*']['mean']:+.3f} pp，95% CI [{stats['E*']['ci_low']:+.3f}, {stats['E*']['ci_high']:+.3f}]。"
    text = draft.read_text(encoding="utf-8") if draft.exists() else ""
    if "M4 主结果：" in text:
        head, _sep, tail = text.partition("M4 主结果：")
        rest = tail.split("\n", 1)[1] if "\n" in tail else ""
        text = head + result + "\n" + rest
    else:
        text += "\n" + result + "\n"
    draft.write_text(text, encoding="utf-8")
    (OUT / "paper_draft" / "figure_list.csv").write_text(
        "figure_id,status,data\nF1,written,summary/Estar_by_seed.png;summary/per_seed_effects.csv\n",
        encoding="utf-8",
    )
    conclusion = result
    (MAIN / "FedAdam_Main_Summary_v14_2026-12-08.md").write_text(
        "# FedAdam 主线研究总结\n\n版本 v14｜2026-12-08。v13 不覆盖。本文只补上 M4 的结果。\n\n"
        "此前主线、历史区间和 M3C 的分叉结论见 `FedAdam_Main_Summary_v13_2026-12-08.md`。\n\n"
        f"{conclusion}\n\n"
        "M4 是固定既有非头部步长下的四档头部搜索，不是联合调参，也不是从这条局部结果自动再开实验。\n",
        encoding="utf-8",
    )
    (MAIN / "FedAdam_Research_Archive_v8_2026-12-08.md").write_text(
        "# 探索归档增量 v8\n\n2026-12-08。v7 不覆盖。\n\n"
        "M4 用真实 L_gamma 和 H_gamma 从初始化训练。开发种子仍是 7001/7002。确认种子见 `SEED_LOCK.json`。"
        "动态曲率和 F 没有进入这条更新。\n\n"
        f"{conclusion}\n",
        encoding="utf-8",
    )

def _iter_files(folder):
    for dirpath, dirnames, filenames in os.walk(folder):
        rel_dir = Path(dirpath).relative_to(folder)
        if set(rel_dir.parts) & {"data", "__pycache__"}:
            dirnames.clear()
            continue
        dirnames[:] = [name for name in dirnames if name not in {"data", "__pycache__"}]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix in {".pyc", ".sha256"} or path.name == "ckpt.pt":
                continue
            yield path, rel_dir / name

def _package():
    entries = []
    for folder, prefix in ((CODE, "code_m4_final_headlr"), (OUT, "m4_final_headlr")):
        for path, rel in _iter_files(folder):
            if path.name.endswith("_pkg.zip"):
                continue
            entries.append((path, Path(prefix) / rel, path.stat().st_size))
    hashes = []
    for path in (OUT).rglob("ckpt.pt"):
        hashes.append(f"{sha256_file(path)}  {path.relative_to(OUT).as_posix()}")
    hash_path = OUT / "CHECKPOINT_HASHES.txt"
    hash_path.write_text("\n".join(hashes) + ("\n" if hashes else ""), encoding="utf-8")
    entries.append((hash_path, Path("m4_final_headlr") / "CHECKPOINT_HASHES.txt", hash_path.stat().st_size))
    total = sum(item[2] for item in entries)
    groups = {"all": entries}
    if total > 30 * 1024 * 1024:
        code_entries = [item for item in entries if item[1].parts[0] == "code_m4_final_headlr" or item[1].suffix in {".md", ".json", ".csv", ".png", ".txt"}]
        raw_entries = [item for item in entries if item not in code_entries]
        groups = {"code": code_entries, "raw_logs": raw_entries}
    written = []
    for label, group in groups.items():
        name = "m4_final_headlr_pkg.zip" if label == "all" else f"m4_final_headlr_{label}.zip"
        dest = OUT / name
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as handle:
            for path, arc, _size in group:
                handle.write(path, arc.as_posix())
        digest = sha256_file(dest)
        sidecar = OUT / f"{name}.sha256"
        sidecar.write_text(f"{digest}  {name}\n", encoding="utf-8")
        _unpack_check(dest, digest)
        written.append((dest, sidecar, digest))
    if TEMP.exists():
        report = OUT / "REPORT_M4_FINAL_HEADLR.md"
        shutil.copy2(report, TEMP / report.name)
        for dest, sidecar, _digest in written:
            shutil.copy2(dest, TEMP / dest.name)
            shutil.copy2(sidecar, TEMP / sidecar.name)
    print("PACKAGED " + " ".join(f"{dest.name}:{digest}" for dest, _side, digest in written), flush=True)

def _unpack_check(zip_path, digest):
    check_dir = OUT / "_unpack_check"
    if check_dir.exists():
        shutil.rmtree(check_dir)
    check_dir.mkdir()
    with zipfile.ZipFile(zip_path) as handle:
        handle.extractall(check_dir)
    if sha256_file(zip_path) != digest:
        raise RuntimeError("zip hash changed during unpack check")
    names = {item.filename for item in zipfile.ZipFile(zip_path).infolist()}
    if any(name.endswith("ckpt.pt") or "/data/" in name.replace("\\", "/") for name in names):
        raise RuntimeError("zip contains a checkpoint or the data junction")
    shutil.rmtree(check_dir)
