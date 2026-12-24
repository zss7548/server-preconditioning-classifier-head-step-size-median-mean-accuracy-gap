import csv
import hashlib
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import m7_run as runner
from m7_keys import AGGS, HOLM_ALPHA, LONG, PRIMARY, WINDOWS

OUT = runner.OUT
SUMMARY = OUT / "summary"
TEMP = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=8))

def _now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _mean(values):
    vals = [float(v) for v in values]
    return sum(vals) / float(len(vals))

def _cell(value):
    if value is None or (isinstance(value, float) and value != value):
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".16g")
    return str(value)

def _dump(rows, name):
    SUMMARY.mkdir(parents=True, exist_ok=True)
    columns, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                columns.append(key)
                seen.add(key)
    if not columns:
        columns = ["empty"]
    path = SUMMARY / name
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in columns})
    text = path.read_text(encoding="utf-8")
    if len(text.splitlines()) != len(rows) + 1:
        raise RuntimeError(f"{name} row count drifted")
    return text

def _window(by_round, rounds, field):
    props = []
    for rnd in rounds:
        value = by_round.get(int(rnd), {}).get(field)
        if value is None or value != value:
            return None
        props.append(float(value))
    return _mean(props) * 100.0, [item * 100.0 for item in props]

def _sd(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        return None
    return float(array.std(ddof=1))

def _paired(diffs):
    array = np.asarray(list(diffs), dtype=np.float64)
    n = int(array.size)
    if n < 2:
        return None
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    se = sd / np.sqrt(n)
    df = n - 1
    tstat = mean / se if se else 0.0
    pvalue = float(2 * stats.t.sf(abs(tstat), df))
    tcrit = float(stats.t.ppf(0.975, df))
    return {
        "n": n, "mean": mean, "sd": sd, "t": float(tstat), "df": df, "p": pvalue,
        "low": mean - tcrit * se, "high": mean + tcrit * se,
        "positive": int(np.sum(array > 0)), "negative": int(np.sum(array < 0)),
        "tcrit": tcrit,
    }

def _holm(p1, p2):
    pairs = [("P1", p1), ("P2", p2)]
    ordered = sorted(pairs, key=lambda item: item[1])
    adjusted = {}
    running = 0.0
    for rank, (name, pvalue) in enumerate(ordered):
        running = max(running, min(1.0, pvalue * (2 - rank)))
        adjusted[name] = running
    return adjusted

def _sign_flip(diffs):
    array = np.asarray(diffs, dtype=np.float64)
    positive = 0
    lowest = None
    n = array.size
    for mask in range(1 << n):
        signed = np.array([array[i] if (mask >> i) & 1 else -array[i] for i in range(n)])
        mean = float(signed.mean())
        if mean > 0:
            positive += 1
        lowest = mean if lowest is None else min(lowest, mean)
    return {"patterns": 1 << n, "positive_means": positive, "lowest_mean": lowest}

def _load_metrics(path):
    frame = pd.read_parquet(path / "metrics.parquet")
    out = {}
    for row in frame.to_dict("records"):
        out[int(row["round"])] = row
    return out

def _jobs():
    plan = OUT / "RUN_PLAN.json"
    if not plan.exists():
        return []
    return json.loads(plan.read_text(encoding="utf-8"))["jobs"]

def _score_job(job, field="test_acc", window="primary"):
    dest = Path(job["dest"])
    if not (dest / "metrics.parquet").exists():
        return None
    by_round = _load_metrics(dest)
    rounds = WINDOWS[window]
    if window == "long":
        scored = _window(by_round, rounds, field)
        return None if scored is None else scored[0]
    scored = _window(by_round, rounds, field)
    return None if scored is None else scored[0]

def _index(jobs):
    found = {}
    for job in jobs:
        if job.get("phase") != "confirm":
            continue
        key = (job["group"], job["method_key"], job["agg"], job["eta_panel"], int(job["full_seed"]))
        found.setdefault(key, job)
    return found

def _pick(index, group, method, agg, panel, seed):
    return index.get((group, method, agg, panel, int(seed)))

def collect():
    jobs = [job for job in _jobs() if job.get("phase") == "confirm"]
    index = _index(jobs)
    runs, curves, windows, freeze_rows, anomalies = [], [], [], [], []
    for job in jobs:
        dest = Path(job["dest"])
        healthy = (dest / "DONE").exists() and (dest / "metrics.parquet").exists()
        reason = "" if healthy else ("STOP" if (dest / "STOP").exists() else "missing")
        if (dest / "STOP").exists():
            anomalies.append({"run_id": job["run_id"], "kind": "STOP", "detail": (dest / "STOP").read_text(encoding="utf-8").strip()})
        if (dest / "FAILED").exists():
            anomalies.append({"run_id": job["run_id"], "kind": "FAILED", "detail": (dest / "FAILED").read_text(encoding="utf-8").strip().splitlines()[-1:]})
        record = {
            "run_id": job["run_id"], "group": job["group"], "method_key": job["method_key"],
            "agg": job["agg"], "eta": job["eta"], "eta_panel": job["eta_panel"],
            "gamma": job["gamma"], "rho": job["rho"], "freeze_mode": job["freeze_mode"],
            "model": job["model"], "full_seed": int(job["full_seed"]), "seed_slot": job["seed_slot"],
            "end": int(job["end"]), "healthy": healthy, "reason": reason,
        }
        if healthy:
            by_round = _load_metrics(dest)
            for name, rounds in WINDOWS.items():
                if name == "long" and int(job["end"]) < 1000:
                    continue
                scored = _window(by_round, rounds, "test_acc")
                val = _window(by_round, rounds, "val_acc")
                if scored is None:
                    continue
                record[f"{name}_test"] = scored[0]
                record[f"{name}_val"] = None if val is None else val[0]
                record[f"{name}_sd"] = _sd(scored[1])
                record[f"{name}_worst2"] = _mean(sorted(scored[1])[:2]) if name == "primary" else None
                windows.append({
                    "run_id": job["run_id"], "window": name, "test_pct": scored[0],
                    "val_pct": None if val is None else val[0], "sd_pp": _sd(scored[1]),
                    "loss_mean": _mean([float(by_round[r]["test_loss"]) for r in rounds if by_round.get(r, {}).get("test_loss") is not None]),
                })
            last = by_round.get(int(job["end"]), {})
            record["final_test"] = None if last.get("test_acc") is None else float(last["test_acc"]) * 100.0
            record["final_loss"] = last.get("test_loss")
            for rnd, row in by_round.items():
                if rnd % 10 == 0:
                    curves.append({
                        "run_id": job["run_id"], "group": job["group"], "method_key": job["method_key"],
                        "agg": job["agg"], "eta_panel": job["eta_panel"], "full_seed": int(job["full_seed"]),
                        "round": int(rnd), "test_acc": row.get("test_acc"), "test_loss": row.get("test_loss"),
                        "val_acc": row.get("val_acc"), "val_loss": row.get("val_loss"),
                    })
            if job["freeze_mode"] in ("sf", "ff"):
                trace_path = dest / "freeze_trace.jsonl"
                if trace_path.exists():
                    trace = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                    freeze_rows.append({
                        "run_id": job["run_id"], "freeze_mode": job["freeze_mode"], "rho": job["rho"],
                        "rounds": len(trace),
                        "all_head_equal": all(bool(item["head_equal_init"]) for item in trace),
                        "max_client_head_disp": max(float(item["max_client_head_disp"]) for item in trace),
                        "min_backbone": min(float(item["norm_backbone"]) for item in trace),
                        "max_head_update": max(float(item["norm_head_update"]) for item in trace),
                    })
        runs.append(record)
    return runs, curves, windows, freeze_rows, anomalies, index

def _method_score(index, group, method, agg, panel, seed, field="test"):
    job = _pick(index, group, method, agg, panel, seed)
    if job is None:
        return None
    return _score_job(job, "test_acc" if field == "test" else "val_acc")

def _contrast_rows(index, seeds):
    rows = []

    def add(name, left, right, panel, group_l, group_r):
        for seed in seeds:
            gaps = {}
            ok = True
            for agg in AGGS:
                a = _method_score(index, group_l, left, agg, panel, seed)
                b = _method_score(index, group_r, right, agg, panel, seed)
                if a is None or b is None:
                    ok = False
                    break
                gaps[agg] = a - b
            if not ok:
                rows.append({"contrast": name, "panel": panel, "seed": int(seed), "status": "missing"})
                continue
            rows.append({
                "contrast": name, "panel": panel, "seed": int(seed), "status": "ok",
                "umean_pp": gaps["umean"], "cwmed_pp": gaps["cwmed"],
                "I_pp": gaps["cwmed"] - gaps["umean"],
            })
    add("SF_minus_L1", "SF", "L1", "historical", "A1", "A1")
    add("SF_minus_FF", "SF", "FF", "historical", "A1", "A1")
    add("SF_minus_Lt", "SF", "Lt", "historical", "A1", "A1")
    add("SF_minus_Ht", "SF", "Ht", "historical", "A2", "A2")
    add("H1_minus_L1", "H1", "L1", "historical", "A2", "A1")
    add("Ht_minus_Lt", "Ht", "Lt", "historical", "A2", "A1")
    add("SF_minus_L1_swap", "SF", "L1", "swapped", "B", "B")
    add("SF_minus_FF_swap", "SF", "FF", "swapped", "B", "B")
    return rows

def _family(rows, contrast):
    chosen = [row for row in rows if row["contrast"] == contrast and row.get("status") == "ok" and row.get("I_pp") is not None]
    if len(chosen) < 2:
        return {"contrast": contrast, "status": "incomplete", "n": len(chosen)}
    stats_row = _paired([row["I_pp"] for row in chosen])
    stats_row["contrast"] = contrast
    stats_row["status"] = "complete" if len(chosen) == 8 else "partial"
    stats_row["diffs"] = [row["I_pp"] for row in chosen]
    return stats_row

def _common(index, seeds):
    rows = []
    for panel, group in (("historical", "A1"), ("swapped", "B")):
        for seed in seeds:
            item = {"panel": panel, "seed": int(seed)}
            ok = True
            for method in ("L1", "SF", "FF"):
                for agg in AGGS:
                    score = _method_score(index, group, method, agg, panel, seed)
                    item[f"{method}_{agg}"] = score
                    ok = ok and score is not None
            if not ok:
                item["status"] = "missing"
            else:
                item["status"] = "ok"
                item["I_SF_L1"] = (item["SF_cwmed"] - item["SF_umean"]) - (item["L1_cwmed"] - item["L1_umean"])
                item["I_SF_FF"] = (item["SF_cwmed"] - item["SF_umean"]) - (item["FF_cwmed"] - item["FF_umean"])
                item["D_SF"] = item["SF_cwmed"] - item["SF_umean"]
            rows.append(item)
    return rows

def _rho(index, seeds):
    order = [("FF", "0", "A1"), ("R25", "0.25", "C"), ("R50", "0.50", "C"), ("SF", "1", "A1"), ("R200", "2.00", "C")]
    rows = []
    for seed in seeds:
        for agg in AGGS:
            previous = None
            for method, rho, group in order:
                score = _method_score(index, group, method, agg, "historical", seed)
                sf = _method_score(index, "A1", "SF", agg, "historical", seed)
                rows.append({
                    "seed": int(seed), "agg": agg, "rho": rho, "method_key": method,
                    "test_pct": score,
                    "adjacent_pp": None if previous is None or score is None else score - previous,
                    "minus_sf_pp": None if score is None or sf is None else score - sf,
                })
                if score is not None:
                    previous = score
    return rows

def _long(index, seeds):
    rows = []
    for method in ("SF", "FF", "L1", "Lt"):
        group = "D" if method in ("SF", "FF") else "G"
        parent = "A1"
        for seed in seeds:
            for agg in AGGS:
                early = _method_score(index, parent, method, agg, "historical", seed)
                job = _pick(index, group, method, agg, "historical", seed)
                late = None if job is None else _score_job(job, "test_acc", "long")
                rows.append({
                    "method_key": method, "agg": agg, "seed": int(seed),
                    "early_410_500": early, "late_910_1000": late,
                    "change_pp": None if early is None or late is None else late - early,
                })
    return rows

def _rn(index, seeds):
    rows = []
    for group, slots in (("E1", seeds[:4]), ("E2", seeds[4:])):
        for seed in slots:
            for method in ("L1", "SF", "FF"):
                for agg in AGGS:
                    score = _method_score(index, group, method, agg, "rn", seed)
                    rows.append({"group": group, "method_key": method, "agg": agg, "seed": int(seed), "test_pct": score})
    return rows

def _probe_tables():
    path = OUT / "probe_results.jsonl"
    if not path.exists():
        return [], []
    results = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            row["lambda"] = str(row["lambda"])
            results.append(row)
    index = {}
    for row in results:
        if str(row["lambda"]) != "0.001":
            continue
        index[(row["run_id"], int(row["round"]))] = row
    pairs = []
    plan = {job["run_id"]: job for job in _jobs()}
    for (run_id, rnd), row in index.items():
        job = plan.get(run_id)
        if job is None or job["method_key"] != "SF":
            continue
        other_id = run_id.replace("_SF_", "_FF_")
        other = index.get((other_id, rnd))
        if other is None:
            continue
        native = (float(row["native_test_acc"]) - float(other["native_test_acc"])) * 100.0
        bias = (float(row["bias_test_acc"]) - float(other["bias_test_acc"])) * 100.0
        probed = (float(row["test_acc"]) - float(other["test_acc"])) * 100.0
        pairs.append({
            "agg": job["agg"], "seed": int(job["full_seed"]), "round": rnd, "panel": job["eta_panel"],
            "native_pp": native, "bias_pp": bias, "probe_pp": probed,
            "native_minus_bias_pp": native - bias, "native_minus_probe_pp": native - probed,
        })
    return results, pairs

def _fmt(value):
    if value is None:
        return "NA"
    if isinstance(value, float):
        return format(value, ".6g")
    return str(value)

def _md_table(rows, columns):
    if not rows:
        return "无。"
    head = "| " + " | ".join(columns) + " |"
    bar = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(_fmt(row.get(column)) for column in columns) + " |" for row in rows]
    return "\n".join([head, bar, *body])

def _family_text(stats_row, adjusted):
    if stats_row.get("status") != "complete":
        return f"{stats_row['contrast']} 主族未齐，n={stats_row.get('n', 0)}，只作暂报。"
    name = stats_row["contrast"]
    holm = adjusted.get("P1" if name == "SF_minus_L1" else "P2")
    inside = stats_row["low"] > 0.5 or stats_row["high"] < -0.5
    return (
        f"{name} 均值 {_fmt(stats_row['mean'])} pp，SD {_fmt(stats_row['sd'])}，"
        f"95% 区间 [{_fmt(stats_row['low'])}, {_fmt(stats_row['high'])}]，"
        f"双侧 p {_fmt(stats_row['p'])}，Holm p {_fmt(holm)}，"
        f"正向 {stats_row['positive']}/8。"
        f"区间{'完整落在 ±0.5 pp 之外' if inside else '没有完整落在 ±0.5 pp 的同一侧'}。"
    )

def analyze(deliver=True):
    runs, curves, windows, freeze_rows, anomalies, index = collect()
    seeds = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8")).get("seeds", []) if (OUT / "RUN_PLAN.json").exists() else []
    contrasts = _contrast_rows(index, seeds)
    p1 = _family(contrasts, "SF_minus_L1")
    p2 = _family(contrasts, "SF_minus_FF")
    adjusted = {}
    if p1.get("status") == "complete" and p2.get("status") == "complete":
        adjusted = _holm(p1["p"], p2["p"])
        p1["holm"] = adjusted["P1"]
        p2["holm"] = adjusted["P2"]
        p1["sign_flip"] = _sign_flip(p1["diffs"])
        p2["sign_flip"] = _sign_flip(p2["diffs"])
    common = _common(index, seeds)
    rho = _rho(index, seeds)
    long_rows = _long(index, seeds)
    rn_rows = _rn(index, seeds)
    probe_results, probe_pairs = _probe_tables()
    per_seed = []
    for run in runs:
        if run.get("primary_test") is None:
            continue
        per_seed.append({
            "full_seed": run["full_seed"], "seed_slot": run["seed_slot"], "group": run["group"],
            "method_key": run["method_key"], "agg": run["agg"], "eta_panel": run["eta_panel"],
            "rho": run["rho"], "primary_test": run.get("primary_test"), "primary_val": run.get("primary_val"),
            "final_test": run.get("final_test"), "w310_test": run.get("w310_test"), "w110_test": run.get("w110_test"),
        })
    names = {
        "runs.csv": runs, "per_seed.csv": per_seed, "contrasts.csv": contrasts,
        "common_eta.csv": common, "rho.csv": rho, "long.csv": long_rows, "rn.csv": rn_rows,
        "probe_results.csv": probe_results, "probe_pairs.csv": probe_pairs,
        "freeze_checks.csv": freeze_rows, "windows.csv": windows, "curves.csv": curves,
        "anomalies.csv": anomalies,
    }
    embedded = []
    for name, rows in names.items():
        text = _dump(rows, name)
        embedded.append((name, text, len(rows)))
    _audit(runs, contrasts)
    done = {}
    for run in runs:
        done[run["group"]] = done.get(run["group"], 0) + int(bool(run["healthy"]))
    plan_counts = {}
    for job in _jobs():
        if job.get("phase") == "confirm":
            plan_counts[job["group"]] = plan_counts.get(job["group"], 0) + 1
    matrix = [{"group": group, "done": done.get(group, 0), "planned": plan_counts.get(group, 0)} for group in plan_counts]
    skipped = []
    skip_path = OUT / "SKIPPED.json"
    if skip_path.exists():
        skipped = json.loads(skip_path.read_text(encoding="utf-8"))
    started = json.loads((OUT / "T0.json").read_text(encoding="utf-8-sig")) if (OUT / "T0.json").exists() else {}
    lines = [
        "# M7 过夜确认",
        "",
        f"生成时间 {_now()}。T0 {started.get('t0', 'NA')}。这是预先锁定的确认，不是看过结果后追加的检验。",
        "",
        "## 第一页",
        "",
        _md_table(matrix, ["group", "done", "planned"]),
        "",
        _family_text(p1, adjusted),
        _family_text(p2, adjusted),
        "",
        "共同 η 面板、ρ、长程、RN 和探针若未完成则为 NA。主检验不因为这些缺项而改口。",
        "",
        "### 共同 η",
        "",
        _panel_text(common, "historical"),
        _panel_text(common, "swapped"),
        "",
        "### 跳过的组",
        "",
        _md_table(skipped, ["group", "reason"]) if skipped else "没有跳过的组。",
        "",
        "### 符号翻转",
        "",
        f"P1 {_fmt((p1.get('sign_flip') or {}).get('positive_means'))} / {_fmt((p1.get('sign_flip') or {}).get('patterns'))} 个符号模式均值为正，最低均值 {_fmt((p1.get('sign_flip') or {}).get('lowest_mean'))}。",
        f"P2 {_fmt((p2.get('sign_flip') or {}).get('positive_means'))} / {_fmt((p2.get('sign_flip') or {}).get('patterns'))} 个符号模式均值为正，最低均值 {_fmt((p2.get('sign_flip') or {}).get('lowest_mean'))}。",
        "",
        "## 绝对差",
        "",
        "下面是主对照的逐种子绝对差。I 是选择性差，cwmed 差减 umean 差。",
        "",
        _md_table(
            [row for row in contrasts if row["contrast"] in ("SF_minus_L1", "SF_minus_FF")],
            ["contrast", "panel", "seed", "status", "umean_pp", "cwmed_pp", "I_pp"],
        ),
        "",
        "## 探针",
        "",
        f"探针行 {len(probe_results)}，SF 减 FF 的同轮对照 {len(probe_pairs)}。未收敛 {sum(1 for row in probe_results if not row.get('success'))}。",
        "第 500 轮单点不与 410–500 的窗口均值相减。",
        "",
        _md_table([row for row in probe_pairs if int(row["round"]) == 500], ["panel", "agg", "seed", "native_pp", "bias_pp", "probe_pp", "native_minus_bias_pp", "native_minus_probe_pp"]),
        "",
        "## 附录",
        "",
    ]
    for name, text, nrows in embedded:
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"数据行 {nrows}。")
        lines.append("")
        lines.append("```csv")
        lines.append(text.rstrip("\n"))
        lines.append("```")
        lines.append("")
    lines.append("## 结果位置")
    lines.append("")
    lines.append(f"- 报告：{OUT / 'M7_ALL_IN_ONE.md'}")
    lines.append(f"- 日志：{OUT}")
    lines.append(f"- 代码：{runner.CODE}")
    document = "\n".join(lines) + "\n"
    if document.count("```") % 2 != 0:
        raise RuntimeError("fence count is odd")
    dest = OUT / "M7_ALL_IN_ONE.md"
    dest.write_text(document, encoding="utf-8")
    (OUT / "M7_REVIEW.md").write_text(
        "\n".join([
            "# M7 复核",
            "",
            f"{_now()} 由原日志重算。主族 P1 状态 {p1.get('status')}，P2 状态 {p2.get('status')}。",
            f"冻结校验 {len(freeze_rows)} 条，异常 {len(anomalies)} 条。",
            "",
        ]),
        encoding="utf-8",
    )
    digest = _sha(dest)
    (OUT / "M7_ALL_IN_ONE.md.sha256").write_text(digest + "\n", encoding="utf-8")
    if deliver:
        _package(dest)
    print(f"REPORT {dest} {digest}", flush=True)
    return dest

def _panel_text(rows, panel):
    chosen = [row for row in rows if row["panel"] == panel and row.get("status") == "ok"]
    if len(chosen) < 2:
        return f"{panel} 面板未齐，n={len(chosen)}。"
    p1 = _paired([row["I_SF_L1"] for row in chosen])
    p2 = _paired([row["I_SF_FF"] for row in chosen])
    return (
        f"{panel} n={p1['n']}，I(SF,L1) {_fmt(p1['mean'])} [{_fmt(p1['low'])}, {_fmt(p1['high'])}]，"
        f"I(SF,FF) {_fmt(p2['mean'])} [{_fmt(p2['low'])}, {_fmt(p2['high'])}]。"
    )

def _audit(runs, contrasts):
    problems = []
    for run in runs:
        if not run["healthy"]:
            continue
        dest = Path(OUT / "confirm" / run["run_id"])
        if not dest.exists():
            dest = Path(run["run_id"])
        metrics = pd.read_parquet(Path(json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))["jobs"][0]["dest"]).parent / run["run_id"] / "metrics.parquet") if False else None
        path = OUT / "confirm" / run["run_id"]
        if not (path / "clients.parquet").exists():
            continue
        clients = pd.read_parquet(path / "clients.parquet")
        diag = pd.read_parquet(path / "update_diag.parquet")
        expected_clients = 10 * (1000 - 500 if int(run["end"]) == 1000 else 500)
        if int(run["end"]) == 1000:
            expected_clients = 5000
        elif int(run["end"]) == 500:
            expected_clients = 5000
        if len(clients) != expected_clients:
            problems.append(f"{run['run_id']} clients {len(clients)} != {expected_clients}")
        eval_rounds = diag["round"].astype(int)
        if int(run["end"]) == 500 and len(eval_rounds) != 50:
            problems.append(f"{run['run_id']} diag {len(eval_rounds)}")
    back = pd.read_csv(SUMMARY / "contrasts.csv", dtype=str)
    if len(back) != len(contrasts):
        problems.append("contrast csv row count")
    (OUT / "AUDIT.json").write_text(json.dumps({"problems": problems, "written_at": _now()}, indent=2) + "\n", encoding="utf-8")
    if problems:
        (OUT / "AUDIT_DIFF.md").write_text("# 复核差异\n\n" + "\n".join(f"- {item}" for item in problems) + "\n", encoding="utf-8")

def _package(report):
    zip_path = OUT / "m7_overnight_pkg.zip"
    seen = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for folder, root in ((runner.CODE, runner.CODE.parent), (OUT, OUT.parent)):
            for path in folder.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix in {".pt", ".pyc", ".zip", ".parquet", ".jsonl"} or path.name.endswith(".npy"):
                    continue
                parts = set(path.parts)
                if "data" in parts or "__pycache__" in parts or "checkpoints" in parts:
                    continue
                if path.suffix == ".log":
                    continue
                rel = str(path.relative_to(root)).replace("\\", "/")
                if rel in seen:
                    continue
                seen.add(rel)
                archive.write(path, rel)
    (OUT / "m7_overnight_pkg.zip.sha256").write_text(_sha(zip_path) + "\n", encoding="utf-8")
    TEMP.mkdir(parents=True, exist_ok=True)
    for src in (report, OUT / "M7_ALL_IN_ONE.md.sha256", zip_path, OUT / "m7_overnight_pkg.zip.sha256", OUT / "M7_REVIEW.md"):
        if src.exists():
            (TEMP / src.name).write_bytes(src.read_bytes())
