import json
from pathlib import Path

import numpy as np
import pandas as pd

import pv_lib as pv
from phase_record import file_sha256
from pilot_lib import paired_summary

ROOT = pv.ROOT
OUT = pv.OUT
WINDOW = list(range(410, 501, 10))
CONTROLS = ("V0", "S050", "S025", "ROT_r040", "RST_c100")

def _window(path, column):
    frame = pd.read_parquet(path)
    rows = frame[frame["round"].isin(WINDOW)].sort_values("round")
    if len(rows) != len(WINDOW) or rows[column].isna().any():
        raise RuntimeError(f"missing {column} window in {path}")
    return float(rows[column].mean())

def _pv_path(block, server, mode, agg, token, seed):
    return OUT / block / f"{server}_{mode}_{agg}_{token}_s{seed}" / "metrics.parquet"

def _pp(values):
    return [100.0 * float(v) for v in values]

def _fmt(summary):
    if summary["mean"] is None:
        return "n<2"
    return (
        f"均值 {summary['mean']:.4f}，SD {summary['sd']:.4f}，"
        f"95% CI [{summary['lo95']:.4f}, {summary['hi95']:.4f}]，"
        f"90% CI [{summary['lo90']:.4f}, {summary['hi90']:.4f}]"
    )

def _control_metrics(name, seed):
    found = []
    for block in ("pt2a", "pt2b"):
        path = ROOT / "out" / "pilot" / block / f"cifar10_{name}_s{seed}" / "metrics.parquet"
        if path.exists():
            found.append(path)
    if len(found) != 1:
        raise RuntimeError(f"control {name} seed {seed} matched {found}")
    return found[0]

def _line_span(path):
    n = len(path.read_text(encoding="utf-8").splitlines())
    return f"`{path.name}` 第 1–{n} 行"

def write_report():
    pred = json.loads((OUT / "predictions_pv.meta.json").read_text(encoding="utf-8"))
    protocol0 = PROTOCOL0 = OUT / "protocol_constants_pv0.json"
    protocol = json.loads((OUT / "protocol_constants_pv.json").read_text(encoding="utf-8"))
    protocol_meta = json.loads((OUT / "protocol_constants_pv.meta.json").read_text(encoding="utf-8"))
    runs = []
    runs_path = OUT / "runs.jsonl"
    if runs_path.exists():
        runs = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pv3_starts = [row["start_time"] for row in runs if row.get("block") == "pv3" and row.get("status") == "ok"]
    lines = ["# 确认预演报告", ""]
    lines.append(f"预登记 sha256 `{pred['sha256']}`，写入 {pred['written_at']}。")
    lines.append(f"`protocol_constants_pv0.json` sha256 `{file_sha256(protocol0)}`。")
    lines.append(
        f"`protocol_constants_pv.json` sha256 `{protocol_meta['sha256']}`，写入 {protocol_meta['written_at']}。"
    )
    if pv3_starts:
        lines.append(f"其后第一个 PV-3 run 开始于 {min(pv3_starts)}。")
    lines.append("")
    lines.append("## 事实核查")
    lines.append("")
    lines.append((OUT / "FACTS_pv.md").read_text(encoding="utf-8"))
    lines.append("## 单元检查")
    lines.append("")
    lines.append((OUT / "tests_report.md").read_text(encoding="utf-8"))
    lines.append("## 划分")
    lines.append("")
    stats = json.loads((OUT / "splits" / "partition_stats.json").read_text(encoding="utf-8"))
    for row in stats:
        lines.append(
            f"- 种子 {row['full_seed']}: n {row['n_min']}/{row['n_median']}/{row['n_max']} "
            f"（最大/最小 {row['n_ratio']:.4f}），ceil(n/32) {row['k_min']}/{row['k_median']}/{row['k_max']}，"
            f"K_F {row['K_F']}，标签熵中位数 {row['entropy_median']:.4f}。"
        )
    lines.append("")
    lines.append("## PV-1 验证集窗口")
    lines.append("")
    lines.append("下表只含 val_acc。test_acc 不在这里读取。")
    lines.append("")
    for choice in protocol["choices"]:
        tokens = choice["grid_tokens"]
        if choice["extended"]:
            tokens = choice["grid_tokens"]
        lines.append(
            f"### {choice['server']} {choice['mode']} {choice['agg']}"
        )
        for token in choice["grid_tokens"]:
            vals = []
            for seed in pv.SEEDS_PV1:
                vals.append(_window(_pv_path("pv1", choice["server"], choice["mode"], choice["agg"], token, seed), "val_acc"))
            mark = " 选定" if token == choice["step_token"] else ""
            lines.append(
                f"- 步长 {token}: 种子 {pv.SEEDS_PV1[0]} {100 * vals[0]:.4f}%，"
                f"种子 {pv.SEEDS_PV1[1]} {100 * vals[1]:.4f}%，平均 {100 * sum(vals) / 2:.4f}%。{mark}"
            )
        lines.append(f"- 边缘补档：{'是' if choice['extended'] else '否'}。")
        lines.append("")
    lines.append("## PV-3 测试集")
    lines.append("")
    acc = {}
    for choice in protocol["choices"]:
        key = (choice["server"], choice["mode"], choice["agg"])
        acc[key] = {}
        for seed in pv.SEEDS_PV3:
            path = _pv_path("pv3", choice["server"], choice["mode"], choice["agg"], choice["step_token"], seed)
            acc[key][seed] = {
                "test": _window(path, "test_acc"),
                "val": _window(path, "val_acc"),
            }
            lines.append(
                f"- {choice['server']} {choice['mode']} {choice['agg']} 种子 {seed} "
                f"步长 {choice['step_token']}: test {100 * acc[key][seed]['test']:.4f}%，"
                f"val {100 * acc[key][seed]['val']:.4f}%。"
            )
    lines.append("")
    lines.append("## H1 与 H2")
    lines.append("")
    tests = []
    for server in ("sgd", "fedadam"):
        h1 = []
        h2 = []
        for seed in pv.SEEDS_PV3:
            d_e = acc[(server, "E", "umean")][seed]["test"] - acc[(server, "E", "wmean")][seed]["test"]
            d_f = acc[(server, "F", "umean")][seed]["test"] - acc[(server, "F", "wmean")][seed]["test"]
            h1.append(100.0 * (d_e - d_f))
            d_tr = acc[(server, "E", "trmean")][seed]["test"] - acc[(server, "E", "wmean")][seed]["test"]
            d_nt = acc[(server, "E", "ntrmean")][seed]["test"] - acc[(server, "E", "nova")][seed]["test"]
            h2.append(100.0 * (d_tr - d_nt))
        t1 = pv.one_sided_greater(h1)
        t2 = pv.one_sided_greater(h2)
        tests.append((f"{server} H1", t1))
        tests.append((f"{server} H2", t2))
    adjusted = pv.holm([item[1]["p"] for item in tests])
    for (name, result), p_adj in zip(tests, adjusted):
        verdict = "成立" if p_adj < 0.05 else "不成立"
        lines.append(
            f"- {name}: 原始 p {result['p']:.6g}，Holm p {p_adj:.6g}，{verdict}。"
            f"配对差均值 {result['mean']:.4f} pp，t {result['t']:.4f}，df {result['df']}。"
        )
    lines.append("")
    lines.append("## S1–S5")
    lines.append("")

    def paired(server, mode, left, right):
        return _pp([
            acc[(server, mode, left)][seed]["test"] - acc[(server, mode, right)][seed]["test"]
            for seed in pv.SEEDS_PV3
        ])

    for server in ("sgd", "fedadam"):
        s1 = paired_summary(paired(server, "E", "umean", "wmean"))
        s2 = paired_summary(paired(server, "F", "wmean", "umean"))
        s3 = paired_summary(paired(server, "E", "nova", "wmean"))
        s4e = paired_summary(paired(server, "E", "ntrmean", "nova"))
        s4f = paired_summary(paired(server, "F", "wtrmean", "wmean"))
        s5e = paired_summary(paired(server, "E", "ncwmed", "nova"))
        s5f = paired_summary(paired(server, "F", "wcwmed", "wmean"))
        lines.append(f"### {server}")
        lines.append(f"- S1: {_fmt(s1)}。判定：{'成立' if s1['lo95'] > 0 else '不成立'}。")
        lines.append(f"- S2: {_fmt(s2)}。判定：{'成立' if s2['lo90'] > -0.5 else '不成立'}。")
        lines.append(f"- S3: {_fmt(s3)}。判定：{'成立' if s3['lo95'] > 0 else '不成立'}。")
        lines.append(f"- S4 E: {_fmt(s4e)}。判定：{'成立' if s4e['hi95'] < 0.5 else '不成立'}。")
        lines.append(f"- S4 F: {_fmt(s4f)}。判定：{'成立' if s4f['hi95'] < 0.5 else '不成立'}。")
        lines.append(f"- S5 E: {_fmt(s5e)}。判定：{'成立' if s5e['hi95'] < 0 else '不成立'}。")
        lines.append(f"- S5 F: {_fmt(s5f)}。判定：{'成立' if s5f['hi95'] < 0 else '不成立'}。")
        tost = paired_summary(paired(server, "E", "nova", "umean"))
        passed = tost["lo90"] >= -0.5 and tost["hi90"] <= 0.5
        word = "TOST 通过，两者等效" if passed else "TOST 未通过"
        lines.append(f"- nova 减 umean，E 模式，δ=0.5：{_fmt(tost)}。{word}。")
        for mode in ("E", "F"):
            for left, right in (("trmean", "wtrmean"), ("cwmed", "wcwmed")):
                summary = paired_summary(paired(server, mode, left, right))
                lines.append(f"- {mode} {left} 减 {right}：{_fmt(summary)}。")
        lines.append("- 选中步长和该步长下聚合向量范数的平均：")
        for choice in protocol["choices"]:
            if choice["server"] != server:
                continue
            norms = []
            for seed in pv.SEEDS_PV3:
                frame = pd.read_parquet(
                    _pv_path("pv3", server, choice["mode"], choice["agg"], choice["step_token"], seed),
                    columns=["round", "norm_g"],
                )
                part = frame[(frame["round"] >= 1) & (frame["round"] <= 500)]
                norms.append(float(part["norm_g"].mean()))
            lines.append(
                f"  - {choice['mode']} {choice['agg']} 步长 {choice['step_token']}，"
                f"norm_g 平均 {sum(norms) / len(norms):.6f}。"
            )
        lines.append("- val 与 test 的窗口排名：")
        for mode in ("E", "F"):
            aggs = pv.E_AGGS if mode == "E" else pv.F_AGGS
            val_rank = sorted(aggs, key=lambda name: -np.mean([acc[(server, mode, name)][s]["val"] for s in pv.SEEDS_PV3]))
            test_rank = sorted(aggs, key=lambda name: -np.mean([acc[(server, mode, name)][s]["test"] for s in pv.SEEDS_PV3]))
            same = "一致" if val_rank == test_rank else "不一致"
            lines.append(f"  - {mode} val {' > '.join(val_rank)}；test {' > '.join(test_rank)}。{same}。")
        lines.append("")
    lines.append("## 本地工作量")
    lines.append("")
    for mode in ("E", "F"):
        frames = []
        for choice in protocol["choices"]:
            if choice["mode"] != mode:
                continue
            for seed in pv.SEEDS_PV3:
                path = OUT / "pv3" / f"{choice['server']}_{mode}_{choice['agg']}_{choice['step_token']}_s{seed}" / "clients.parquet"
                frames.append(pd.read_parquet(path, columns=["round", "K_i", "last_batch", "p_i", "a_i"]))
        all_rows = pd.concat(frames, ignore_index=True)
        def q(series):
            arr = series.to_numpy(dtype=np.float64)
            return np.quantile(arr, [0.0, 0.5, 1.0])
        kq = q(all_rows["K_i"])
        bq = q(all_rows["last_batch"])
        lines.append(
            f"- {mode}: K_i 最小/中位/最大 {kq[0]:.0f}/{kq[1]:.0f}/{kq[2]:.0f}；"
            f"尾批 {bq[0]:.0f}/{bq[1]:.0f}/{bq[2]:.0f}。"
        )
        ratios_p = []
        ratios_pa = []
        for frame in frames:
            for _rnd, part in frame.groupby("round"):
                p = part["p_i"].to_numpy(dtype=np.float64)
                pa = p * part["a_i"].to_numpy(dtype=np.float64)
                ratios_p.append(float(p.max() / p.min()))
                ratios_pa.append(float(pa.max() / pa.min()))
        lines.append(
            f"  每轮 p_i 最大/最小的中位数 {float(np.median(ratios_p)):.4f}；"
            f"p_i·a_i 最大/最小的中位数 {float(np.median(ratios_pa)):.4f}。"
        )
    lines.append("")
    lines.append("## PV-S")
    lines.append("")

    def stability(path):
        frame = pd.read_parquet(path)
        rows = frame[frame["round"].isin(WINDOW)].sort_values("round")
        accs = rows["test_acc"].to_numpy(dtype=np.float64)
        ev = frame[(frame["round"] >= 301) & (frame["round"] <= 500) & frame["test_acc"].notna()].sort_values("round")
        auc = float(np.trapz(ev["test_acc"].to_numpy(dtype=np.float64), ev["round"].to_numpy(dtype=np.float64)) / 200.0)
        return {
            "window_mean": float(accs.mean()),
            "window_sd": float(accs.std(ddof=1)),
            "window_min": float(accs.min()),
            "auc200": auc,
        }

    for op in ("ROTC_r040_p090", "ROTC_r040_p099", "RST_mv", "RST_t"):
        stats_op = []
        cos_values = []
        for seed in pv.PVS_SEEDS:
            path = OUT / "pvs" / f"{op}_s{seed}" / "metrics.parquet"
            item = stability(path)
            stats_op.append(item)
            diag = pd.read_parquet(OUT / "pvs" / f"{op}_s{seed}" / "diag.parquet")
            cos_values.extend(float(v) for v in diag["cos_z"].dropna().tolist())
            lines.append(
                f"- {op} 种子 {seed}: 窗口 {100 * item['window_mean']:.4f}%，"
                f"窗口 SD {100 * item['window_sd']:.4f} pp，窗口最低 {100 * item['window_min']:.4f}%，"
                f"auc200 {item['auc200']:.4f}。"
            )
        if cos_values:
            lines.append(f"- {op} 的 z_t 与 z_(t-1) 余弦中位数 {float(np.median(cos_values)):.4f}。")
        for control in CONTROLS:
            diffs = []
            for seed, item in zip(pv.PVS_SEEDS, stats_op):
                other = stability(_control_metrics(control, seed))
                diffs.append(100.0 * (item["window_mean"] - other["window_mean"]))
            lines.append(f"- {op} 减 {control}：{_fmt(paired_summary(diffs))}。")
        lines.append("")
    stopped = [row for row in runs if row.get("status") != "ok"]
    lines.append("## 停下的 run")
    lines.append("")
    if not stopped:
        lines.append("没有。")
    else:
        for row in stopped:
            lines.append(f"- {row['run_id']}: {row['status']} {row.get('reason', '')}")
    lines.append("")
    questions = OUT / "QUESTIONS.md"
    lines.append("## QUESTIONS")
    lines.append("")
    lines.append(questions.read_text(encoding="utf-8") if questions.exists() else "没有写下问题。")
    lines.append("")
    lines.append("## 措辞自查")
    lines.append("")
    body = "\n".join(lines)
    hits = [number for number, line in enumerate(body.splitlines(), start=1) if "等效" in line]
    lines.append(f"- 在本节之前，含“等效”的行号：{hits if hits else '无'}。")
    lines.append("")
    lines.append("## 改动的文件")
    lines.append("")
    code = ROOT
    lines.append(f"- {_line_span(code / 'pv_lib.py')}")
    lines.append(f"- {_line_span(code / 'pv_run.py')}")
    lines.append(f"- {_line_span(code / 'pv_report.py')}")
    lines.append(f"- {_line_span(code / 'tests' / 'test_pv.py')}")
    agg = (code / "aggregators.py").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(agg, start=1) if line.startswith("def _stack_ten"))
    lines.append(f"- `aggregators.py` 第 {start}–{len(agg)} 行是新增函数。")
    rec = (code / "phase_record.py").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(rec, start=1):
        if "preview" in line:
            lines.append(f"- `phase_record.py` 第 {i} 行登记 `out/preview`。")
    lines.append("")
    lines.append("## 表的数据文件")
    lines.append("")
    lines.append("- PV-1 / PV-3：`out/preview/pv1/` 与 `out/preview/pv3/` 下各 run 的 `metrics.parquet`。")
    lines.append("- 客户端记录：同目录 `clients.parquet`。")
    lines.append("- PV-S：`out/preview/pvs/*/metrics.parquet` 与 `diag.parquet`。")
    lines.append("- 对照：`out/pilot/pt2a` 与 `out/pilot/pt2b`。")
    text = "\n".join(lines) + "\n"
    (OUT / "PREVIEW_REPORT.md").write_text(text, encoding="utf-8")
    print(f"wrote {OUT / 'PREVIEW_REPORT.md'}", flush=True)

if __name__ == "__main__":
    write_report()
