import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nct, t as student_t

import pv_lib as pv

ROOT = pv.ROOT
OUT = ROOT / "out" / "gate"
WINDOW = list(range(410, 501, 10))
LATE = list(range(910, 1001, 10))
STAGE1 = tuple(range(7201, 7209))
STAGE2 = tuple(range(7209, 7219))

def _ci(values):
    x = np.asarray(values, dtype=np.float64)
    n = int(x.size)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = 0.0 if sd == 0.0 else sd / math.sqrt(n)
    c95 = float(student_t.ppf(0.975, n - 1))
    c90 = float(student_t.ppf(0.95, n - 1))
    return {
        "n": n, "mean": mean, "sd": sd,
        "lo95": mean - c95 * se, "hi95": mean + c95 * se,
        "lo90": mean - c90 * se, "hi90": mean + c90 * se,
    }

def _fmt(summary):
    return (
        f"均值 {summary['mean']:.4f}，SD {summary['sd']:.4f}，"
        f"95% CI [{summary['lo95']:.4f}, {summary['hi95']:.4f}]，"
        f"90% CI [{summary['lo90']:.4f}, {summary['hi90']:.4f}]"
    )

def _window(path, column, rounds):
    frame = pd.read_parquet(path, columns=["round", column])
    rows = frame[frame["round"].isin(rounds)].sort_values("round")
    if len(rows) != len(rounds) or rows[column].isna().any():
        raise RuntimeError(f"missing {column} in {path}")
    return float(rows[column].mean())

def _path(block, server, agg, token, seed):
    return OUT / block / f"{server}_{agg}_{token}_s{seed}" / "metrics.parquet"

def _three(summary, bound):
    if summary["lo95"] > bound:
        return f"交互超过 {bound:g} pp"
    if summary["hi95"] < bound:
        return f"排除了至少 {bound:g} pp 的正向交互"
    return f"交互是否达到 {bound:g} pp 尚不确定"

def _power(n, sd, delta):
    df = n - 1
    crit = float(student_t.ppf(0.95, df))
    ncp = delta * math.sqrt(n) / sd
    return float(1.0 - nct.cdf(crit, df, ncp))

def _needed(sd, power_target):
    for n in range(3, 5001):
        if _power(n, sd, 1.0) >= power_target:
            return n
    return None

def _median_then_mean(frame, column, keys):
    meds = []
    for _key, part in frame.groupby(keys):
        values = part[column].dropna().to_numpy(dtype=np.float64)
        if values.size:
            meds.append(float(np.median(values)))
    if not meds:
        return None
    return float(np.mean(meds))

def write_report():
    pred = json.loads((OUT / "predictions_gate.meta.json").read_text(encoding="utf-8"))
    protocol = json.loads((OUT / "protocol_constants_gate.json").read_text(encoding="utf-8"))
    protocol_meta = json.loads((OUT / "protocol_constants_gate.meta.json").read_text(encoding="utf-8"))
    decision = json.loads((OUT / "STAGE1_DECISION.json").read_text(encoding="utf-8"))
    token = {(row["server"], row["agg"]): row["step_token"] for row in protocol["steps"]}
    runs = []
    runs_path = OUT / "csv" / "runs.csv"
    if runs_path.exists():
        runs = pd.read_csv(runs_path).to_dict(orient="records")
    confirm = [row for row in runs if row.get("phase") in ("g4", "g6") and row.get("status") == "ok"]
    starts = [str(row.get("start_time", "")) for row in confirm if str(row.get("start_time", ""))]
    final_seeds = STAGE1 + (STAGE2 if decision["decision"] == "continue" else ())
    lines = ["# 门槛实验报告", ""]
    lines.append(f"预登记 sha256 `{pred['sha256']}`，写入 {pred['written_at']}。")
    lines.append(f"锁参 sha256 `{protocol_meta['sha256']}`，写入 {protocol_meta['written_at']}。")
    if starts:
        lines.append(f"第一个确认 run 开始于 {min(starts)}。")
    lines.append("")
    lines.append("## 1. 修补与测试")
    lines.append("")
    fix = json.loads((OUT / "tests_fix1.json").read_text(encoding="utf-8"))
    gate = json.loads((OUT / "tests_gate.json").read_text(encoding="utf-8"))
    ordered = sorted(fix["results"], key=lambda item: int(item["name"][1:]))
    for item in ordered:
        if item["name"] == "V9":
            lines.append(f"- V9: {'通过' if item['pass'] else '不通过'}。")
            for piece in re.findall(r"U[1-7] (?:PASS|FAIL) .*?(?= U[1-7] |$)", item["detail"]):
                lines.append(f"- {piece.strip()}")
            continue
        lines.append(f"- {item['name']}: {'通过' if item['pass'] else '不通过'}。{item['detail']}")
    for item in gate["results"]:
        label = "第 8.2 节健全性检查" if item["name"] == "W5" else item["name"]
        lines.append(f"- {label}: {'通过' if item['pass'] else '不通过'}。{item['detail']}")
    lines.append("S1 的更新是 m ← 0.9·m + g，然后 θ ← θ + η·m。不乘 0.1，不加 dampening，不用 Nesterov。稳态有效步长约为 η/(1−0.9)=10η，网格是 S0 网格乘 0.1。")
    lines.append("S2 复用 fedadam_step，只把 β1 设为 0。")
    lines.append("")
    lines.append("## 2. 事实核查")
    lines.append("")
    lines.append((OUT / "FACTS_gate.md").read_text(encoding="utf-8"))
    lines.append("## 3. 划分")
    lines.append("")
    stats = pd.read_csv(OUT / "csv" / "splits_stats.csv")
    for row in stats.itertuples(index=False):
        lines.append(
            f"- 种子 {int(row.full_seed)}: n {row.n_min:g}/{row.n_median:g}/{row.n_max:g}，"
            f"ceil(n/32) {row.k_min:g}/{row.k_median:g}/{row.k_max:g}，"
            f"标签熵中位数 {row.entropy_median:.4f}，修补搬动 {int(row.moved)}。"
        )
    lines.append("")
    lines.append("## 4. 选参")
    lines.append("")
    lines.append("下表只含 val_acc。")
    lines.append("")
    selection = json.loads((OUT / "selection_gate.json").read_text(encoding="utf-8"))
    for cell in selection["cells"]:
        lines.append(f"### {cell['server']} {cell['agg']}")
        for row in cell["rows"]:
            mark = " 选定" if row["token"] == cell["chosen"] else ""
            lines.append(
                f"- 步长 {row['token']}: 种子 7001 {100 * row['v7001']:.4f}%，"
                f"种子 7002 {100 * row['v7002']:.4f}%，平均 {100 * row['mean']:.4f}%。{mark}"
            )
        lines.append(f"- 边缘补档：{'是' if cell['extended'] else '否'}。")
        lines.append("")
    lines.append("S0 与 S3 沿用预演 `protocol_constants_pv.json` 里 sgd/fedadam、E 模式、umean/cwmed 的选定步长，并与 PREVIEW_REPORT 的 PV-1 选定行核对。")
    for row in protocol["steps"]:
        if row["server"] in ("S0", "S3"):
            lines.append(f"- {row['server']} {row['agg']}: {row['step_token']}。出处：{row['source']}。")
    lines.append("")
    lines.append("## 5. 确认 run")
    lines.append("")

    def acc(server, agg, seed, rounds, column):
        block = "g4" if seed <= 7208 else "g6"
        return _window(_path(block, server, agg, token[(server, agg)], seed), column, rounds)

    for server in ("S0", "S1", "S2", "S3"):
        seeds = final_seeds if server in ("S0", "S3") else STAGE1
        if server in ("S1", "S2") and decision["decision"] == "continue":
            seeds = STAGE1
        for agg in ("umean", "cwmed"):
            for seed in seeds:
                if server in ("S1", "S2") and seed not in STAGE1:
                    continue
                text = (
                    f"- {server} {agg} 种子 {seed} 步长 {token[(server, agg)]}: "
                    f"主窗口 test {100 * acc(server, agg, seed, WINDOW, 'test_acc'):.4f}%，"
                    f"val {100 * acc(server, agg, seed, WINDOW, 'val_acc'):.4f}%"
                )
                if server in ("S0", "S3"):
                    text += (
                        f"；延长窗口 test {100 * acc(server, agg, seed, LATE, 'test_acc'):.4f}%，"
                        f"val {100 * acc(server, agg, seed, LATE, 'val_acc'):.4f}%"
                    )
                lines.append(text + "。")
    lines.append("")
    lines.append("## 6. 第一阶段判定")
    lines.append("")
    lines.append("```")
    lines.append((OUT / "STAGE1_DECISION.json").read_text(encoding="utf-8").rstrip())
    lines.append("```")
    lines.append("")
    if decision["decision"] == "stop_efficacy":
        lines.append("第一阶段判定为 stop_efficacy，最终结果用这 8 个种子，第二阶段没有跑。")
        lines.append("")
    lines.append("## 7. 主检验与次要结果")
    lines.append("")

    def interaction(seeds, rounds):
        out = []
        d0 = []
        d3 = []
        for seed in seeds:
            a0c = acc("S0", "cwmed", seed, rounds, "test_acc")
            a0u = acc("S0", "umean", seed, rounds, "test_acc")
            a3c = acc("S3", "cwmed", seed, rounds, "test_acc")
            a3u = acc("S3", "umean", seed, rounds, "test_acc")
            left = 100.0 * (a0c - a0u)
            right = 100.0 * (a3c - a3u)
            d0.append(left)
            d3.append(right)
            out.append(right - left)
        return out, d0, d3

    main_i, d0, d3 = interaction(final_seeds, WINDOW)
    summary = _ci(main_i)
    p = float(student_t.sf(summary["mean"] / (summary["sd"] / math.sqrt(summary["n"])), summary["n"] - 1)) if summary["sd"] else (0.0 if summary["mean"] > 0 else 1.0)
    lines.append(f"- 主检验 I：{_fmt(summary)}。单侧 p {p:.6g}。")
    lines.append(f"- 主检验句式：{'交互大于 0 得到支持' if p < 0.05 else '单侧 p 不低于 0.05'}。")
    lines.append(f"- 1 pp：{_three(summary, 1)}。")
    se = 0.0 if summary["sd"] == 0 else summary["sd"] / math.sqrt(summary["n"])
    t_min = math.inf if se == 0 and summary["mean"] > 1 else (summary["mean"] - 1.0) / se
    p_min = 0.0 if se == 0 and summary["mean"] > 1 else float(student_t.sf(t_min, summary["n"] - 1))
    lines.append(f"- 补充：H0 为均值小于等于 1 的单侧 t {t_min:.4f}，p {p_min:.6g}。")
    lines.append(f"- 1.5 pp 敏感性：{_three(summary, 1.5)}。")
    tost = summary["lo90"] > -1.0 and summary["hi90"] < 1.0
    if tost:
        lines.append(f"- 90% CI 落在 (−1, +1) 内，交互在 ±1 pp 内等效。")
    else:
        lines.append("- 90% CI 没有落在 (−1, +1) 内。")
    late_i, late0, late3 = interaction(final_seeds, LATE)
    late = _ci(late_i)
    lines.append(f"- 延长窗口 I_late：{_fmt(late)}。")
    if late["lo95"] > 0:
        lines.append("- 延长到 1000 轮后交互仍为正。")
    elif late["lo90"] > -1.0 and late["hi90"] < 1.0:
        lines.append("- 延长后交互落在 ±1 pp 内。")
    else:
        lines.append("- 延长后不确定。")
    for name, values in (("S0", d0), ("S3", d3)):
        lines.append(f"- D({name})：{_fmt(_ci(values))}。")
    d1 = []
    d2 = []
    d0_8 = []
    d3_8 = []
    for seed in STAGE1:
        d0_8.append(100.0 * (acc("S0", "cwmed", seed, WINDOW, "test_acc") - acc("S0", "umean", seed, WINDOW, "test_acc")))
        d3_8.append(100.0 * (acc("S3", "cwmed", seed, WINDOW, "test_acc") - acc("S3", "umean", seed, WINDOW, "test_acc")))
        d1.append(100.0 * (acc("S1", "cwmed", seed, WINDOW, "test_acc") - acc("S1", "umean", seed, WINDOW, "test_acc")))
        d2.append(100.0 * (acc("S2", "cwmed", seed, WINDOW, "test_acc") - acc("S2", "umean", seed, WINDOW, "test_acc")))
    lines.append(f"- D(S1)，8 个种子：{_fmt(_ci(d1))}。")
    lines.append(f"- D(S2)，8 个种子：{_fmt(_ci(d2))}。")
    lines.append("")
    lines.append("| 种子 | D(S0) | D(S3) | I |")
    lines.append("|---:|---:|---:|---:|")
    for seed, a, b, c in zip(final_seeds, d0, d3, main_i):
        lines.append(f"| {seed} | {a:.4f} | {b:.4f} | {c:.4f} |")
    lines.append("")
    lines.append("| 种子 | D(S0)_late | D(S3)_late | I_late |")
    lines.append("|---:|---:|---:|---:|")
    for seed, a, b, c in zip(final_seeds, late0, late3, late_i):
        lines.append(f"| {seed} | {a:.4f} | {b:.4f} | {c:.4f} |")
    lines.append("")
    lines.append("## 8. 机制线索（探索性）")
    lines.append("")
    pairs = {
        "D(S1)": d1, "D(S2)": d2,
        "D(S1)-D(S0)": [a - b for a, b in zip(d1, d0_8)],
        "D(S2)-D(S0)": [a - b for a, b in zip(d2, d0_8)],
        "D(S3)-D(S1)": [a - b for a, b in zip(d3_8, d1)],
        "D(S3)-D(S2)": [a - b for a, b in zip(d3_8, d2)],
    }
    for name, values in pairs.items():
        lines.append(f"- {name}：{_fmt(_ci(values))}。")
    den = _ci(d3_8)["mean"] - _ci(d0_8)["mean"]
    for label, values in (("S1", d1), ("S2", d2)):
        num = _ci(values)["mean"] - _ci(d0_8)["mean"]
        if den == 0.0:
            lines.append(f"- {label} 的缓解比例：分母为 0。")
        else:
            lines.append(f"- {label} 的缓解比例：{num / den:.4f}。")
    lines.append("")
    lines.append("## 9. 诊断量")
    lines.append("")
    diag = pd.read_csv(OUT / "csv" / "diag_round.csv")
    part = diag[diag["round"].between(410, 500)]
    for (server, agg), block in part.groupby(["server", "agg"]):
        lines.append(
            f"- {server} {agg}: rel_e {_median_then_mean(block, 'rel_e', ['full_seed']):.6f}，"
            f"cos_e_gu {_median_then_mean(block, 'cos_e_gu', ['full_seed']):.6f}，"
            f"cos_e_prev {_median_then_mean(block, 'cos_e_prev', ['full_seed']):.6f}，"
            f"cos_gc_gu {_median_then_mean(block, 'cos_gc_gu', ['full_seed']):.6f}。"
        )
    layer = pd.read_csv(OUT / "csv" / "diag_layer.csv")
    layer = layer[layer["round"].isin(WINDOW)]
    for (server, agg, name), block in layer.groupby(["server", "agg", "layer"]):
        lines.append(
            f"- {server} {agg} {name}: 近零 gu {_median_then_mean(block, 'frac_near0_gu', ['full_seed']):.6f}，"
            f"近零 gc {_median_then_mean(block, 'frac_near0_gc', ['full_seed']):.6f}，"
            f"符号不一致 {_median_then_mean(block, 'frac_sign_disagree', ['full_seed']):.6f}，"
            f"能量 gu {_median_then_mean(block, 'energy_gu', ['full_seed']):.6f}，"
            f"gc {_median_then_mean(block, 'energy_gc', ['full_seed']):.6f}，"
            f"u {_median_then_mean(block, 'energy_u', ['full_seed']):.6f}。"
        )
        if server in ("S2", "S3"):
            lines.append(
                f"  - sqrt(vhat) 分位 "
                f"{_median_then_mean(block, 'q10', ['full_seed']):.6g} / "
                f"{_median_then_mean(block, 'q25', ['full_seed']):.6g} / "
                f"{_median_then_mean(block, 'q50', ['full_seed']):.6g} / "
                f"{_median_then_mean(block, 'q75', ['full_seed']):.6g} / "
                f"{_median_then_mean(block, 'q90', ['full_seed']):.6g}，"
                f"低于 eps {_median_then_mean(block, 'frac_sqrt_v_below_eps', ['full_seed']):.6f}，"
                f"kappa {_median_then_mean(block, 'kappa', ['full_seed']):.6f}。"
            )
    ties = pd.read_csv(OUT / "csv" / "diag_ties.csv")
    ties = ties[ties["round"].isin(WINDOW)]
    for (server, agg), block in ties.groupby(["server", "agg"]):
        lines.append(
            f"- {server} {agg} 边界并列: 最小端 {_median_then_mean(block, 'frac_min_tie', ['full_seed']):.6f}，"
            f"其中为 0 {_median_then_mean(block, 'frac_min_tie_zero', ['full_seed']):.6f}，"
            f"最大端 {_median_then_mean(block, 'frac_max_tie', ['full_seed']):.6f}，"
            f"其中为 0 {_median_then_mean(block, 'frac_max_tie_zero', ['full_seed']):.6f}。"
        )
    lines.append("")
    lines.append("## 10. 功效敏感性")
    lines.append("")
    observed = summary["sd"]
    for sd, label in ((observed, "观测 SD"), (1.559, "预演 SD 1.559"), (2.0, "敏感性 SD 2.0")):
        rates = ", ".join(f"{delta:g} pp 检出率 {_power(summary['n'], sd, delta):.4f}" for delta in (1.0, 1.5, 2.0))
        n80 = _needed(sd, 0.8)
        n90 = _needed(sd, 0.9)
        left = "超过 5000" if n80 is None else str(n80)
        right = "超过 5000" if n90 is None else str(n90)
        lines.append(f"- {label} {sd:.4f}，n={summary['n']}：{rates}。1 pp 达到 80% 需要 {left} 个种子，90% 需要 {right} 个种子。")
    lines.append("")
    lines.append("## 11. 停下的 run")
    lines.append("")
    stopped = [row for row in runs if row.get("status") != "ok"]
    if not stopped:
        lines.append("没有。")
    else:
        for row in stopped:
            lines.append(f"- {row['run_id']}: {row['status']}")
    questions = (OUT / "QUESTIONS.md").read_text(encoding="utf-8").strip()
    if questions != "没有":
        lines.append("")
        lines.append(questions)
    lines.append("")
    lines.append("## 12. 措辞自查")
    lines.append("")
    body = "\n".join(lines)
    hits = [
        number for number, line in enumerate(body.splitlines(), start=1)
        if any(word in line for word in ("决定", "证明", "机制是", "等效"))
    ]
    lines.append(f"- 本节之前含“决定”“证明”“机制是”“等效”的行号：{hits if hits else '无'}。")
    lines.append("")
    (OUT / "GATE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'GATE_REPORT.md'}", flush=True)
