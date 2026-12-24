import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, nct, t as student_t

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "B"
WINDOW = list(range(410, 501, 10))
SEEDS = tuple(range(7401, 7411))
C95 = 2.2622
C90 = 1.8331

def _ci(values):
    x = np.asarray(values, dtype=np.float64)
    n = int(x.size)
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    se = 0.0 if sd == 0.0 else sd / math.sqrt(n)
    return {
        "n": n, "mean": mean, "sd": sd,
        "lo95": mean - C95 * se, "hi95": mean + C95 * se,
        "lo90": mean - C90 * se, "hi90": mean + C90 * se,
    }

def _fmt(summary):
    return (
        f"均值 {summary['mean']:.8f}，SD {summary['sd']:.8f}，"
        f"95% CI [{summary['lo95']:.8f}, {summary['hi95']:.8f}]，"
        f"90% CI [{summary['lo90']:.8f}, {summary['hi90']:.8f}]"
    )

def _p_greater(summary):
    if summary["sd"] == 0.0:
        return 0.0 if summary["mean"] > 0.0 else 1.0
    stat = summary["mean"] / (summary["sd"] / math.sqrt(summary["n"]))
    return float(student_t.sf(stat, summary["n"] - 1))

def _three(summary):
    if summary["lo95"] > 1.0:
        return "新架构上交互超过 1 pp"
    if summary["hi95"] < 1.0:
        return "新架构上排除了至少 1 pp 的正向交互"
    return "新架构上交互是否达到 1 pp 尚不确定"

def _delta_phrase(name, summary):
    if summary["lo95"] > 1.0:
        return f"逐坐标分母比 {name} 多出至少 1 pp 的缓解"
    if summary["hi95"] < -1.0:
        return f"{name} 比逐坐标分母多出至少 1 pp 的缓解"
    if summary["lo90"] > -1.0 and summary["hi90"] < 1.0:
        return f"{name} 与逐坐标分母的缓解在 ±1 pp 内等效"
    return f"{name} 与逐坐标分母的差异不确定"

def _sign(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[x != 0.0]
    if x.size == 0:
        return None, 0, 0
    k = int(np.sum(x > 0.0))
    pvalue = float(binomtest(k, int(x.size), 0.5, alternative="greater").pvalue)
    return pvalue, k, int(x.size)

def _power(n, sd, delta):
    if sd == 0.0:
        return 1.0 if delta > 0.0 else 0.0
    df = n - 1
    crit = float(student_t.ppf(0.95, df))
    ncp = delta * math.sqrt(n) / sd
    return float(1.0 - nct.cdf(crit, df, ncp))

def _num(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "缺失"
    return f"{value:.6f}"

def _reduce(frame, column, how):
    if column not in frame.columns:
        return None
    vals = []
    for _key, part in frame.groupby("full_seed"):
        values = part[column].dropna().to_numpy(dtype=np.float64)
        if values.size:
            vals.append(float(np.median(values) if how == "median" else np.mean(values)))
    if not vals:
        return None
    return float(np.mean(vals))

def _window(path, column):
    frame = pd.read_parquet(path, columns=["round", column])
    rows = frame[frame["round"].isin(WINDOW)].sort_values("round")
    if len(rows) != len(WINDOW) or rows[column].isna().any():
        raise RuntimeError(f"missing {column} in {path}")
    return float(rows[column].mean())

def _selection_lines(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    lines = []
    for cell in payload["cells"]:
        head = "B0 本地学习率（只用 umean）" if cell.get("kind") == "b0" else f"{cell['server']} {cell['agg']}"
        label = "本地学习率" if cell.get("kind") == "b0" else "步长"
        lines.append(f"### {head}")
        for row in cell["rows"]:
            mark = " 选定" if row["token"] == cell["chosen"] and not row.get("unstable") else ""
            unstable = " 失稳" if row.get("unstable") else ""
            left = "缺失" if row.get("v7001") is None else f"{100 * row['v7001']:.4f}%"
            right = "缺失" if row.get("v7002") is None else f"{100 * row['v7002']:.4f}%"
            mid = "无" if row.get("mean") is None else f"{100 * row['mean']:.4f}%"
            lines.append(f"- {label} {row['token']}: 种子 7001 {left}，种子 7002 {right}，平均 {mid}。{mark}{unstable}")
        lines.append(f"- 补档次数：{int(cell['extensions'])}。")
        lines.append(f"- 边缘未解决：{'是' if cell['unresolved'] else '否'}。")
        lines.append("")
    return lines, payload

def write_report():
    plan = json.loads((OUT / "B_PLAN.json").read_text(encoding="utf-8"))
    pred = json.loads((OUT / "predictions_B.meta.json").read_text(encoding="utf-8"))
    protocol = json.loads((OUT / "protocol_constants_B.json").read_text(encoding="utf-8"))
    protocol_meta = json.loads((OUT / "protocol_constants_B.meta.json").read_text(encoding="utf-8"))
    local_lr = json.loads((OUT / "local_lr.json").read_text(encoding="utf-8"))
    token = {(row["server"], row["agg"]): row["step_token"] for row in protocol["steps"]}
    servers = list(plan["servers"])
    runs = pd.read_csv(OUT / "csv" / "runs.csv").to_dict(orient="records")
    confirm = [row for row in runs if row.get("phase") == "confirm" and row.get("status") == "ok"]
    starts = [str(row.get("start_time", "")) for row in confirm if str(row.get("start_time", ""))]
    lines = ["# 实验 B 报告", ""]
    if plan.get("r5_note"):
        lines.append(plan["r5_note"])
        lines.append("")
    lines.append("## 1. B-gate 与方案")
    lines.append("")
    lines.append("```")
    lines.append((OUT / "B_PLAN.json").read_text(encoding="utf-8").rstrip())
    lines.append("```")
    lines.append("")
    lines.append("## 2. 预登记与锁参")
    lines.append("")
    lines.append(f"预登记 sha256 `{pred['sha256']}`，写入 {pred['written_at']}。")
    lines.append(f"锁参 sha256 `{protocol_meta['sha256']}`，写入 {protocol_meta['written_at']}。")
    if starts:
        lines.append(f"第一个确认 run 开始于 {min(starts)}。")
    lines.append("")
    lines.append("## 3. 测试")
    lines.append("")
    for name in ("tests_B_cpu.json", "tests_B_gpu.json"):
        payload = json.loads((OUT / name).read_text(encoding="utf-8"))
        for item in payload["results"]:
            lines.append(f"- {item['name']}: {'通过' if item['pass'] else '不通过'}。{item['detail']}")
    lines.append("")
    lines.append("## 4. 事实核查")
    lines.append("")
    lines.append((OUT / "FACTS_B.md").read_text(encoding="utf-8").rstrip())
    lines.append("")
    lines.append("服务器 S0、S1、C、L、G、S3 复用 `code_B/mechA_lib.py` 的 `_apply`。L 的层是 rn8gn 的参数张量。")
    lines.append(f"选定本地学习率 {local_lr['local_lr_token']}。这一步只用 umean。")
    lines.append("")
    lines.append("## 5. 调参")
    lines.append("")
    lines.append("下表只含 val_acc。B0 只用 umean。")
    lines.append("")
    b0_lines, b0_payload = _selection_lines(OUT / "selection_b0.json")
    b1_lines, b1_payload = _selection_lines(OUT / "selection_b1.json")
    lines.extend(b0_lines)
    lines.extend(b1_lines)
    lines.append("## 6. 划分")
    lines.append("")
    stats = pd.read_csv(OUT / "csv" / "splits_stats.csv")
    for row in stats.itertuples(index=False):
        lines.append(
            f"- 种子 {int(row.full_seed)}: n {row.n_min:g}/{row.n_median:g}/{row.n_max:g}，"
            f"ceil(n/32) {row.k_min:g}/{row.k_median:g}/{row.k_max:g}，"
            f"标签熵中位数 {row.entropy_median:.4f}，修补搬动 {int(row.moved)}。"
        )
    lines.append("")
    lines.append("## 7. 确认 run")
    lines.append("")

    def path_of(server, agg, seed):
        return OUT / "confirm" / f"{server}_{agg}_{token[(server, agg)]}_s{seed}" / "metrics.parquet"

    effects = []
    for seed in SEEDS:
        item = {"full_seed": seed}
        for server in servers:
            for agg in ("umean", "cwmed"):
                item[f"A_{server}_{agg}"] = 100.0 * _window(path_of(server, agg, seed), "test_acc")
                lines.append(
                    f"- {server} {agg} 种子 {seed} 步长 {token[(server, agg)]}: "
                    f"主窗口 test {item[f'A_{server}_{agg}']:.4f}%，"
                    f"val {100 * _window(path_of(server, agg, seed), 'val_acc'):.4f}%。"
                )
            item[f"D_{server}"] = item[f"A_{server}_cwmed"] - item[f"A_{server}_umean"]
        for server in servers:
            item[f"M_{server}"] = item[f"D_{server}"] - item["D_S0"]
        item["I_B"] = item["D_S3"] - item["D_S0"]
        if "L" in servers:
            item["Delta_L"] = item["D_C"] - item["D_L"]
        if "G" in servers:
            item["Delta_G"] = item["D_C"] - item["D_G"]
        effects.append(item)
    pd.DataFrame(effects).to_csv(OUT / "csv" / "per_seed_effects.csv", index=False)
    lines.append("")
    lines.append("## 8. 主检验")
    lines.append("")
    eye = _ci([item["I_B"] for item in effects])
    lines.append(f"- I_B = D(S3) - D(S0)：{_fmt(eye)}。单侧 p {_p_greater(eye):.6g}。{_three(eye)}。")
    lines.append("")
    lines.append("## 9. 次要结果")
    lines.append("")
    m_names = ["C", "S1"] + [name for name in ("L", "G") if name in servers]
    summaries = {"I_B": eye}
    for name in m_names:
        summaries[f"M_{name}"] = _ci([item[f"M_{name}"] for item in effects])
        lines.append(f"- M({name})：{_fmt(summaries[f'M_{name}'])}。{_three(summaries[f'M_{name}'])}。")
    deltas = {}
    for name in ("L", "G"):
        if name in servers:
            deltas[name] = _ci([item[f"Delta_{name}"] for item in effects])
            lines.append(f"- Δ({name})：{_fmt(deltas[name])}。{_delta_phrase(name, deltas[name])}。")
    for server in servers:
        for agg in ("umean", "cwmed"):
            summary = _ci([item[f"A_{server}_{agg}"] for item in effects])
            lines.append(f"- A({server}, {agg})：{_fmt(summary)}。")
    for server in servers:
        if server == "S0":
            continue
        for agg in ("umean", "cwmed"):
            vals = [item[f"A_{server}_{agg}"] - item[f"A_S0_{agg}"] for item in effects]
            lines.append(f"- A({server}, {agg}) - A(S0, {agg})：{_fmt(_ci(vals))}。")
    header = "| 种子 | " + " | ".join(f"D({name})" for name in servers) + " |"
    lines.append(header)
    lines.append("|" + "---:|" * (len(servers) + 1))
    for item in effects:
        cells = " | ".join(f"{item[f'D_{name}']:.4f}" for name in servers)
        lines.append(f"| {item['full_seed']} | {cells} |")
    lines.append("")
    for label in ["I_B"] + [f"M_{name}" for name in m_names]:
        values = [item["I_B"] if label == "I_B" else item[f"M_{label[2:]}"] for item in effects]
        pvalue, k, n = _sign(values)
        shown = "缺失" if pvalue is None else f"{pvalue:.6g}"
        lines.append(f"- {label} 单侧符号检验 p {shown}，正号 {k}/{n}。")
    lines.append("")
    lines.append("## 10. 诊断数据（探索性，不作机制结论）")
    lines.append("")
    lines.append("每一种量先给“种子内取中位数，再跨种子平均”，再给“种子内取算术平均，再跨种子平均”。轮次是 410–500；逐张量与并列统计用其中每隔 10 轮的点。")
    lines.append("")
    summary_rows = []
    diag = pd.read_csv(OUT / "csv" / "diag_round.csv")
    part = diag[diag["round"].between(410, 500)]
    round_cols = [
        "rel_e", "cos_e_gu", "cos_e_prev", "cos_gc_gu", "norm_gu", "norm_gc", "norm_u",
        "e_par_coef", "e_perp_rel", "cos_eperp_prev",
    ]
    for (server, agg), block in part.groupby(["server", "agg"]):
        for how, title in (("median", "中位数口径"), ("mean", "平均口径")):
            bits = [f"{column} {_num(_reduce(block, column, how))}" for column in round_cols]
            lines.append(f"- {server} {agg} {title}: " + "，".join(bits) + "。")
            for column in round_cols:
                summary_rows.append({"how": how, "server": server, "agg": agg, "layer": "", "quantity": column, "value": _reduce(block, column, how)})
    denom_path = OUT / "csv" / "diag_denom.csv"
    if denom_path.exists():
        denom = pd.read_csv(denom_path)
        denom = denom[denom["round"].between(410, 500)].copy()
        denom["ratio_layer"] = denom["norm_layer"] / denom["norm_coord"].where(denom["norm_coord"] != 0)
        denom["ratio_glob"] = denom["norm_glob"] / denom["norm_coord"].where(denom["norm_coord"] != 0)
        denom_cols = ["ratio_layer", "ratio_glob", "cos_coord_g", "cos_coord_layergraft", "cos_layer_g"]
        for (server, agg), block in denom.groupby(["server", "agg"]):
            for how, title in (("median", "中位数口径"), ("mean", "平均口径")):
                bits = [f"{column} {_num(_reduce(block, column, how))}" for column in denom_cols]
                lines.append(f"- {server} {agg} 分母 {title}: " + "，".join(bits) + "。")
                for column in denom_cols:
                    summary_rows.append({"how": how, "server": server, "agg": agg, "layer": "", "quantity": column, "value": _reduce(block, column, how)})
    layer = pd.read_csv(OUT / "csv" / "diag_layer.csv")
    layer = layer[layer["round"].isin(WINDOW)]
    layer_cols = [
        "energy_gu", "energy_gc", "energy_u", "frac_near0_gu", "frac_near0_gc", "frac_sign_disagree",
        "rel_u_theta", "cos_g_prev", "e_par_coef", "e_perp_rel", "energy_ucoord", "cos_ucoord_g",
        "q10", "q25", "q50", "q75", "q90", "frac_sqrt_v_below_eps", "kappa",
    ]
    for (server, agg, name), block in layer.groupby(["server", "agg", "layer"]):
        for how, title in (("median", "中位数口径"), ("mean", "平均口径")):
            bits = []
            for column in layer_cols:
                value = _reduce(block, column, how)
                if value is None:
                    continue
                bits.append(f"{column} {value:.6f}")
                summary_rows.append({"how": how, "server": server, "agg": agg, "layer": name, "quantity": column, "value": value})
            if bits:
                lines.append(f"- {server} {agg} {name} {title}: " + "，".join(bits) + "。")
    ties = pd.read_csv(OUT / "csv" / "diag_ties.csv")
    ties = ties[ties["round"].isin(WINDOW)]
    tie_cols = ["frac_min_tie", "frac_min_tie_zero", "frac_max_tie", "frac_max_tie_zero"]
    for (server, agg), block in ties.groupby(["server", "agg"]):
        for how, title in (("median", "中位数口径"), ("mean", "平均口径")):
            bits = [f"{column} {_num(_reduce(block, column, how))}" for column in tie_cols]
            lines.append(f"- {server} {agg} 并列 {title}: " + "，".join(bits) + "。")
            for column in tie_cols:
                summary_rows.append({"how": how, "server": server, "agg": agg, "layer": "", "quantity": column, "value": _reduce(block, column, how)})
    pd.DataFrame(summary_rows).to_csv(OUT / "csv" / "diag_summary.csv", index=False)
    lines.append("")
    lines.append("## 11. 功效说明")
    lines.append("")
    for label, summary in [("I_B", eye)] + [(f"M({name})", summaries[f"M_{name}"]) for name in m_names]:
        lines.append(f"- {label} 的 SD {summary['sd']:.4f}，n=10 时检验均值大于 0、真实值为 1 pp 的检出率 {_power(10, summary['sd'], 1.0):.4f}。")
    lines.append("")
    lines.append("## 12. 停下或失稳的 run")
    lines.append("")
    stopped = [row for row in runs if row.get("status") != "ok"]
    unstable_rows = []
    for payload in (b0_payload, b1_payload):
        for cell in payload["cells"]:
            for row in cell["rows"]:
                if row.get("unstable"):
                    who = "B0" if cell.get("kind") == "b0" else f"{cell['server']} {cell['agg']}"
                    unstable_rows.append(f"{who} 步长 {row['token']}")
    if not stopped and not unstable_rows:
        lines.append("没有。")
    for row in stopped:
        lines.append(f"- {row['run_id']}: {row['status']}")
    for text in unstable_rows:
        lines.append(f"- 失稳：{text}")
    questions = (OUT / "QUESTIONS_B.md").read_text(encoding="utf-8").strip() if (OUT / "QUESTIONS_B.md").exists() else "没有"
    if questions != "没有":
        lines.append("")
        lines.append(questions)
    lines.append("")
    lines.append("## 13. 措辞自查")
    lines.append("")
    body = "\n".join(lines)
    hits = [
        number for number, line in enumerate(body.splitlines(), start=1)
        if any(word in line for word in ("决定", "证明", "机制是", "主要来自", "等效"))
    ]
    lines.append(f"- 本节之前含“决定”“证明”“机制是”“主要来自”“等效”的行号：{hits if hits else '无'}。")
    lines.append("")
    (OUT / "B_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'B_REPORT.md'}", flush=True)
