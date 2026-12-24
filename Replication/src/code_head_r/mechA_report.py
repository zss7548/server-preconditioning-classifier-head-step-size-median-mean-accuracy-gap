import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, nct, t as student_t

import pv_lib as pv

ROOT = pv.ROOT
OUT = ROOT / "out" / "mechA"
WINDOW = list(range(410, 501, 10))
SEEDS = tuple(range(7301, 7317))
SERVERS = ("S0", "S1", "C", "L", "G", "S3")
AGGS = ("umean", "cwmed")

def _ci(values):
    x = np.asarray(values, dtype=np.float64)
    n = int(x.size)
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    se = 0.0 if sd == 0.0 else sd / math.sqrt(n)
    c95 = 2.1314 if n == 16 else float(student_t.ppf(0.975, n - 1))
    c90 = float(student_t.ppf(0.95, n - 1))
    return {
        "n": n, "mean": mean, "sd": sd,
        "lo95": mean - c95 * se, "hi95": mean + c95 * se,
        "lo90": mean - c90 * se, "hi90": mean + c90 * se,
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

def _holm(pairs):
    ordered = sorted(pairs, key=lambda item: item[1])
    m = len(ordered)
    running = 0.0
    out = {}
    for rank, (label, pvalue) in enumerate(ordered):
        running = max(running, (m - rank) * float(pvalue))
        out[label] = min(1.0, running)
    return out

def _mitigation_phrase(summary):
    if summary["lo95"] > 1.0:
        return "相对服务器 SGD 的缓解超过 1 pp"
    if summary["hi95"] < 1.0:
        return "排除了至少 1 pp 的缓解"
    return "缓解是否达到 1 pp 尚不确定"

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

def _inside_prob(sd):
    if sd == 0.0:
        return 1.0
    rng = np.random.default_rng(20261202)
    n = 16
    df = n - 1
    crit = float(student_t.ppf(0.95, df))
    draws = 100000
    z = rng.standard_normal(draws)
    v = rng.chisquare(df, draws) / df
    half = crit * sd * np.sqrt(v) / math.sqrt(n)
    center = sd * z / math.sqrt(n)
    return float(np.mean(np.abs(center) + half < 1.0))

def _num(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "缺失"
    return f"{value:.6f}"

def _reduce(frame, column, how):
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

def write_report():
    pred = json.loads((OUT / "predictions_mechA.meta.json").read_text(encoding="utf-8"))
    protocol = json.loads((OUT / "protocol_constants_mechA.json").read_text(encoding="utf-8"))
    protocol_meta = json.loads((OUT / "protocol_constants_mechA.meta.json").read_text(encoding="utf-8"))
    token = {(row["server"], row["agg"]): row["step_token"] for row in protocol["steps"]}
    runs = pd.read_csv(OUT / "csv" / "runs.csv").to_dict(orient="records")
    confirm = [row for row in runs if row.get("phase") == "confirm" and row.get("status") == "ok"]
    starts = [str(row.get("start_time", "")) for row in confirm if str(row.get("start_time", ""))]
    lines = ["# 机制实验 A 报告", "", "## 1. 预登记与锁参", ""]
    lines.append(f"预登记 sha256 `{pred['sha256']}`，写入 {pred['written_at']}。")
    lines.append(f"锁参 sha256 `{protocol_meta['sha256']}`，写入 {protocol_meta['written_at']}。")
    if starts:
        lines.append(f"第一个确认 run 开始于 {min(starts)}。")
    lines.append("")
    lines.append("## 2. 测试")
    lines.append("")
    tests = json.loads((OUT / "tests_mechA.json").read_text(encoding="utf-8"))
    for item in tests["results"]:
        lines.append(f"- {item['name']}: {'通过' if item['pass'] else '不通过'}。{item['detail']}")
    lines.append("")
    lines.append("冒烟测试输出：")
    lines.append("")
    lines.append("```")
    lines.append((OUT / "smoke_out.txt").read_text(encoding="utf-8").rstrip())
    lines.append("```")
    lines.append("")
    lines.append("## 3. 事实核查")
    lines.append("")
    lines.append((OUT / "FACTS_mechA.md").read_text(encoding="utf-8").rstrip())
    lines.append("")
    lines.append("## 4. 划分")
    lines.append("")
    stats = pd.read_csv(OUT / "csv" / "splits_stats.csv")
    for row in stats.itertuples(index=False):
        lines.append(
            f"- 种子 {int(row.full_seed)}: n {row.n_min:g}/{row.n_median:g}/{row.n_max:g}，"
            f"ceil(n/32) {row.k_min:g}/{row.k_median:g}/{row.k_max:g}，"
            f"标签熵中位数 {row.entropy_median:.4f}，修补搬动 {int(row.moved)}。"
        )
    lines.append("")
    lines.append("## 5. 调参")
    lines.append("")
    lines.append("下表只含 val_acc。S1 的旧步长从 `out/gate/g2` 读取，只取 round 与 val_acc 两列。那些文件来自当时会计算测试指标的运行，这里没有读测试列。")
    lines.append("")
    selection = json.loads((OUT / "selection_mechA.json").read_text(encoding="utf-8"))
    for cell in selection["cells"]:
        lines.append(f"### {cell['server']} {cell['agg']}")
        for row in cell["rows"]:
            mark = " 选定" if row["token"] == cell["chosen"] and not row.get("unstable") else ""
            unstable = " 失稳" if row.get("unstable") else ""
            left = "缺失" if row.get("v7001") is None else f"{100 * row['v7001']:.4f}%"
            right = "缺失" if row.get("v7002") is None else f"{100 * row['v7002']:.4f}%"
            if row.get("mean") is None:
                mid = "无"
            else:
                mid = f"{100 * row['mean']:.4f}%"
            lines.append(f"- 步长 {row['token']}: 种子 7001 {left}，种子 7002 {right}，平均 {mid}。{mark}{unstable}")
        lines.append(f"- 补档次数：{int(cell['extensions'])}。")
        lines.append(f"- 边缘未解决：{'是' if cell['unresolved'] else '否'}。")
        lines.append("")
    lines.append("S0、C、S3 不调参。")
    for row in protocol["steps"]:
        if row["server"] in ("S0", "C", "S3"):
            lines.append(f"- {row['server']} {row['agg']}: {row['step_token']}。出处：{row['source']}。")
    lines.append("")
    lines.append("## 6. 确认 run")
    lines.append("")

    def path_of(server, agg, seed):
        return OUT / "confirm" / f"{server}_{agg}_{token[(server, agg)]}_s{seed}" / "metrics.parquet"

    def acc(server, agg, seed, column):
        return _window(path_of(server, agg, seed), column)

    for server in SERVERS:
        for agg in AGGS:
            for seed in SEEDS:
                lines.append(
                    f"- {server} {agg} 种子 {seed} 步长 {token[(server, agg)]}: "
                    f"主窗口 test {100 * acc(server, agg, seed, 'test_acc'):.4f}%，"
                    f"val {100 * acc(server, agg, seed, 'val_acc'):.4f}%。"
                )
    lines.append("")
    effects = []
    by_seed = {}
    for seed in SEEDS:
        item = {"full_seed": seed}
        for server in SERVERS:
            for agg in AGGS:
                item[f"A_{server}_{agg}"] = 100.0 * acc(server, agg, seed, "test_acc")
            item[f"D_{server}"] = item[f"A_{server}_cwmed"] - item[f"A_{server}_umean"]
        for server in SERVERS:
            item[f"M_{server}"] = item[f"D_{server}"] - item["D_S0"]
        item["Delta_L"] = item["D_C"] - item["D_L"]
        item["Delta_G"] = item["D_C"] - item["D_G"]
        item["I"] = item["D_S3"] - item["D_S0"]
        item["D_S3_minus_D_C"] = item["D_S3"] - item["D_C"]
        effects.append(item)
        by_seed[seed] = item
    effect_frame = pd.DataFrame(effects)
    effect_frame.to_csv(OUT / "csv" / "per_seed_effects.csv", index=False)
    lines.append("## 7. 主问题")
    lines.append("")
    m_l = _ci([item["M_L"] for item in effects])
    m_g = _ci([item["M_G"] for item in effects])
    p_l = _p_greater(m_l)
    p_g = _p_greater(m_g)
    holm = _holm([("L", p_l), ("G", p_g)])
    lines.append(f"- M(L)：{_fmt(m_l)}。单侧 p {p_l:.6g}，Holm p {holm['L']:.6g}。{_mitigation_phrase(m_l)}。")
    lines.append(f"- M(G)：{_fmt(m_g)}。单侧 p {p_g:.6g}，Holm p {holm['G']:.6g}。{_mitigation_phrase(m_g)}。")
    d_l = _ci([item["Delta_L"] for item in effects])
    d_g = _ci([item["Delta_G"] for item in effects])
    lines.append(f"- Δ(L)：{_fmt(d_l)}。{_delta_phrase('L', d_l)}。")
    lines.append(f"- Δ(G)：{_fmt(d_g)}。{_delta_phrase('G', d_g)}。")
    lines.append("")
    lines.append("## 8. 绝对精度")
    lines.append("")
    for server in SERVERS:
        for agg in AGGS:
            summary = _ci([item[f"A_{server}_{agg}"] for item in effects])
            lines.append(f"- A({server}, {agg})：{_fmt(summary)}。")
    for server in ("L", "G", "C", "S1", "S3"):
        for agg in AGGS:
            vals = [item[f"A_{server}_{agg}"] - item[f"A_S0_{agg}"] for item in effects]
            lines.append(f"- A({server}, {agg}) - A(S0, {agg})：{_fmt(_ci(vals))}。")
    lines.append("")
    lines.append("## 9. 次要结果")
    lines.append("")
    eye = _ci([item["I"] for item in effects])
    p_i = _p_greater(eye)
    lines.append(f"- I = D(S3) - D(S0)：{_fmt(eye)}。单侧 p {p_i:.6g}。{_mitigation_phrase(eye)}。")
    m_s1 = _ci([item["M_S1"] for item in effects])
    s1_cells = [cell for cell in selection["cells"] if cell["server"] == "S1"]
    unresolved = "、".join(f"{cell['agg']} {'是' if cell['unresolved'] else '否'}" for cell in s1_cells)
    lines.append(f"- M(S1)：{_fmt(m_s1)}。{_mitigation_phrase(m_s1)}。S1 边缘未解决：{unresolved}。")
    gap = _ci([item["D_S3_minus_D_C"] for item in effects])
    lines.append(f"- D(S3) - D(C)：{_fmt(gap)}。两者步长各自选定，不是只改了 β₁。")
    lines.append("")
    lines.append("| 种子 | D(S0) | D(C) | D(L) | D(G) | D(S3) | D(S1) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for item in effects:
        lines.append(
            f"| {item['full_seed']} | {item['D_S0']:.4f} | {item['D_C']:.4f} | {item['D_L']:.4f} | "
            f"{item['D_G']:.4f} | {item['D_S3']:.4f} | {item['D_S1']:.4f} |"
        )
    lines.append("")
    for label, values in (("M(L)", [item["M_L"] for item in effects]), ("M(G)", [item["M_G"] for item in effects]), ("I", [item["I"] for item in effects])):
        pvalue, k, n = _sign(values)
        lines.append(f"- {label} 单侧符号检验 p {pvalue:.6g}，正号 {k}/{n}。")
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
                summary_rows.append({
                    "how": how, "server": server, "agg": agg, "layer": "",
                    "quantity": column, "value": _reduce(block, column, how),
                })
    denom = pd.read_csv(OUT / "csv" / "diag_denom.csv")
    denom = denom[denom["round"].between(410, 500)].copy()
    denom["ratio_layer"] = denom["norm_layer"] / denom["norm_coord"].where(denom["norm_coord"] != 0)
    denom["ratio_glob"] = denom["norm_glob"] / denom["norm_coord"].where(denom["norm_coord"] != 0)
    denom_cols = ["ratio_layer", "ratio_glob", "cos_coord_g", "cos_coord_layergraft", "cos_layer_g"]
    for (server, agg), block in denom.groupby(["server", "agg"]):
        for how, title in (("median", "中位数口径"), ("mean", "平均口径")):
            bits = [f"{column} {_num(_reduce(block, column, how))}" for column in denom_cols]
            lines.append(f"- {server} {agg} 分母 {title}: " + "，".join(bits) + "。")
            for column in denom_cols:
                summary_rows.append({
                    "how": how, "server": server, "agg": agg, "layer": "",
                    "quantity": column, "value": _reduce(block, column, how),
                })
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
                summary_rows.append({
                    "how": how, "server": server, "agg": agg, "layer": name,
                    "quantity": column, "value": value,
                })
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
                summary_rows.append({
                    "how": how, "server": server, "agg": agg, "layer": "",
                    "quantity": column, "value": _reduce(block, column, how),
                })
    pd.DataFrame(summary_rows).to_csv(OUT / "csv" / "diag_summary.csv", index=False)
    lines.append("")
    lines.append("## 11. 功效说明")
    lines.append("")
    for label, summary in (("M(L)", m_l), ("M(G)", m_g)):
        lines.append(f"- {label} 的 SD {summary['sd']:.4f}，n=16 时检验均值大于 0、真实值为 1 pp 的检出率 {_power(16, summary['sd'], 1.0):.4f}。")
    for label, summary in (("Δ(L)", d_l), ("Δ(G)", d_g)):
        lines.append(
            f"- {label} 的 SD {summary['sd']:.4f}，真实值为 0 时 90% CI 落入 ±1 pp 的抽样比例 {_inside_prob(summary['sd']):.4f}"
            "（10 万次，种子 20261202）。"
        )
    lines.append("")
    lines.append("## 12. 停下或失稳的 run")
    lines.append("")
    stopped = [row for row in runs if row.get("status") != "ok"]
    unstable_rows = [
        f"{cell['server']} {cell['agg']} 步长 {row['token']}"
        for cell in selection["cells"] for row in cell["rows"] if row.get("unstable")
    ]
    if not stopped and not unstable_rows:
        lines.append("没有。")
    for row in stopped:
        lines.append(f"- {row['run_id']}: {row['status']}")
    for text in unstable_rows:
        lines.append(f"- 失稳：{text}")
    questions = (OUT / "QUESTIONS.md").read_text(encoding="utf-8").strip()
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
    (OUT / "MECHA_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'MECHA_REPORT.md'}", flush=True)
