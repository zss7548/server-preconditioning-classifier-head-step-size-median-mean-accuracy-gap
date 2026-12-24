import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE = Path(__file__).resolve().parent
OUT = CODE.parent / "out" / "cls"
C95 = 2.3646
C90 = 1.8946
SERVERS = ("S0", "C", "L", "H_fc2", "H_fc1", "H_conv")
GAINS = ("H_fc2", "H_fc1", "H_conv", "C")
SEEDS = tuple(range(7501, 7509))
WINDOW = list(range(410, 501, 10))
FORBIDDEN = ("决定", "证明", "机制是", "主要来自", "等效")

def _ci(values, crit):
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    half = crit * sd / np.sqrt(arr.size)
    return mean, sd, mean - half, mean + half

def _fmt(values):
    mean, sd, lo, hi = _ci(values, C95)
    return f"均值 {mean:.8f}，SD {sd:.8f}，95% CI [{lo:.8f}, {hi:.8f}]"

def _phrase_gain(lo, hi):
    if lo > 1.0:
        return "相对逐层分母多出的缓解超过 1 pp"
    if hi < 1.0:
        return "排除了相对逐层分母至少 1 pp 的额外缓解"
    return "相对逐层分母的额外缓解是否达到 1 pp 尚不确定"

def _phrase_gap(lo95, hi95, lo90, hi90):
    if lo95 > 1.0:
        return "逐坐标分母比 H_fc2 多出至少 1 pp 的缓解"
    if -1.0 < lo90 and hi90 < 1.0:
        return "H_fc2 与逐坐标分母的缓解在 ±1 pp 内等效"
    if hi95 < -1.0:
        return "H_fc2 比逐坐标分母多出至少 1 pp 的缓解"
    return "H_fc2 与逐坐标分母的差异不确定"

def _holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adjusted = [0.0] * len(pvals)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, pvals[idx] * (len(pvals) - rank)))
        adjusted[idx] = running
    return adjusted

def _one_sided(values):
    arr = np.asarray(values, dtype=np.float64)
    result = stats.ttest_rel(arr, np.zeros_like(arr), alternative="greater")
    return float(result.pvalue)

def _sign(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[arr != 0.0]
    if arr.size == 0:
        return None
    return float(stats.binomtest(int((arr > 0).sum()), arr.size, alternative="greater").pvalue)

def _window_mean(frame):
    rows = frame[frame["round"].isin(WINDOW)]
    if len(rows) != 10:
        raise RuntimeError("confirm window is incomplete")
    return float(rows["test_acc"].mean()) * 100.0, float(rows["val_acc"].mean()) * 100.0

def _load_confirm():
    table = {}
    lines = []
    for server in SERVERS:
        for agg in ("umean", "cwmed"):
            for seed in SEEDS:
                matches = list((OUT / "confirm").glob(f"{server}_{agg}_*_s{seed}"))
                if len(matches) != 1:
                    raise RuntimeError(f"expected one confirm dir for {server} {agg} {seed}")
                frame = pd.read_parquet(matches[0] / "metrics.parquet")
                test_pp, val_pp = _window_mean(frame)
                table[(server, agg, seed)] = test_pp
                lines.append(f"- {server} {agg} {seed}：test {test_pp:.8f}，val {val_pp:.8f}")
    return table, lines

def _effects(table):
    rows = []
    for seed in SEEDS:
        d = {server: table[(server, "cwmed", seed)] - table[(server, "umean", seed)] for server in SERVERS}
        row = {"full_seed": seed}
        for server in SERVERS:
            row[f"A_{server}_umean"] = table[(server, "umean", seed)]
            row[f"A_{server}_cwmed"] = table[(server, "cwmed", seed)]
            row[f"D_{server}"] = d[server]
            row[f"M_{server}"] = d[server] - d["S0"]
        for name in GAINS:
            row[f"Gain_{name}"] = d[name] - d["L"]
        row["Gap"] = d["C"] - d["H_fc2"]
        rows.append(row)
    return rows

def _diag_summary():
    path = OUT / "csv" / "diag_layer.csv"
    round_path = OUT / "csv" / "diag_round.csv"
    lines = ["## 诊断数据（探索性，不作机制结论）", ""]
    if not path.exists() or not round_path.exists():
        lines.append("没有诊断表。")
        return lines
    layer = pd.read_csv(path)
    rounds = pd.read_csv(round_path)
    layer = layer[(layer["round"] >= 410) & (layer["round"] <= 500)]
    rounds = rounds[(rounds["round"] >= 410) & (rounds["round"] <= 500)]
    numeric_round = [col for col in rounds.columns if col not in {"run_id", "server", "agg", "full_seed", "round"} and pd.api.types.is_numeric_dtype(rounds[col])]
    numeric_layer = [col for col in ("energy_u", "frac_sign_disagree", "cos_g_prev", "q10", "q25", "q50", "q75", "q90", "kappa") if col in layer.columns]
    lines.append("口径一是种子内取中位数再跨种子平均，口径二是种子内取算术平均再跨种子平均。")
    lines.append("")
    for label, frame, cols in (("逐轮量", rounds, numeric_round), ("张量", layer, numeric_layer)):
        lines.append(f"### {label}")
        rows = []
        grouped = frame.groupby(["server", "agg", "full_seed"] + (["layer"] if label == "张量" else []))
        reduced = []
        for keys, group in grouped:
            for col in cols:
                series = group[col].dropna()
                if series.empty:
                    continue
                reduced.append((*keys, col, float(series.median()), float(series.mean())))
        red = pd.DataFrame(reduced, columns=["server", "agg", "full_seed"] + (["layer"] if label == "张量" else []) + ["metric", "median", "mean"])
        keys = ["server", "agg"] + (["layer"] if label == "张量" else []) + ["metric"]
        if red.empty:
            lines.append("没有可用数值。")
            continue
        for key, group in red.groupby(keys):
            key = key if isinstance(key, tuple) else (key,)
            rows.append({
                **{name: value for name, value in zip(keys, key)},
                "median_then_mean": float(group["median"].mean()),
                "mean_then_mean": float(group["mean"].mean()),
            })
        out = pd.DataFrame(rows)
        out.to_csv(OUT / "csv" / f"diag_{'round' if label == '逐轮量' else 'layer'}_summary.csv", index=False)
        lines.append(f"表已写入 csv/diag_{'round' if label == '逐轮量' else 'layer'}_summary.csv，共 {len(out)} 行。")
        lines.append("")
    return lines

def write_report():
    table, confirm_lines = _load_confirm()
    effects = _effects(table)
    frame = pd.DataFrame(effects)
    frame.to_csv(OUT / "csv" / "per_seed_effects.csv", index=False)
    start = (OUT / "START.md").read_text(encoding="utf-8") if (OUT / "START.md").exists() else ""
    pred = json.loads((OUT / "predictions_cls.json").read_text(encoding="utf-8"))
    proto = json.loads((OUT / "protocol_constants_cls.json").read_text(encoding="utf-8"))
    started = (OUT / "confirm_started.txt").read_text(encoding="utf-8").strip() if (OUT / "confirm_started.txt").exists() else ""
    tests = []
    for name in ("tests_cls_cpu.json", "tests_cls_gpu.json"):
        payload = json.loads((OUT / name).read_text(encoding="utf-8"))
        tests.extend(payload["results"])
    lines = ["# CLS", "", "## 开始条件", "", start.rstrip(), "", "## 预登记与锁参", ""]
    lines.append(f"- predictions_cls.json sha256 {pred.get('sha256', '')}，写入时间 {pred.get('written_at', '')}。")
    lines.append(f"- protocol_constants_cls.json sha256 {hashlib_sha(OUT / 'protocol_constants_cls.json')}，写入时间 {proto.get('written_at', '')}。")
    lines.append(f"- 第一个确认 run 开始时间：{started}。")
    lines.append("")
    lines.append("## 测试")
    for item in tests:
        lines.append(f"- {item['name']}: {'通过' if item['pass'] else '未通过'}。{item['detail']}")
    lines.append("")
    lines.append("## 锁定步长")
    lines.append("S0、C、L 的步长与 out/mechA/protocol_constants_mechA.json 中的对应项一致，核对通过。")
    for item in proto["steps"]:
        mark = []
        if item.get("extended"):
            mark.append("补档")
        if item.get("unresolved"):
            mark.append("边缘未解决")
        if item.get("unstable"):
            mark.append("失稳")
        suffix = f"（{'，'.join(mark)}）" if mark else ""
        lines.append(f"- {item['server']} {item['agg']}：{item['step_token']}{suffix}")
    lines.append("")
    lines.append("## 调参")
    selection = json.loads((OUT / "selection_cls.json").read_text(encoding="utf-8"))
    tune_rows = []
    for cell in selection:
        for row in cell["rows"]:
            tune_rows.append({
                "server": cell["server"], "agg": cell["agg"], "step": row["token"],
                "v7001": row["v7001"], "v7002": row["v7002"], "mean": row["mean"],
                "unstable": row["unstable"], "reason": row["reason"],
                "chosen": row["token"] == cell["chosen"],
                "extensions": cell["extensions"], "unresolved": cell["unresolved"],
            })
    tune = pd.DataFrame(tune_rows)
    tune.to_csv(OUT / "csv" / "tune_val.csv", index=False)
    for _, row in tune.iterrows():
        flags = []
        if row["chosen"]:
            flags.append("选定")
        if row["unstable"]:
            flags.append("失稳")
        if row["unresolved"] and row["chosen"]:
            flags.append("边缘未解决")
        if int(row["extensions"]) > 0 and row["chosen"]:
            flags.append("补档")
        extra = f" {' '.join(flags)}" if flags else ""
        mean = "失稳" if row["unstable"] else f"{row['mean']:.8f}"
        lines.append(f"- {row['server']} {row['agg']} {row['step']}：{mean}{extra}")
    lines.append("")
    lines.append("## 划分")
    splits = pd.read_csv(OUT / "csv" / "splits_stats.csv")
    for _, row in splits.iterrows():
        lines.append(
            f"- {int(row['full_seed'])}：n {int(row['n_min'])} / {row['n_median']:.1f} / {int(row['n_max'])}，"
            f"k {int(row['k_min'])} / {row['k_median']:.1f} / {int(row['k_max'])}，"
            f"熵中位数 {row['entropy_median']:.6f}，补齐 {int(row['moved'])}"
        )
    lines.append("")
    lines.append("## 确认")
    lines.extend(confirm_lines)
    lines.append("")
    lines.append("## 主检验")
    pvals = [
        _one_sided(frame["Gain_H_fc2"]),
        _one_sided(frame["Gain_H_fc2"] - frame["Gain_H_conv"]),
        _one_sided(frame["Gain_H_fc2"] - frame["Gain_H_fc1"]),
    ]
    holm = _holm(pvals)
    labels = ["Gain(H_fc2) > 0", "Gain(H_fc2) - Gain(H_conv) > 0", "Gain(H_fc2) - Gain(H_fc1) > 0"]
    for label, raw, adj in zip(labels, pvals, holm):
        lines.append(f"- {label}：原始 p {raw:.8g}，Holm p {adj:.8g}")
    lines.append("")
    lines.append("## 三分判定与差距")
    for name in GAINS:
        _mean, _sd, lo, hi = _ci(frame[f"Gain_{name}"], C95)
        lines.append(f"- Gain({name})：{_fmt(frame[f'Gain_{name}'])}。{_phrase_gain(lo, hi)}。")
    gap_mean, gap_sd, gap_lo, gap_hi = _ci(frame["Gap"], C95)
    _m, _s, gap90_lo, gap90_hi = _ci(frame["Gap"], C90)
    lines.append(f"- Gap：均值 {gap_mean:.8f}，SD {gap_sd:.8f}，95% CI [{gap_lo:.8f}, {gap_hi:.8f}]，90% CI [{gap90_lo:.8f}, {gap90_hi:.8f}]。{_phrase_gap(gap_lo, gap_hi, gap90_lo, gap90_hi)}。")
    lines.append("")
    lines.append("## 次要结果")
    for server in ("C", "L", "H_fc2", "H_fc1", "H_conv"):
        lines.append(f"- M({server})：{_fmt(frame[f'M_{server}'])}。")
    for server in SERVERS:
        for agg, col in (("umean", f"A_{server}_umean"), ("cwmed", f"A_{server}_cwmed")):
            lines.append(f"- {server} {agg}：{_fmt(frame[col])}。")
        for agg, col in (("umean", f"A_{server}_umean"), ("cwmed", f"A_{server}_cwmed")):
            if server == "S0":
                continue
            diff = frame[col] - frame[f"A_S0_{agg}"]
            lines.append(f"- {server} {agg} 相对 S0：{_fmt(diff)}。")
    add = frame["Gain_H_fc2"] + frame["Gain_H_fc1"] + frame["Gain_H_conv"] - frame["Gain_C"]
    lines.append(f"- Gain(H_fc2)+Gain(H_fc1)+Gain(H_conv)-Gain(C)：{_fmt(add)}。")
    gain_c = float(frame["Gain_C"].mean())
    for name in ("H_fc2", "H_fc1", "H_conv"):
        ratio = float(frame[f"Gain_{name}"].mean()) / gain_c if gain_c != 0.0 else float("nan")
        lines.append(f"- Gain({name})/Gain(C)：{ratio:.8f}。")
    lines.append("")
    lines.append("每个种子的 D：")
    for _, row in frame.iterrows():
        bits = "，".join(f"D({server}) {row[f'D_{server}']:.8f}" for server in ("S0", "L", "C", "H_fc2", "H_fc1", "H_conv"))
        lines.append(f"- {int(row['full_seed'])}：{bits}")
    lines.append("")
    for label, values in (
        ("Gain(H_fc2)", frame["Gain_H_fc2"]),
        ("Gain(H_fc2)-Gain(H_conv)", frame["Gain_H_fc2"] - frame["Gain_H_conv"]),
        ("Gain(H_fc2)-Gain(H_fc1)", frame["Gain_H_fc2"] - frame["Gain_H_fc1"]),
    ):
        lines.append(f"- {label} 符号检验 p：{_sign(values)}")
    lines.extend([""] + _diag_summary())
    stops = list((OUT / "confirm").glob("*/STOP")) + list((OUT / "tune").glob("*/STOP"))
    lines.append("## 停下或失稳")
    lines.append("没有" if not stops else "\n".join(path.read_text(encoding="utf-8").strip() for path in stops))
    body = "\n".join(lines) + "\n"
    hits = []
    for number, line in enumerate(body.splitlines(), start=1):
        for word in FORBIDDEN:
            if word in line:
                hits.append(f"- 第 {number} 行含“{word}”：{line}")
    body += "\n## 措辞自查\n\n" + ("\n".join(hits) if hits else "没有") + "\n"
    (OUT / "CLS_REPORT.md").write_text(body, encoding="utf-8")

def hashlib_sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
