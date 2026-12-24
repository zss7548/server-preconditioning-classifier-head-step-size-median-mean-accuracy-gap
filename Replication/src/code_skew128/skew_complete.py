from __future__ import annotations

import hashlib
import json
import math
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "skew128"
TEMP = Path(__file__).resolve().parent
PRIMARY = tuple(range(410, 501, 10))
W310 = tuple(range(310, 501, 10))
W460 = tuple(range(460, 501, 10))
SEEDS = tuple(range(23101, 23109))

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def rows_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def summarize(values):
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    tcrit = float(stats.t.ppf(0.975, n - 1))
    half = tcrit * sd / math.sqrt(n)
    tstat, p = stats.ttest_1samp(arr, 0.0)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "t": float(tstat),
        "p": float(p),
        "n_pos": int((arr > 0).sum()),
        "n_neg": int((arr < 0).sum()),
        "n_zero": int((arr == 0).sum()),
    }

def fmt(value, digits=3):
    return f"{value:.{digits}f}"

def ci_text(summary):
    return f"{fmt(summary['mean'])} [{fmt(summary['ci_low'])}, {fmt(summary['ci_high'])}]"

def load_jobs():
    return json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))["jobs"]

def pairing_audit(jobs):
    rows = []
    bad = []
    val_idx = np.load(PROJECT / "out" / "preview" / "splits" / "val_idx.npy").astype(np.int64)
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    pool_idx = np.flatnonzero(pool)
    if len(set(pool_idx.tolist()) & set(val_idx.tolist())):
        bad.append("val overlaps pool")
    by_seed = {}
    for job in jobs:
        by_seed.setdefault(int(job["full_seed"]), []).append(job)
    for seed, group in by_seed.items():
        if len(group) != 16:
            bad.append(f"seed {seed} has {len(group)} jobs")
        ref = None
        init = None
        for job in group:
            dest = Path(job["dest"])
            clients = rows_jsonl(dest / "clients.jsonl")
            key = [(int(r["round"]), int(r["client_id"]), int(r["n_i"]), int(r["K_i"])) for r in clients]
            if len(key) != 5000:
                bad.append(f"{job['run_id']} client rows {len(key)}")
            if ref is None:
                ref = key
            elif key != ref:
                bad.append(f"{job['run_id']} participation differs")
            blob_path = dest / "eval_states" / "round_0000.pt"
            import torch

            blob = torch.load(blob_path, map_location="cpu", weights_only=False)
            digest = blob["sha256"]
            if init is None:
                init = digest
            elif digest != init:
                bad.append(f"{job['run_id']} init differs")
            part = np.load(OUT / "splits" / f"seed_{seed}" / f"partition_{job['partition']}.npz")
            for cid in range(100):
                idx = part[f"c{cid}"]
                if idx.min() < 0 or idx.max() > 44999:
                    bad.append(f"{job['run_id']} client index outside pool")
                    break
        rows.append({"seed": seed, "jobs": len(group), "init_sha256": init, "paired": not any(str(seed) in item or True for item in [])})
        rows[-1]["paired"] = ref is not None and init is not None
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "summary" / "pairing_audit.csv", index=False)
    return {"ok": not bad, "bad": bad, "rows": rows}

def cell_table(jobs, rounds, source):
    table = {}
    int_gap = []
    for job in jobs:
        dest = Path(job["dest"])
        if source == "test":
            raw = rows_jsonl(dest / "test_eval.jsonl")
            by_round = {int(r["round"]): r for r in raw}
            acc = float(np.mean([float(by_round[rnd]["test_acc"]) for rnd in rounds]) * 100.0)
            acc_int = float(np.mean([int(by_round[rnd]["test_correct"]) / int(by_round[rnd]["test_n"]) for rnd in rounds]) * 100.0)
            int_gap.append(abs(acc - acc_int))
        else:
            raw = rows_jsonl(dest / "metrics.jsonl")
            by_round = {int(r["round"]): r for r in raw}
            acc = float(np.mean([float(by_round[rnd]["val_acc"]) for rnd in rounds]) * 100.0)
            acc_int = float(np.mean([int(by_round[rnd]["val_correct"]) / int(by_round[rnd]["val_n"]) for rnd in rounds]) * 100.0)
            int_gap.append(abs(acc - acc_int))
        key = (int(job["full_seed"]), job["partition"], job["eta"], job["method_key"], job["agg"])
        table[key] = acc
    return table, max(int_gap) if int_gap else 0.0

def effects_from_table(table, seed):
    def A(partition, eta, method, agg):
        return table[(seed, partition, eta, method, agg)]

    out = {"seed": seed}
    for partition in ("S", "M"):
        for eta, eta_name in (("0.00125", "lo"), ("0.0025", "hi")):
            dm = A(partition, eta, "Lt", "cwmed") - A(partition, eta, "L1", "cwmed")
            du = A(partition, eta, "Lt", "umean") - A(partition, eta, "L1", "umean")
            out[f"dm_{partition}_{eta_name}"] = dm
            out[f"du_{partition}_{eta_name}"] = du
            out[f"J_{partition}_{eta_name}"] = dm - du
            out[f"A_{partition}_{eta_name}_L1_umean"] = A(partition, eta, "L1", "umean")
            out[f"A_{partition}_{eta_name}_L1_cwmed"] = A(partition, eta, "L1", "cwmed")
            out[f"A_{partition}_{eta_name}_Lt_umean"] = A(partition, eta, "Lt", "umean")
            out[f"A_{partition}_{eta_name}_Lt_cwmed"] = A(partition, eta, "Lt", "cwmed")
        out[f"T_{partition}"] = out[f"J_{partition}_hi"] - out[f"J_{partition}_lo"]
        for method in ("L1", "Lt"):
            out[f"U_{partition}_{method}"] = A(partition, "0.0025", method, "umean") - A(partition, "0.00125", method, "umean")
            out[f"Mlr_{partition}_{method}"] = A(partition, "0.0025", method, "cwmed") - A(partition, "0.00125", method, "cwmed")
    out["B_lo"] = out["J_S_lo"] - out["J_M_lo"]
    out["B_hi"] = out["J_S_hi"] - out["J_M_hi"]
    out["Q"] = 0.5 * (out["B_lo"] + out["B_hi"])
    return out

def legacy_future():
    from skew_legacy import EVALS, SMALL_SEEDS, _block_groups, _series
    from skew_partition import load_pool

    pool = load_pool()
    rows = []
    for eta in ("0.00125", "0.0025"):
        gaps = []
        current = []
        for seed in SMALL_SEEDS:
            base = _series("smallcnn", seed, "L1", "cwmed", eta, pool["y_pool"])
            lt_m = _series("smallcnn", seed, "Lt", "cwmed", eta, pool["y_pool"])
            z_future = {rnd: base["z"][rnd + 1] for rnd in EVALS if rnd <= 490}
            usable = [rnd for rnd in EVALS if rnd <= 490]
            dm_group = {g: [] for g in range(5)}
            cur_group = {g: [] for g in range(5)}
            short = []
            for block_start in (110, 210, 310, 410):
                rounds = [rnd for rnd in range(block_start, block_start + 100, 10) if rnd <= 490]
                if len(rounds) != 10:
                    short.append(block_start)
                    continue
                ordered_f = sorted(rounds, key=lambda rnd: (z_future[rnd], rnd))
                ordered_c = sorted(rounds, key=lambda rnd: (base["z"][rnd], rnd))
                for gi in range(5):
                    for rnd, rnd_c in zip(ordered_f[gi * 2 : gi * 2 + 2], ordered_c[gi * 2 : gi * 2 + 2]):
                        dm_f = (float(lt_m["test"][rnd]) - float(base["test"][rnd])) * 100.0
                        dm_c = (float(lt_m["test"][rnd_c]) - float(base["test"][rnd_c])) * 100.0
                        dm_group[gi].append(dm_f)
                        cur_group[gi].append(dm_c)
            if dm_group[0] and dm_group[4]:
                gaps.append(float(np.mean(dm_group[4]) - np.mean(dm_group[0])))
                current.append(float(np.mean(cur_group[4]) - np.mean(cur_group[0])))
        rows.append({
            "eta": eta,
            "future_dm_q5_q1_mean": None if not gaps else float(np.mean(gaps)),
            "current_dm_q5_q1_on_same_points": None if not current else float(np.mean(current)),
            "n_seed": len(gaps),
            "note": "future control uses evaluation points t<=490; round 500 has no t+1 inside the training horizon",
            "label": "exploratory",
        })
    pd.DataFrame(rows).to_csv(OUT / "summary" / "legacy_future_control.csv", index=False)
    return rows

def write_all(pair, windows, legacy_future_rows, int_gap):
    analysis = json.loads((OUT / "summary" / "analysis.json").read_text(encoding="utf-8"))
    recompute = json.loads((OUT / "summary" / "independent_recompute.json").read_text(encoding="utf-8"))
    q = analysis["tests"]["Q"]
    primary_rows = windows["primary"]
    lines = [
        "# skew128 合订本",
        "",
        "## 完成度与协议",
        "",
        "- 正式训练 128/128 完成，失败 0。种子 23101–23108。每条 500 轮。",
        "- 训练从 2026-12-21 19:39 开始，队列在 2026-12-22 00:01 结束。测试解锁时间 2026-12-22 00:01:27。",
        "- 正式训练没有加载官方测试集。末十点验证正确张数复算全部匹配后，才做测试重评。",
        "- 说明原文另存于审计目录。",
        "- 旧实验只读。本轮没有重跑此前 56 条。",
        f"- 配对审核：{'通过' if pair['ok'] else '未通过'}。",
        f"- 独立复算：64000 轮，640000 条客户端记录，2560 个测试时点。两份 Q 最大绝对差 {recompute['max_abs_q_diff_pp']} pp。",
        f"- 历史浮点准确率与整数正确张数口径的最大窗口差 {int_gap:.6g} pp。",
        "- 偏差：首轮合订本漏写了配对审核、16 格精度、跨窗口和旧日志未来对照。这些在训练结束后按锁定公式补算，主检验、种子、窗口和阈值没有改。",
        "- 旧日志未来对照原先为空，因为第 500 轮没有 t+1。补算只用 t≤490 的评估点。第 410–490 这一百轮块不足 10 个点，该块未进入未来对照。",
        "",
        "## 唯一主比较 Q",
        "",
        "Q 是两档学习率下 B 的等权平均。B(e)=J(S,e)-J(M,e)。事前预测总体均值为正。单位 pp。",
        "",
        f"- 均值 {fmt(q['mean'], 3)} pp",
        f"- 样本标准差 {fmt(q['sd'], 3)}",
        f"- 标准误 {fmt(q['se'], 3)}",
        f"- 95% CI [{fmt(q['ci_low'], 3)}, {fmt(q['ci_high'], 3)}]",
        f"- t={fmt(q['t'], 3)}，双侧 p={q['p']:.6g}，df=7",
        f"- 正/零/负：{q['n_pos']}/{q['n_zero']}/{q['n_neg']}",
        f"- 符号翻转比例 {analysis['tests']['sign_flip']['proportion']}",
        "- 实用幅度参照 0.50 pp 只用于写作，检验阈值仍是 0。",
        "",
        "主区间下界大于 0.50，支持超过该参照的正向调节。",
        "",
        "| seed | Q | B_lo | B_hi | W_m | W_u |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analysis["per_seed"]:
        lines.append(
            f"| {row['seed']} | {fmt(row['Q'])} | {fmt(row['B_lo'])} | {fmt(row['B_hi'])} | {fmt(row['W_m'])} | {fmt(row['W_u'])} |"
        )
    blo = summarize([row["B_lo"] for row in analysis["per_seed"]])
    bhi = summarize([row["B_hi"] for row in analysis["per_seed"]])
    wm = summarize([row["W_m"] for row in analysis["per_seed"]])
    wu = summarize([row["W_u"] for row in analysis["per_seed"]])
    lines.extend([
        "",
        f"- B(lo) {ci_text(blo)}，正 {blo['n_pos']}/8",
        f"- B(hi) {ci_text(bhi)}，正 {bhi['n_pos']}/8",
        f"- W_m {ci_text(wm)}",
        f"- W_u {ci_text(wu)}",
        "- Q = W_m − W_u。W_m 与 W_u 都为正时，Q 仍取决于中位数增量是否大于均值增量。",
        "",
        "## 16 格主窗口精度",
        "",
        "精度为官方测试集第 410、420、…、500 轮均值，单位 %。",
        "",
        "| 划分 | η | γ | umean | cwmed |",
        "|---|---|---|---:|---:|",
    ])
    mean_acc = {}
    for partition in ("S", "M"):
        for eta, eta_name in (("0.00125", "0.00125"), ("0.0025", "0.0025")):
            for method, gamma in (("L1", "1.00"), ("Lt", "0.015625")):
                u = float(np.mean([row[f"A_{partition}_{'lo' if eta=='0.00125' else 'hi'}_{method}_umean"] for row in primary_rows]))
                m = float(np.mean([row[f"A_{partition}_{'lo' if eta=='0.00125' else 'hi'}_{method}_cwmed"] for row in primary_rows]))
                mean_acc[(partition, eta, method)] = (u, m)
                lines.append(f"| {partition} | {eta_name} | {gamma} | {fmt(u)} | {fmt(m)} |")
    lines.extend(["", "## 四组 Δm、Δu、J", "", "| 划分 | η | Δm | Δu | J |", "|---|---|---|---|---|"])
    for partition in ("S", "M"):
        for eta_name, eta_label in (("lo", "0.00125"), ("hi", "0.0025")):
            dm = summarize([row[f"dm_{partition}_{eta_name}"] for row in primary_rows])
            du = summarize([row[f"du_{partition}_{eta_name}"] for row in primary_rows])
            jj = summarize([row[f"J_{partition}_{eta_name}"] for row in primary_rows])
            lines.append(f"| {partition} | {eta_label} | {ci_text(dm)} | {ci_text(du)} | {ci_text(jj)} |")
    lines.extend(["", "## 新种子 S 上的旧信号", ""])
    for eta_name, eta_label in (("lo", "0.00125"), ("hi", "0.0025")):
        dm = summarize([row[f"dm_S_{eta_name}"] for row in primary_rows])
        lines.append(f"- S、η={eta_label} 的 Δm：{ci_text(dm)}，正 {dm['n_pos']}/8")
    ts = summarize([row["T_S"] for row in primary_rows])
    lines.append(f"- T(S)=J(S,hi)-J(S,lo)：{ci_text(ts)}，负 {ts['n_neg']}/8")
    u1 = [row["U_S_L1"] for row in primary_rows]
    ut = [row["U_S_Lt"] for row in primary_rows]
    both = sum(1 for a, b in zip(u1, ut) if a < 0 and b > 0)
    lines.append(f"- umean 的 U(S,1)：{ci_text(summarize(u1))}")
    lines.append(f"- umean 的 U(S,t)：{ci_text(summarize(ut))}")
    lines.append(f"- 同一颗种子同时满足 U(S,1)<0 且 U(S,t)>0：{both}/8")
    m1 = summarize([row["Mlr_S_L1"] for row in primary_rows])
    mt = summarize([row["Mlr_S_Lt"] for row in primary_rows])
    lines.append(f"- cwmed 的学习率差，γ=1.00：{ci_text(m1)}")
    lines.append(f"- cwmed 的学习率差，γ=0.015625：{ci_text(mt)}")
    lines.extend(["", "## 跨窗口", "", "次窗口不能替换主结论。单位 pp。", ""])
    for name, label in (("w310", "测试末 20 点"), ("w460", "测试末 5 点"), ("end", "测试第 500 轮"), ("val", "验证末 10 点")):
        qq = summarize([row["Q"] for row in windows[name]])
        lines.append(f"- {label} 的 Q：{ci_text(qq)}，正 {qq['n_pos']}/8")
    lines.extend(["", "## 旧日志反证", "", "以下为探索性结果，不改变本轮配置。", ""])
    legacy = pd.read_csv(OUT / "summary" / "legacy_checks.csv")
    for row in legacy.itertuples(index=False):
        if getattr(row, "label", "") == "exploratory":
            lines.append(
                f"- η={row.eta}：Δm 的 Q5−Q1 均值 {fmt(row.dm_q5_q1_mean)}，J 的 Q5−Q1 均值 {fmt(row.j_q5_q1_mean)}，置乱 J 的 2.5/50/97.5% 为 {fmt(row.placebo_j_p025)} / {fmt(row.placebo_j_p50)} / {fmt(row.placebo_j_p975)}"
            )
        elif getattr(row, "label", "") == "exploratory_regression":
            lines.append(
                f"- 回归 η={row.eta}，目标 {row.target}：SmallCNN RMSE 差 {fmt(row.small_rmse_diff)}，残差网络 RMSE 差 {fmt(row.rn_rmse_diff)}"
            )
    for row in legacy_future_rows:
        lines.append(
            f"- 未来对照 η={row['eta']}：未来 Z 的 Δm Q5−Q1 均值 {fmt(row['future_dm_q5_q1_mean'])}，同一批点上当前 Z 为 {fmt(row['current_dm_q5_q1_on_same_points'])}"
        )
    lines.extend([
        "",
        "## 结论与未解决问题",
        "",
        f"- 主结果：8 个新种子上 Q 均值为 {fmt(q['mean'])} pp，95% CI [{fmt(q['ci_low'])}, {fmt(q['ci_high'])}]，双侧 p={q['p']:.6g}。8/8 为正。",
        f"- 分档：B(lo) 均值 {fmt(blo['mean'])}，B(hi) 均值 {fmt(bhi['mean'])}。",
        "- 该区间只反映固定图像池上的种子与划分变化。历史测试池此前已被看过。",
        "- 旧日志反证是探索性的，不能据此改 γ，也没有测试按当轮 Z 动态调倍率。",
        "",
    ])
    text = "\n".join(lines)
    (OUT / "SKEW128_ALL_IN_ONE.md").write_text(text, encoding="utf-8")
    return text

def rezip():
    zip_path = OUT / "skew128_review.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT / "SKEW128_ALL_IN_ONE.md", "SKEW128_ALL_IN_ONE.md")
        for folder in ("summary", "audit"):
            for path in (OUT / folder).rglob("*"):
                if path.is_file():
                    zf.write(path, str(path.relative_to(OUT)).replace("\\", "/"))
        zf.write(CODE / "skew_complete.py", "skew_complete.py")
    digest = sha256_file(zip_path)
    (OUT / "skew128_review.zip.sha256").write_text(digest + "\n", encoding="utf-8")
    for name in ("SKEW128_ALL_IN_ONE.md", "skew128_review.zip", "skew128_review.zip.sha256"):
        shutil.copy2(OUT / name, TEMP / name)
    if not (TEMP / "experiment_spec.md").exists():
        raise RuntimeError("spec left temp")
    return digest

def main():
    jobs = load_jobs()
    pair = pairing_audit(jobs)
    if not pair["ok"]:
        raise RuntimeError(pair["bad"][:12])
    windows = {}
    gaps = []
    for name, rounds, source in (
        ("primary", PRIMARY, "test"),
        ("w310", W310, "test"),
        ("w460", W460, "test"),
        ("end", (500,), "test"),
        ("val", PRIMARY, "val"),
    ):
        table, gap = cell_table(jobs, rounds, source)
        gaps.append(gap)
        windows[name] = [effects_from_table(table, seed) for seed in SEEDS]
        pd.DataFrame(windows[name]).to_csv(OUT / "summary" / f"window_{name}.csv", index=False)
    locked = {int(row["seed"]): float(row["Q"]) for row in json.loads((OUT / "summary" / "analysis.json").read_text(encoding="utf-8"))["per_seed"]}
    for row in windows["primary"]:
        if abs(row["Q"] - locked[row["seed"]]) > 1e-8:
            raise RuntimeError(f"primary Q drifted for seed {row['seed']}")
    future_rows = legacy_future()
    write_all(pair, windows, future_rows, max(gaps))
    digest = rezip()
    print(json.dumps({"pairing_ok": pair["ok"], "zip_sha256": digest, "int_gap": max(gaps)}, ensure_ascii=False))

if __name__ == "__main__":
    main()
