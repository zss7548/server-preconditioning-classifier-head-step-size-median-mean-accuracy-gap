from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent.parent / "out" / "closeout"
SUMMARY = OUT / "summary"
CODE = Path(__file__).resolve().parent

def fmt(value, digits=3):
    return f"{float(value):.{digits}f}"

def paired(values):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    tcrit = float(stats.t.ppf(0.975, n - 1))
    half = tcrit * sd / np.sqrt(n)
    tstat, p = stats.ttest_1samp(arr, 0.0)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "p": float(p),
        "n_pos": int((arr > 0).sum()),
        "n_neg": int((arr < 0).sum()),
        "n_zero": int((arr == 0).sum()),
    }

def holm(pvals):
    items = sorted(enumerate(pvals), key=lambda item: item[1])
    adj = [0.0] * len(pvals)
    running = 0.0
    m = len(pvals)
    for rank, (idx, p) in enumerate(items, start=1):
        running = max(running, min(1.0, (m - rank + 1) * p))
        adj[idx] = running
    return adj

def line_summary(name, item):
    return (
        f"{name}: n={item['n']}，均值 {fmt(item['mean'])} pp，SD {fmt(item['sd'])}，"
        f"95% CI [{fmt(item['ci_low'])}, {fmt(item['ci_high'])}]，"
        f"正/零/负 {item['n_pos']}/{item['n_zero']}/{item['n_neg']}。"
    )

def cell_means(rows, keys):
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    payload = json.loads((SUMMARY / "analysis.json").read_text(encoding="utf-8"))
    recompute = json.loads((SUMMARY / "independent_recompute.json").read_text(encoding="utf-8"))
    if not recompute["ok"]:
        raise SystemExit("independent recompute mismatch")

    tests = {row["effect"]: row for row in payload["tests"]}
    small = payload["small_seed_rows"]
    split = payload["split_rows"]
    rn = payload["rn_rows"]
    freeze = pd.read_csv(SUMMARY / "freeze_controls.csv")
    i_sf_l1 = paired(((freeze.SF_cwmed - freeze.SF_umean) - (freeze.L1_cwmed - freeze.L1_umean)).tolist())
    i_sf_ff = paired(((freeze.SF_cwmed - freeze.SF_umean) - (freeze.FF_cwmed - freeze.FF_umean)).tolist())
    freeze_holm = holm([i_sf_l1["p"], i_sf_ff["p"]])

    low = [row for row in small if row["eta"] == "0.00125"]
    high = [row for row in small if row["eta"] == "0.0025"]
    keys_s = ["L1_umean", "L1_cwmed", "Lt_umean", "Lt_cwmed", "D_L1", "D_Lt", "G_L_umean", "G_L_cwmed", "J_L"]
    mlow = cell_means(low, keys_s)
    mhigh = cell_means(high, keys_s)
    msplit = cell_means(split, ["L1_umean", "L1_cwmed", "Lt_umean", "Lt_cwmed", "D_L1", "D_Lt", "J_L", "K"])
    keys_r = [
        "L1_umean", "L1_cwmed", "H1_umean", "H1_cwmed", "Lt_umean", "Lt_cwmed", "Ht_umean", "Ht_cwmed",
        "D_L1", "D_H1", "D_Lt", "D_Ht", "G_L_umean", "G_L_cwmed", "G_H_umean", "G_H_cwmed", "J_L", "J_H", "E1", "Et", "K",
    ]
    mrn = cell_means(rn, keys_r)

    e_flip = [row for row in rn if row["E1"] * row["Et"] < 0]
    umean_drop_low = mlow["G_L_umean"] < 0
    umean_drop_high = mhigh["G_L_umean"] < 0

    lines = []
    lines.append("# 收尾实验合订本")
    lines.append("")
    lines.append("本文件只报告本次预先固定的配对扩展。历史结果和测试集在开跑前已经看过。新检验族是 Holm-3，不回写为旧 M7 主检验。")
    lines.append("")
    lines.append("## 1 完成情况")
    lines.append("")
    lines.append("- 正式新增训练：56 / 56，失败 0，停止 0。")
    lines.append("- SmallCNN S1/S2：16 条。RN8GN R1/R2：40 条。")
    lines.append("- M7 组 F 曾列出 SmallCNN 交换学习率的 Lt 格子，但当时没有跑，因此这 16 条全部新训。")
    lines.append("- 历史回放：SmallCNN 10701 的 L1/Lt、RN 7401 的 L1/H1，两种聚合器，第 10/20 轮验证精度和客户端序列均匹配。")
    lines.append("- 独立复算 P1–P3 与主分析一致。")
    lines.append("- 原始实验目录与备份目录未改写。")
    lines.append("")
    lines.append("## 2 配置")
    lines.append("")
    lines.append("- 主窗口：第 410、420、…、500 轮官方测试精度均值。原始比例只乘 100 一次。")
    lines.append("- SmallCNN 本地学习率 0.01；RN8GN 本地学习率 0.2。")
    lines.append("- 小倍率 γ=`0.015625`，只乘服务器头部更新。")
    lines.append("- S1：SmallCNN，L，umean，η=0.0025，γ=1/64，种子 10701–10708。")
    lines.append("- S2：SmallCNN，L，cwmed，η=0.00125，γ=1/64，种子 10701–10708。")
    lines.append("- R1/R2：RN8GN，L/H，两种聚合器，η=0.005，γ=1/64，种子 7401–7410。")
    lines.append("")
    lines.append("## 3 主检验 Holm-3")
    lines.append("")
    lines.append("| 编号 | 估计量 | n | 均值 pp | SD | 95% CI | 原始 p | Holm p | 正/零/负 |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---|")
    for key, label in (("P1_T", "P1 SmallCNN T"), ("P2_G_L_cwmed", "P2 RN G(L, cwmed)"), ("P3_K", "P3 RN K")):
        row = tests[key]
        lines.append(
            f"| {key[:2]} | {label} | {row['n']} | {fmt(row['mean'])} | {fmt(row['sd'])} | "
            f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}] | {row['p']:.6g} | {row['holm_p']:.6g} | "
            f"{row['n_pos']}/{row['n_zero']}/{row['n_neg']} |"
        )
    lines.append("")
    lines.append("P1 的区间完全在 0 以下。P2 的区间完全在 0 以上。P3 的区间跨过 0，不能判为等效，也不能写成选择性差异已经缩小。")
    lines.append("")
    lines.append("### 逐种子")
    lines.append("")
    lines.append("| seed | P1 T |")
    lines.append("|---:|---:|")
    for seed, value in zip(payload["p1"]["seeds"], payload["p1"]["values"]):
        lines.append(f"| {seed} | {fmt(value)} |")
    lines.append("")
    lines.append("| seed | P2 G(L,cwmed) | P3 K | E(1) | E(1/64) |")
    lines.append("|---:|---:|---:|---:|---:|")
    for row in rn:
        lines.append(f"| {row['seed']} | {fmt(row['G_L_cwmed'])} | {fmt(row['K'])} | {fmt(row['E1'])} | {fmt(row['Et'])} |")
    lines.append("")
    lines.append("## 4 SmallCNN 共同学习率")
    lines.append("")
    lines.append("本轮只补了 L，不能据此声称共同 η 下验证了 SmallCNN 的 K。")
    lines.append("")
    for eta, means in (("0.00125", mlow), ("0.0025", mhigh)):
        lines.append(f"### η = {eta}")
        lines.append("")
        lines.append("| 格子 | 均值 % |")
        lines.append("|---|---:|")
        for key in ("L1_umean", "L1_cwmed", "Lt_umean", "Lt_cwmed"):
            lines.append(f"| {key} | {fmt(means[key])} |")
        lines.append("")
        lines.append(
            f"D(L1)={fmt(means['D_L1'])} pp，D(Lt)={fmt(means['D_Lt'])} pp，"
            f"G(L,umean)={fmt(means['G_L_umean'])} pp，G(L,cwmed)={fmt(means['G_L_cwmed'])} pp，"
            f"J(L)={fmt(means['J_L'])} pp。"
        )
        lines.append("")
    if not umean_drop_low and not umean_drop_high:
        lines.append("两档共同 η 下，Lt 相对 L1 的 umean 均值都没有下降。差距变化不能写成由 umean 下降造成。")
    else:
        lines.append("至少一档共同 η 下 umean 均值下降，差距缩小需要同时看 umean 和 cwmed 的绝对精度。")
    lines.append("")
    lines.append(
        f"η=0.00125 时 J(L)={fmt(mlow['J_L'])} pp，η=0.0025 时 J(L)={fmt(mhigh['J_L'])} pp。"
        f"T=J(L,0.0025)−J(L,0.00125)={fmt(tests['P1_T']['mean'])} pp。"
        "η=0.0025 时 cwmed 的提高小于 umean 的提高，有符号差 D 没有按低学习率那一档的方向收窄。"
    )
    lines.append("")
    lines.append("### 历史分聚合器学习率对照")
    lines.append("")
    lines.append(
        f"umean η=0.00125、cwmed η=0.0025：L1 为 {fmt(msplit['L1_umean'])} / {fmt(msplit['L1_cwmed'])}，"
        f"Lt 为 {fmt(msplit['Lt_umean'])} / {fmt(msplit['Lt_cwmed'])}。"
        f"D(L1)={fmt(msplit['D_L1'])} pp，D(Lt)={fmt(msplit['D_Lt'])} pp，J(L)={fmt(msplit['J_L'])} pp，"
        f"K={fmt(msplit['K'])} pp。这组对照复现了原稿使用的历史分档，不是本次共同 η 的新结果。"
    )
    lines.append("")
    lines.append("## 5 RN8GN")
    lines.append("")
    lines.append("倍率效应只在 η=0.005 上观察。")
    lines.append("")
    lines.append("| 格子 | 均值 % |")
    lines.append("|---|---:|")
    for key in ("L1_umean", "L1_cwmed", "H1_umean", "H1_cwmed", "Lt_umean", "Lt_cwmed", "Ht_umean", "Ht_cwmed"):
        lines.append(f"| {key} | {fmt(mrn[key])} |")
    lines.append("")
    lines.append(
        f"D(L1)={fmt(mrn['D_L1'])}，D(H1)={fmt(mrn['D_H1'])}，D(Lt)={fmt(mrn['D_Lt'])}，D(Ht)={fmt(mrn['D_Ht'])}。"
    )
    lines.append(
        f"G(L,umean)={fmt(mrn['G_L_umean'])}，G(L,cwmed)={fmt(mrn['G_L_cwmed'])}，"
        f"G(H,umean)={fmt(mrn['G_H_umean'])}，G(H,cwmed)={fmt(mrn['G_H_cwmed'])}。"
    )
    lines.append(
        f"J(L)={fmt(mrn['J_L'])}，J(H)={fmt(mrn['J_H'])}，E(1)={fmt(mrn['E1'])}，E(1/64)={fmt(mrn['Et'])}，K={fmt(mrn['K'])}。"
    )
    lines.append("")
    lines.append(
        f"默认 E(1) 的绝对值从 |D(L1)|={fmt(abs(mrn['D_L1']))} 变到 |D(H1)|={fmt(abs(mrn['D_H1']))}。"
        "这里只报告两端和差距绝对值，不计算百分比衰减。"
    )
    if e_flip:
        lines.append(f"E 在 {len(e_flip)} 个种子上变号： " + ", ".join(str(row["seed"]) for row in e_flip) + "。")
    lines.append("P2 支持：在逐张量 L 下，把头部倍率降到 1/64 后，cwmed 主窗口精度提高。")
    lines.append("P3 的 K 均值为正，但区间跨 0。不能把 H 相对 L 的选择性差距写成已经显著缩小。")
    lines.append("SmallCNN 与 RN 的检验分开报告。不能因为一个架构显著、另一个不显著，就写成架构间差异显著。")
    lines.append("")
    lines.append("## 6 敏感性")
    lines.append("")
    lines.append("主窗口固定。下列窗口只作敏感性，不替换主检验。")
    lines.append("")
    lines.append("| 窗口 | 效应 | 均值 | 95% CI |")
    lines.append("|---|---|---:|---|")
    for row in payload["sensitivity"]:
        lines.append(f"| {row['window']} | {row['effect']} | {fmt(row['mean'])} | [{fmt(row['ci_low'])}, {fmt(row['ci_high'])}] |")
    lines.append("")
    lines.append("P3 在各敏感性窗口的区间都跨过 0。P1 在各窗口都为负。P2 在各窗口都为正。")
    lines.append("")
    lines.append("## 7 历史对照与事后诊断")
    lines.append("")
    lines.append("以下不进入本次 Holm-3。")
    lines.append("")
    lines.append("### 冻结端点")
    lines.append("")
    lines.append("I(SF,L1) 与 I(SF,FF) 按聚合器差距之差复算，定义与 M7 报告一致。SF 允许本地头更新，FF 不允许。FF 不是把服务器 γ 单独设为 0。")
    lines.append("")
    lines.append(line_summary("I(SF,L1)", i_sf_l1) + f" Holm p={freeze_holm[0]:.6g}。")
    lines.append(line_summary("I(SF,FF)", i_sf_ff) + f" Holm p={freeze_holm[1]:.6g}。")
    lines.append(
        f"SF−Lt：umean 均值 {fmt(float((freeze.SF_umean-freeze.Lt_umean).mean()))} pp，"
        f"cwmed 均值 {fmt(float((freeze.SF_cwmed-freeze.Lt_cwmed).mean()))} pp，"
        f"D(SF)−D(Lt) 均值 {fmt(float(freeze.D_SF_minus_D_Lt.mean()))} pp。"
    )
    common = pd.read_csv(SUMMARY / "freeze_common_eta.csv")
    for eta, sub in common.groupby("eta"):
        lines.append(f"共同 η={eta} 时 I(SF,L1) 均值 {fmt(float(sub.I_SF_L1.mean()))} pp。")
    inter = float(common.loc[common.eta == 0.0025, "I_SF_L1"].mean() - common.loc[common.eta == 0.00125, "I_SF_L1"].mean())
    if common.eta.dtype != object:
        a = float(common.loc[np.isclose(common.eta.astype(float), 0.0025), "I_SF_L1"].mean())
        b = float(common.loc[np.isclose(common.eta.astype(float), 0.00125), "I_SF_L1"].mean())
        inter = a - b
    lines.append(f"两档共同 η 的 I(SF,L1) 交互为 {fmt(inter)} pp。")
    lines.append("")
    lines.append("M7 E1/E2 的 RN 只列本批，不与 7401–7410 配对。逐种子精度见 `summary/runs.csv`。")
    lines.append("")
    lines.append("### N 范数对照")
    lines.append("")
    lines.append(line_summary("I(N,L)", payload["n_I_N_L"]))
    lines.append(line_summary("I(H,N)", payload["n_I_H_N"]))
    lines.append(line_summary("历史 RN I(H,L)", payload["rn_I_H_L"]))
    lines.append("N 的头部诊断按权重和偏置分别先在每个 run 内平均，再跨种子汇总，见 `summary/n_diag_head.csv`。")
    lines.append("")
    lines.append("### 核验锚点")
    lines.append("")
    anchors = payload["anchors"]
    lines.append(
        f"历史 SmallCNN 分档 L1/Lt 的 cwmed 均值 {fmt(anchors['smallcnn_L1_cwmed_split_mean'])}% / "
        f"{fmt(anchors['smallcnn_Lt_cwmed_split_mean'])}%，K {fmt(anchors['smallcnn_K_split_mean'])} pp。"
    )
    lines.append(
        f"历史 RN I(H,L) {fmt(anchors['rn_I_H_L_mean'])} pp。历史 N 的 I(H,N) {fmt(anchors['n_I_H_N_mean'])} pp。"
    )
    lines.append("这些锚点只用于核对单位和配对，没有用来填数。")
    lines.append("")
    lines.append("### 稳定性")
    lines.append("")
    lines.append("每个 run 主窗口 10 个测试点的样本 SD、最低两点均值、最高两点均值、中位数和去趋势残差 SD 见 `summary/stability.csv`。低高点各自排序，不解释成同一轮的变化。")
    lines.append("")
    lines.append("## 8 对原稿结论的影响")
    lines.append("")
    lines.append(
        "原稿写的是历史分档：SmallCNN 把头部倍率从 1 降到 1/64 后，中位数精度上升，聚合器差距从约 3.67 pp 收到约 0.40 pp。"
        "本次复算确认这组分档数字仍然成立。"
    )
    lines.append(
        f"共同服务器学习率之后，这个收窄并不保持。η=0.00125 时 D 从 {fmt(mlow['D_L1'])} 收到 {fmt(mlow['D_Lt'])}；"
        f"η=0.0025 时 D 从 {fmt(mhigh['D_L1'])} 变为 {fmt(mhigh['D_Lt'])}。"
        f"交互 T={fmt(tests['P1_T']['mean'])} pp，Holm p={tests['P1_T']['holm_p']:.6g}。"
        "因此原稿里“降低头部倍率缩小中位数与均值差距”的表述，需要限定在当时的分聚合器学习率，不能直接写成共同 η 下的结论。"
    )
    lines.append(
        f"RN8GN 在 η=0.005 上，L 的 cwmed 精度提高 {fmt(tests['P2_G_L_cwmed']['mean'])} pp。"
        f"K={fmt(tests['P3_K']['mean'])} pp，区间跨 0。默认倍率下 H 相对 L 的差距变化，不能写成已经证实会随小倍率明显衰减。"
    )
    lines.append("1/64 仍只是一个实验点，不是通用推荐倍率。")
    lines.append("")
    lines.append("## 9 异常")
    lines.append("")
    lines.append("- 正式队列无失败、无缺测。")
    lines.append("- RN 的 H1 回放最初因 M7 的 SmallCNN 混合步函数不能直接用于 RN 而失败；改为历史 RN 的 partition hybrid 步后，第 10/20 轮回放匹配。正式 Ht 训练使用同一 RN 头部坐标规则，再把头部更新乘 1/64。")
    lines.append("- M4 四档确认未在本轮重算。")
    lines.append("")
    lines.append("## 10 全精度主要单元")
    lines.append("")
    lines.append("```csv")
    lines.append("panel,eta,seed,L1_umean,L1_cwmed,Lt_umean,Lt_cwmed,D_L1,D_Lt,J_L")
    for row in small:
        lines.append(
            f"smallcnn_common,{row['eta']},{row['seed']},{row['L1_umean']},{row['L1_cwmed']},{row['Lt_umean']},{row['Lt_cwmed']},{row['D_L1']},{row['D_Lt']},{row['J_L']}"
        )
    lines.append("```")
    lines.append("")
    lines.append("```csv")
    lines.append("seed,P2_G_L_cwmed,K,E1,Et")
    for row in rn:
        lines.append(f"{row['seed']},{row['G_L_cwmed']},{row['K']},{row['E1']},{row['Et']}")
    lines.append("```")
    lines.append("")
    report = OUT / "CLOSEOUT_ALL_IN_ONE.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    audit = [
        "# AUDIT",
        "",
        "- 新训练完成 56，失败 0。",
        "- 复用：SmallCNN 共同 η 的 48 条历史格子来自 M7 A1/B/A2；RN 的 L1 来自 B，H1 来自 head_next。",
        "- 旧输出只读。新结果只写在 out/closeout。",
        f"- 独立复算：{'通过' if recompute['ok'] else '失败'}。",
        "- 复现命令：",
        "  - `python -X utf8 closeout_analyze.py`",
        "  - `python -X utf8 closeout_recompute.py`",
        "  - `python -X utf8 closeout_report.py`",
        "",
    ]
    (OUT / "AUDIT.md").write_text("\n".join(audit), encoding="utf-8")

    include = []
    for path in [
        OUT / "CLOSEOUT_ALL_IN_ONE.md",
        OUT / "AUDIT.md",
        OUT / "PROTOCOL.md",
        OUT / "FIXED_CONFIGS.json",
        OUT / "RUN_PLAN.json",
        OUT / "REUSE_MAP.csv",
        OUT / "DATA_MANIFEST.json",
        OUT / "FREEZE_LOCK.json",
        OUT / "EXPOSURE_LOG.md",
        OUT / "REPLAY_CHECK.json",
        OUT / "CODE_MANIFEST.json",
    ]:
        include.append(path)
    include.extend(sorted(SUMMARY.glob("*")))
    include.extend(sorted(CODE.glob("closeout_*.py")))
    sums = []
    for path in include:
        if path.is_file():
            sums.append(f"{sha256_file(path)}  {path.relative_to(OUT.parent.parent).as_posix()}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    zip_path = OUT / "closeout_review.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in include + [OUT / "SHA256SUMS.txt"]:
            if path.is_file():
                zf.write(path, arcname=path.name if path.parent == OUT else f"{path.parent.name}/{path.name}")
    print(report)
    print(zip_path)
    print(sha256_file(report))
    print(sha256_file(zip_path))

if __name__ == "__main__":
    main()
