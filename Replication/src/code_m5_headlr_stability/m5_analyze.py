import json
import zipfile
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

import m5_run as runner
from m5_keys import (
    AGGS,
    ALL_GAMMAS,
    FLAT_PP,
    METHODS,
    NEW_GAMMAS,
    OLD_GAMMAS,
    PRIMARY,
    PROBE_SPANS,
    SCREEN_PP,
    SEEDS,
    TAIL_COUNT,
    TIE_PP,
    WINDOWS,
    dev_run_id,
    edges,
    gamma_decimal,
)

OUT = runner.OUT
M4 = runner.M4
SUMMARY = OUT / "summary"
TEMP = Path(__file__).resolve().parent

def _sample_sd(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        return None
    return float(array.std(ddof=1))

def _percentile95(values):
    array = np.asarray(values, dtype=np.float64)
    try:
        return float(np.percentile(array, 95, method="linear"))
    except TypeError:
        return float(np.percentile(array, 95, interpolation="linear"))

def _detrend_sd(rounds, values):
    x = np.asarray(rounds, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    design = np.column_stack([np.ones(x.size), x])
    coef, *_rest = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    return float(resid.std(ddof=1))

def _tails(values, count):
    ordered = sorted(float(v) for v in values)
    low = sum(ordered[:count]) / count
    high = sum(ordered[-count:]) / count
    return low, high, ordered[0], ordered[-1]

def _mean(values):
    vals = [float(v) for v in values]
    return sum(vals) / float(len(vals))

def _window_pct(by_round, rounds):
    props = []
    for rnd in rounds:
        value = by_round[int(rnd)]["val_acc"]
        if value is None or (isinstance(value, float) and value != value):
            raise RuntimeError(f"missing validation at {rnd}")
        props.append(float(value))
    return _mean(props) * 100.0, [item * 100.0 for item in props]

def _load_metrics(path):
    frame = pd.read_parquet(path / "metrics.parquet")
    by_round = {}
    for row in frame.to_dict("records"):
        by_round[int(row["round"])] = {
            "probe_loss": float(row["probe_loss"]),
            "val_acc": None if pd.isna(row["val_acc"]) else float(row["val_acc"]),
            "val_loss": None if pd.isna(row["val_loss"]) else float(row["val_loss"]),
        }
    return by_round

def _stream_ok(path, seed):
    manifest = json.loads((OUT / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    rows = runner._json_rows(path / "clients.jsonl")
    if rows is None:
        return False
    digest = runner._stream_digest(runner._client_key(rows))
    return digest == manifest["client_stream_sha256"][str(int(seed))]

def _load_runs():
    runs = []
    for gamma in ALL_GAMMAS:
        for method in METHODS:
            for agg in AGGS:
                for seed in SEEDS:
                    run_id = dev_run_id(method, agg, gamma, seed)
                    path = (OUT / "dev" / run_id) if gamma in NEW_GAMMAS else (M4 / "dev" / run_id)
                    healthy = (path / "DONE").exists() and (path / "metrics.parquet").exists()
                    reason = ""
                    by_round = None
                    score = None
                    if healthy:
                        try:
                            by_round = _load_metrics(path)
                            score, _pcts = _window_pct(by_round, PRIMARY)
                            json_rows = runner._json_rows(path / "metrics.jsonl")
                            if json_rows is not None:
                                json_by = {int(row["round"]): row for row in json_rows}
                                json_score, _rest = _window_pct(json_by, PRIMARY)
                                if abs(json_score - score) > 1e-6:
                                    healthy = False
                                    reason = "jsonl and parquet validation scores disagree"
                            if healthy and not _stream_ok(path, seed):
                                healthy = False
                                reason = "client stream does not match the seed fingerprint"
                        except (OSError, RuntimeError, KeyError, ValueError) as exc:
                            healthy = False
                            reason = str(exc)
                    else:
                        reason = "missing DONE or metrics"
                    runs.append({
                        "run_id": run_id,
                        "path": str(path),
                        "source": "m5" if gamma in NEW_GAMMAS else "m4",
                        "method": method,
                        "agg": agg,
                        "gamma": gamma,
                        "full_seed": int(seed),
                        "healthy": bool(healthy),
                        "reason": reason,
                        "score_pct": score,
                        "metrics": by_round,
                    })
    return runs

def _select(scores, allowed):
    valid = []
    invalid = []
    for gamma in allowed:
        pair = [scores.get((gamma, seed)) for seed in SEEDS]
        if any(item is None for item in pair):
            invalid.append(gamma)
            continue
        valid.append((gamma, 0.5 * (pair[0] + pair[1]), pair[0], pair[1]))
    status = "selected"
    if "1.00" not in {item[0] for item in valid} or len(valid) < 2:
        status = "blocked"
        chosen = None
    else:
        best = max(item[1] for item in valid)
        tied = [item for item in valid if abs(item[1] - best) <= TIE_PP]
        tied.sort(key=lambda item: (abs(gamma_decimal(item[0]) - Decimal("1")), gamma_decimal(item[0])))
        chosen = tied[0][0]
    ordered = sorted(allowed, key=gamma_decimal)
    adjacent = []
    lookup = {item[0]: item[1] for item in valid}
    for left, right in zip(ordered, ordered[1:]):
        if left in lookup and right in lookup:
            adjacent.append({"left": left, "right": right, "delta_pp": lookup[right] - lookup[left]})
    margin = None
    if chosen is not None:
        others = [item[1] for item in valid if item[0] != chosen]
        if others:
            margin = next(item[1] for item in valid if item[0] == chosen) - max(others)
    rankings = {}
    for seed in SEEDS:
        ranked = [item for item in valid]
        ranked.sort(key=lambda item: (-item[2 if seed == 7001 else 3], abs(gamma_decimal(item[0]) - Decimal("1")), gamma_decimal(item[0])))
        rankings[str(seed)] = [item[0] for item in ranked]
    peak = None if not valid else max(item[1] for item in valid)
    flat = [] if peak is None else [item[0] for item in valid if peak - item[1] <= FLAT_PP]
    return {
        "status": status,
        "selected_gamma": chosen,
        "boundary": bool(chosen is not None and chosen in edges(tuple(item[0] for item in valid))),
        "valid": [item[0] for item in valid],
        "invalid": invalid,
        "margin_pp": margin,
        "adjacent": adjacent,
        "rankings": rankings,
        "flat_within_0.25pp": flat,
        "scores": [
            {"gamma": item[0], "mean_pct": item[1], "s7001": item[2], "s7002": item[3]}
            for item in valid
        ],
    }

def _cell_scores(runs, gammas):
    cells = {}
    for method in METHODS:
        for agg in AGGS:
            scores = {}
            for run in runs:
                if run["method"] == method and run["agg"] == agg and run["gamma"] in gammas:
                    scores[(run["gamma"], run["full_seed"])] = run["score_pct"] if run["healthy"] else None
            cells[f"{method}_{agg}"] = _select(scores, gammas)
    return cells

def _common(cells):
    sets = [set(cell["valid"]) for cell in cells.values()]
    if not sets:
        return []
    shared = set.intersection(*sets)
    return sorted(shared, key=gamma_decimal)

def _score_of(runs, method, agg, gamma, seed):
    for run in runs:
        if run["method"] == method and run["agg"] == agg and run["gamma"] == gamma and run["full_seed"] == seed and run["healthy"]:
            return run["score_pct"]
    return None

def _effects(runs, chosen):
    rows = []
    for seed in SEEDS:
        values = {}
        ok = True
        for method in METHODS:
            for agg in AGGS:
                gamma = chosen[f"{method}_{agg}"]["selected_gamma"]
                score = None if gamma is None else _score_of(runs, method, agg, gamma, seed)
                values[(method, agg)] = score
                ok = ok and score is not None
        if not ok:
            rows.append({"seed": seed, "ok": False})
            continue
        h_cw = values[("H", "cwmed")]
        l_cw = values[("L", "cwmed")]
        h_u = values[("H", "umean")]
        l_u = values[("L", "umean")]
        rows.append({
            "seed": seed,
            "ok": True,
            "cwmed_H_minus_L": h_cw - l_cw,
            "umean_H_minus_L": h_u - l_u,
            "E": (h_cw - h_u) - (l_cw - l_u),
            "gammas": {key: cell["selected_gamma"] for key, cell in chosen.items()},
        })
    return rows

def _fixed_effects(runs):
    rows = []
    for gamma in ALL_GAMMAS:
        for seed in SEEDS:
            values = {}
            ok = True
            for method in METHODS:
                for agg in AGGS:
                    score = _score_of(runs, method, agg, gamma, seed)
                    values[(method, agg)] = score
                    ok = ok and score is not None
            if not ok:
                continue
            h_cw = values[("H", "cwmed")]
            l_cw = values[("L", "cwmed")]
            h_u = values[("H", "umean")]
            l_u = values[("L", "umean")]
            rows.append({
                "gamma": gamma,
                "seed": seed,
                "cwmed_H_minus_L": h_cw - l_cw,
                "umean_H_minus_L": h_u - l_u,
                "E": (h_cw - h_u) - (l_cw - l_u),
            })
    return rows

def _window_record(run, name, rounds):
    by_round = run["metrics"]
    _score, pcts = _window_pct(by_round, rounds)
    low, high, lone, hone = _tails(pcts, TAIL_COUNT[name])
    losses = [float(by_round[int(rnd)]["val_loss"]) for rnd in rounds]
    start, stop = PROBE_SPANS[name]
    probes = [float(by_round[rnd]["probe_loss"]) for rnd in range(start - 1, stop + 1)]
    diffs = [probes[i] - probes[i - 1] for i in range(1, len(probes))]
    return {
        "accuracy_mean_pct": _mean(pcts),
        "accuracy_sd_pp": _sample_sd(pcts),
        "adjacent_mean_abs_pp": _mean([abs(pcts[i] - pcts[i - 1]) for i in range(1, len(pcts))]),
        "low_pct": low,
        "high_pct": high,
        "min_pct": lone,
        "max_pct": hone,
        "detrend_sd_pp": _detrend_sd(rounds, pcts),
        "val_loss_mean": _mean(losses),
        "acc_round_500": None if name != "primary" else float(by_round[500]["val_acc"]) * 100.0,
        "probe_mean_abs_diff": _mean([abs(v) for v in diffs]),
        "probe_signed_p95": _percentile95(diffs),
        "probe_signed_sd": _sample_sd(diffs),
        "pcts": pcts,
    }

def _diag_means(path, rounds):
    diag_path = path / "update_diag.parquet"
    if not diag_path.exists():
        return None
    frame = pd.read_parquet(diag_path)
    chosen = frame[frame["round"].isin(list(rounds))]
    if chosen.empty:
        return None
    return {
        "norm_head_w": float(chosen["norm_head_w"].mean()),
        "norm_head_b": float(chosen["norm_head_b"].mean()),
        "norm_nonhead": float(chosen["norm_nonhead"].mean()),
    }

def _compare(left, right):
    return {
        "low_lift_pp": left["low_pct"] - right["low_pct"],
        "high_lift_pp": left["high_pct"] - right["high_pct"],
        "low_minus_high_pp": (left["low_pct"] - right["low_pct"]) - (left["high_pct"] - right["high_pct"]),
        "volatility_change_pp": left["accuracy_sd_pp"] - right["accuracy_sd_pp"],
        "paired_mean_pp": left["accuracy_mean_pct"] - right["accuracy_mean_pct"],
    }

def _labels(runs):
    import os
    os.environ["HEAD_FORBID_TEST"] = "1"
    import pv_lib as pv

    base = pv.load_base(include_test=False)
    val_idx = np.load(runner.PREVIEW / "splits" / "val_idx.npy").astype(np.int64)
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    y_pool = np.asarray(base["y_numpy"])[np.flatnonzero(pool)]
    manifest = json.loads((OUT / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    counts_rows = []
    round_rows = []
    response_rows = []
    ref = {}
    client_of = {}
    for seed in SEEDS:
        blob = np.load(manifest["partitions"][str(seed)]["path"])
        clients = [np.asarray(blob[f"c{i}"], dtype=np.int64) for i in range(100)]
        client_of[seed] = clients
        props = np.zeros((100, 10), dtype=np.float64)
        for cid, idx in enumerate(clients):
            labels = y_pool[idx]
            counts = np.bincount(labels, minlength=10)
            if int(counts.sum()) != int(idx.shape[0]):
                raise RuntimeError(f"seed {seed} client {cid} counts do not sum to n_i")
            props[cid] = counts / float(idx.shape[0])
            for label, count in enumerate(counts.tolist()):
                counts_rows.append({
                    "seed": seed, "client_id": cid, "label": label,
                    "count": int(count), "n_i": int(idx.shape[0]),
                })
        ref[seed] = props.mean(axis=0)
    reference_run = {}
    for seed in SEEDS:
        match = next(run for run in runs if run["full_seed"] == seed and run["healthy"])
        rows = runner._json_rows(Path(match["path"]) / "clients.jsonl")
        by_round = {}
        for row in rows:
            by_round.setdefault(int(row["round"]), []).append(int(row["client_id"]))
        reference_run[seed] = by_round
        for rnd in range(1, 501):
            ids = by_round[rnd]
            proportions = np.zeros(10, dtype=np.float64)
            present = np.zeros(10, dtype=np.int64)
            for cid in ids:
                labels = y_pool[client_of[seed][cid]]
                counts = np.bincount(labels, minlength=10).astype(np.float64)
                proportions += counts / float(counts.sum())
                present += (counts > 0).astype(np.int64)
            proportions /= float(len(ids))
            tv = 0.5 * float(np.abs(proportions - ref[seed]).sum())
            record = {
                "seed": seed,
                "round": rnd,
                "tv": tv,
                "missing_classes": int(np.sum(present == 0)),
                "classes_in_fewer_than_5": int(np.sum(present < 5)),
                "classes_in_exactly_5": int(np.sum(present == 5)),
            }
            for label in range(10):
                record[f"p{label}"] = float(proportions[label])
                record[f"clients_with_{label}"] = int(present[label])
            round_rows.append(record)
    round_frame = pd.DataFrame(round_rows)
    for run in runs:
        if not run["healthy"]:
            continue
        seed = run["full_seed"]
        sub = round_frame[round_frame["seed"] == seed]
        late = sub[(sub["round"] >= 401) & (sub["round"] <= 500)].sort_values(["tv", "round"], ascending=[False, True])
        early = sub[(sub["round"] >= 401) & (sub["round"] <= 500)].sort_values(["tv", "round"], ascending=[True, True])
        metrics = run["metrics"]
        deltas = {rnd: metrics[rnd]["probe_loss"] - metrics[rnd - 1]["probe_loss"] for rnd in range(401, 501)}
        tv = sub[(sub["round"] >= 401) & (sub["round"] <= 500)].sort_values("round")
        tv_vals = tv["tv"].to_numpy(dtype=np.float64)
        d_vals = np.asarray([deltas[int(rnd)] for rnd in tv["round"].tolist()], dtype=np.float64)
        if np.unique(tv_vals).size < 2 or np.unique(d_vals).size < 2:
            spearman = None
        else:
            from scipy.stats import spearmanr
            result = spearmanr(tv_vals, d_vals)
            raw = getattr(result, "statistic", result.correlation)
            spearman = None if raw != raw else float(raw)
        top = [deltas[int(rnd)] for rnd in late["round"].head(20).tolist()]
        bot = [deltas[int(rnd)] for rnd in early["round"].head(20).tolist()]
        response_rows.append({
            "seed": seed,
            "method": run["method"],
            "agg": run["agg"],
            "gamma": run["gamma"],
            "spearman_tv_dloss": spearman,
            "top20_tv_mean_dloss": _mean(top),
            "bottom20_tv_mean_dloss": _mean(bot),
            "top_minus_bottom": _mean(top) - _mean(bot),
        })
    return counts_rows, round_rows, response_rows

def _paired_loss(runs):
    rows = []
    healthy = {(run["method"], run["agg"], run["gamma"], run["full_seed"]): run for run in runs if run["healthy"]}
    for seed in SEEDS:
        for agg in AGGS:
            for method in METHODS:
                base = healthy.get((method, agg, "1.00", seed))
                if base is None:
                    continue
                for gamma in ALL_GAMMAS:
                    if gamma == "1.00":
                        continue
                    other = healthy.get((method, agg, gamma, seed))
                    if other is None:
                        continue
                    diffs = [
                        (other["metrics"][rnd]["probe_loss"] - other["metrics"][rnd - 1]["probe_loss"])
                        - (base["metrics"][rnd]["probe_loss"] - base["metrics"][rnd - 1]["probe_loss"])
                        for rnd in range(401, 501)
                    ]
                    rows.append({
                        "seed": seed, "agg": agg, "contrast": f"{method}_{gamma}_minus_{method}_1.00",
                        "mean_paired_dloss": _mean(diffs),
                    })
            for gamma in ALL_GAMMAS:
                left = healthy.get(("H", agg, gamma, seed))
                right = healthy.get(("L", agg, gamma, seed))
                if left is None or right is None:
                    continue
                diffs = [
                    (left["metrics"][rnd]["probe_loss"] - left["metrics"][rnd - 1]["probe_loss"])
                    - (right["metrics"][rnd]["probe_loss"] - right["metrics"][rnd - 1]["probe_loss"])
                    for rnd in range(401, 501)
                ]
                rows.append({
                    "seed": seed, "agg": agg, "contrast": f"H_minus_L_{gamma}",
                    "mean_paired_dloss": _mean(diffs),
                })
    return rows

def _plots(runs, full_cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    xs = [float(gamma_decimal(key)) for key in ALL_GAMMAS]
    labels = list(ALL_GAMMAS)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for method in METHODS:
        for agg in AGGS:
            means = []
            for gamma in ALL_GAMMAS:
                vals = [run["score_pct"] for run in runs if run["healthy"] and run["method"] == method and run["agg"] == agg and run["gamma"] == gamma]
                means.append(sum(vals) / len(vals) if vals else np.nan)
            ax.plot(xs, means, marker="o", label=f"{method}/{agg}")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("γ")
    ax.set_ylabel("验证准确率（%）")
    ax.set_title("两个开发种子的验证窗口均值")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SUMMARY / "val_vs_gamma.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for axis, field, title in ((axes[0], "low_pct", "低端 20%"), (axes[1], "high_pct", "高端 20%")):
        for method in METHODS:
            for agg in AGGS:
                ys = []
                for gamma in ALL_GAMMAS:
                    vals = []
                    for run in runs:
                        if run["healthy"] and run["method"] == method and run["agg"] == agg and run["gamma"] == gamma:
                            vals.append(run["windows"]["primary"][field])
                    ys.append(sum(vals) / len(vals) if vals else np.nan)
                axis.plot(xs, ys, marker="o", label=f"{method}/{agg}")
        axis.set_xscale("log")
        axis.set_xticks(xs)
        axis.set_xticklabels(labels, rotation=45)
        axis.set_title(title)
        axis.set_xlabel("γ")
        axis.set_ylabel("准确率（%）")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SUMMARY / "tails_vs_gamma.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    markers = {"L": "o", "H": "s"}
    colors = {"umean": "#1f77b4", "cwmed": "#d62728"}
    for run in runs:
        if not run["healthy"]:
            continue
        window = run["windows"]["primary"]
        ax.scatter(
            window["accuracy_sd_pp"], window["accuracy_mean_pct"],
            marker=markers[run["method"]], c=colors[run["agg"]], s=28,
        )
    ax.scatter([], [], marker="o", c="black", label="L")
    ax.scatter([], [], marker="s", c="black", label="H")
    ax.scatter([], [], marker="o", c=colors["umean"], label="umean")
    ax.scatter([], [], marker="o", c=colors["cwmed"], label="cwmed")
    ax.set_xlabel("主窗口准确率样本标准差（pp）")
    ax.set_ylabel("主窗口平均准确率（%）")
    ax.set_title("准确率与波动")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SUMMARY / "acc_vs_volatility.png", dpi=140)
    plt.close(fig)
    _ = full_cells

def _fmt(value):
    if value is None:
        return "NA"
    return f"{float(value):.10f}"

def _write_md(payload, paths):
    selected = payload["common_cells"]
    effects = payload["effect_rows"]
    lines = [
        "# M5 分类头步幅曲线与训练稳定性",
        "",
        f"生成时间：{runner.now()}",
        "",
        "## 结论",
        "",
        payload["conclusion"],
        "",
        f"- 新任务计划 32，健康 {payload['new_healthy']}，数值停止 {payload['new_stop']}，失败或未完成 {payload['new_missing']}。",
        f"- 旧 M4 开发任务只读核验健康 {payload['old_healthy']} / 32。",
        f"- 四个单元在共同有效网格上的选择：{payload['selection_sentence']}",
        f"- 是否触边：{payload['boundary_sentence']}",
        f"- 两个种子是否同向：{payload['direction_sentence']}",
        "- 下一步：本轮汇总后停止。不追加更低倍率、新种子、confirm、攻击或 1000 轮。",
        "",
        "## 队列与异常",
        "",
        payload["anomaly_text"],
        "",
        "新运行在全部健康时应当有 16032 行指标、160000 行客户端记录和 1600 行更新诊断。"
        f" 实际新运行合计为 {payload['new_metric_rows']}、{payload['new_client_rows']}、{payload['new_diag_rows']}。",
        "",
        "## 选参",
        "",
        "分数是验证轮次 410 到 500、每 10 轮一点的准确率比例，先平均再乘 100。两个种子等权。差不超过 1e-6 个百分点时，先选离 1 更近的档，再选较小档。",
        "",
    ]
    for grid_name, cells in (("旧四档", payload["old_cells"]), ("完整八档", payload["full_cells"]), ("共同有效网格", payload["common_cells"])):
        lines.append(f"### {grid_name}")
        lines.append("")
        lines.append("| 单元 | 状态 | 选中 | 触边 | 次优差 pp | 平坦档 |")
        lines.append("|---|---|---|---|---:|---|")
        detail = []
        for key, cell in cells.items():
            lines.append(
                f"| {key} | {cell['status']} | {cell['selected_gamma']} | {cell['boundary']} | {_fmt(cell['margin_pp'])} | {', '.join(cell['flat_within_0.25pp'])} |"
            )
            adjacent = "；".join(
                f"{item['left']} 到 {item['right']} 为 {_fmt(item['delta_pp'])} pp" for item in cell["adjacent"]
            )
            detail.append(
                f"- {key}：7001 排序 {', '.join(cell['rankings'].get('7001', []))}；"
                f"7002 排序 {', '.join(cell['rankings'].get('7002', []))}。"
                f"相邻档差：{adjacent if adjacent else 'NA'}。"
            )
        lines.append("")
        lines.extend(detail)
        lines.append("")
    lines.extend(["## 八档验证分数（%）", "", "| 方法 | 聚合器 | γ | 7001 | 7002 | 均值 |", "|---|---|---|---:|---:|---:|"])
    for row in payload["grid_rows"]:
        lines.append(f"| {row['method']} | {row['agg']} | {row['gamma']} | {_fmt(row['s7001'])} | {_fmt(row['s7002'])} | {_fmt(row['mean_pct'])} |")
    lines.extend(["", "## 固定 γ 的 H−L 与差中差", "", "| γ | 种子 | cwmed 上 H−L | umean 上 H−L | E |", "|---|---:|---:|---:|---:|"])
    for row in payload["fixed_rows"]:
        lines.append(f"| {row['gamma']} | {row['seed']} | {_fmt(row['cwmed_H_minus_L'])} | {_fmt(row['umean_H_minus_L'])} | {_fmt(row['E'])} |")
    lines.extend(["", "## 独立选参后的效应", ""])
    for row in effects:
        if not row["ok"]:
            lines.append(f"- 种子 {row['seed']}：选中的四格没有同时健康。")
            continue
        lines.append(
            f"- 种子 {row['seed']}：cwmed 上 H*−L* = {_fmt(row['cwmed_H_minus_L'])} pp，"
            f"E = {_fmt(row['E'])} pp。选择为 {row['gammas']}。"
        )
    lines.extend([
        "",
        f"两种子均值：cwmed 上 H*−L* = {_fmt(payload['advantage_mean'])} pp，E = {_fmt(payload['E_mean'])} pp。",
        "这些数字来自开发验证集。不与 M4 的确认测试分数相减。n=2 不是确认性检验，这里不写 p 值。",
        "",
        "## 窗口、低端、高端和探针损失",
        "",
        "低端和高端是每条曲线自己排序后的 20% 点，主窗口 2 点、310 窗口 4 点、110 窗口 8 点，不是同一轮。配对差才是同一轮相减。",
        "",
        "| 对比 | 窗口 | 种子 | 低端提升 | 高端提升 | 低端减高端 | 波动变化 | 同轮配对差 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in payload["compare_rows"]:
        lines.append(
            f"| {row['contrast']} | {row['window']} | {row['seed']} | {_fmt(row['low_lift_pp'])} | {_fmt(row['high_lift_pp'])} | {_fmt(row['low_minus_high_pp'])} | {_fmt(row['volatility_change_pp'])} | {_fmt(row['paired_mean_pp'])} |"
        )
    lines.extend(["", "## 有效更新范数", "", "同一 γ 乘在不同分母上，头部更新长度可以不同。下表是主窗口诊断轮的均值，两个种子再平均。", "", "| 方法 | 聚合器 | γ | 头部权重 | 头部偏置 | 非头部 |", "|---|---|---|---:|---:|---:|"])
    for row in payload["norm_rows"]:
        lines.append(f"| {row['method']} | {row['agg']} | {row['gamma']} | {_fmt(row['norm_head_w'])} | {_fmt(row['norm_head_b'])} | {_fmt(row['norm_nonhead'])} |")
    lines.extend([
        "",
        "## 标签结构",
        "",
        "类别比例按客户端等权，索引落在 45000 张训练池上。总变差距离 TV=0.5×sum(abs(p_t−p_ref))，p_ref 是该种子全部 100 个客户端的等权类别比例。标签缺失不解释成梯度为零。Spearman 只覆盖 401 到 500 轮，是探索性相关，不参与选参。",
        "",
        payload["label_sentence"],
        "",
        "## 旧数据复用",
        "",
    ])
    for row in payload["reuse_rows"]:
        lines.append(f"- {row['run_id']}：{row['note']}")
    lines.extend(["", "## 图", "", "- `summary/val_vs_gamma.png`", "- `summary/tails_vs_gamma.png`", "- `summary/acc_vs_volatility.png`", "", "## 附录", ""])
    for name in paths:
        text = (SUMMARY / name).read_text(encoding="utf-8")
        lines.append(f"### {name}")
        lines.append("")
        lines.append("```csv")
        lines.append(text.rstrip("\n"))
        lines.append("```")
        lines.append("")
    dest = OUT / "M5_ALL_IN_ONE.md"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest

def _conclusion(payload):
    if payload["new_healthy"] != 32 or payload["old_healthy"] != 32:
        return "新队列或旧日志没有全部健康。结果只作描述，不标成值得独立确认，也不为了补齐而改配置重跑。"
    if payload["blocked"]:
        return "共同有效网格里 γ=1 不可用，或某个单元有效档少于两档。汇总停在描述。"
    parts = [payload["judgement"]]
    if payload["lowest_best"]:
        parts.append("至少一个单元的最优点仍是共同网格的最低档，本轮不向下扩档。")
    if payload["flat"]:
        parts.append("有单元的峰值 0.25 个百分点范围内不止一个实测档，平坦范围见选参表。")
    if not payload["same_direction"]:
        parts.append("两个种子在 cwmed 绝对差或 E 上不同向。")
    parts.append(payload["stability_sentence"])
    parts.append(payload["narrow_sentence"])
    return "".join(parts)

def analyze():
    SUMMARY.mkdir(parents=True, exist_ok=True)
    runs = _load_runs()
    new_runs = [run for run in runs if run["source"] == "m5"]
    old_runs = [run for run in runs if run["source"] == "m4"]
    new_healthy = sum(run["healthy"] for run in new_runs)
    old_healthy = sum(run["healthy"] for run in old_runs)
    new_stop = 0
    new_missing = 0
    metric_rows = client_rows = diag_rows = 0
    for run in new_runs:
        path = Path(run["path"])
        if (path / "STOP").exists():
            new_stop += 1
        if not run["healthy"]:
            new_missing += 1
        if (path / "metrics.parquet").exists():
            metric_rows += len(pd.read_parquet(path / "metrics.parquet"))
        if (path / "clients.parquet").exists():
            client_rows += len(pd.read_parquet(path / "clients.parquet"))
        if (path / "update_diag.parquet").exists():
            diag_rows += len(pd.read_parquet(path / "update_diag.parquet"))
    for run in runs:
        run["windows"] = {}
        if not run["healthy"]:
            continue
        for name, rounds in WINDOWS.items():
            run["windows"][name] = _window_record(run, name, rounds)
        run["norms"] = _diag_means(Path(run["path"]), PRIMARY)

    old_cells = _cell_scores(runs, OLD_GAMMAS)
    full_cells = _cell_scores(runs, ALL_GAMMAS)
    shared = _common(full_cells)
    common_cells = _cell_scores(runs, shared) if shared else {f"{m}_{a}": _select({}, []) for m in METHODS for a in AGGS}
    blocked = any(cell["status"] != "selected" for cell in common_cells.values()) or "1.00" not in shared
    effect_rows = _effects(runs, common_cells)
    usable = [row for row in effect_rows if row["ok"]]
    advantage_mean = None if len(usable) != 2 else _mean([row["cwmed_H_minus_L"] for row in usable])
    e_mean = None if len(usable) != 2 else _mean([row["E"] for row in usable])
    boundary = any(cell["boundary"] for cell in common_cells.values())
    same_direction = False
    if len(usable) == 2:
        a = usable[0]
        b = usable[1]
        same_direction = (
            a["cwmed_H_minus_L"] * b["cwmed_H_minus_L"] > 0
            and a["E"] * b["E"] > 0
        )
    worth = (
        new_healthy == 32 and old_healthy == 32 and not blocked and len(usable) == 2
        and advantage_mean is not None and advantage_mean >= SCREEN_PP and e_mean >= SCREEN_PP
        and all(row["cwmed_H_minus_L"] > 0 and row["E"] > 0 for row in usable)
        and not boundary
    )
    if worth:
        judgement = (
            "按本轮预先写下的筛选参考，H* 在 cwmed 上的绝对优势和 E 都达到 0.5 个百分点，"
            "两个种子的两项都为正，而且最优点不在共同网格端点。这只表示值得另做独立确认，不是成功证明。"
            "本轮没有启动确认实验。"
        )
    elif blocked or new_healthy != 32 or old_healthy != 32:
        judgement = "筛选标签不适用。"
    else:
        judgement = (
            "没有同时满足绝对优势、选择性优势、两个种子同为正以及最优点不贴边。"
            "因此不标成值得独立确认。"
        )
    old_effects = _effects(runs, old_cells)
    old_usable = [row for row in old_effects if row["ok"]]
    old_adv = None if len(old_usable) != 2 else _mean([row["cwmed_H_minus_L"] for row in old_usable])
    old_e = None if len(old_usable) != 2 else _mean([row["E"] for row in old_usable])
    if advantage_mean is not None and e_mean is not None and old_adv is not None and old_e is not None:
        narrow_sentence = (
            f"相对旧四档选择，八档共同网格的 cwmed 绝对差由 {_fmt(old_adv)} 变为 {_fmt(advantage_mean)}，"
            f"E 由 {_fmt(old_e)} 变为 {_fmt(e_mean)}。"
        )
    else:
        narrow_sentence = "旧四档或共同网格的选参效应不完整，不能比较收窄幅度。"
    stability_bits = []
    compare_rows = []
    run_index = {(run["method"], run["agg"], run["gamma"], run["full_seed"]): run for run in runs if run["healthy"]}
    for method in METHODS:
        for agg in AGGS:
            chosen = common_cells[f"{method}_{agg}"]["selected_gamma"]
            for seed in SEEDS:
                for window_name in WINDOWS:
                    base = run_index.get((method, agg, "1.00", seed))
                    half = run_index.get((method, agg, "0.50", seed))
                    star = None if chosen is None else run_index.get((method, agg, chosen, seed))
                    if base is None:
                        continue
                    if half is not None:
                        comp = _compare(half["windows"][window_name], base["windows"][window_name])
                        compare_rows.append({"contrast": f"{method}_{agg}_0.50_minus_1.00", "window": window_name, "seed": seed, **comp})
                    if star is not None and chosen != "1.00":
                        comp = _compare(star["windows"][window_name], base["windows"][window_name])
                        compare_rows.append({"contrast": f"selected_{method}_{agg}_{chosen}_minus_1.00", "window": window_name, "seed": seed, **comp})
                        if window_name == "primary" and comp["low_lift_pp"] > comp["high_lift_pp"] and comp["volatility_change_pp"] < 0:
                            stability_bits.append(f"{method}/{agg}/种子{seed}")
    for agg in AGGS:
        g_h = common_cells[f"H_{agg}"]["selected_gamma"]
        g_l = common_cells[f"L_{agg}"]["selected_gamma"]
        for seed in SEEDS:
            for window_name in WINDOWS:
                left = None if g_h is None else run_index.get(("H", agg, g_h, seed))
                right = None if g_l is None else run_index.get(("L", agg, g_l, seed))
                if left is None or right is None:
                    continue
                comp = _compare(left["windows"][window_name], right["windows"][window_name])
                compare_rows.append({"contrast": f"Hstar_minus_Lstar_{agg}", "window": window_name, "seed": seed, **comp})
    stability_sentence = (
        "选定档相对 γ=1，主窗口上低端提升大于高端提升且波动下降的种子单元："
        + ("、".join(stability_bits) if stability_bits else "无")
        + "。低端是该曲线自己的低分位，不是同一批困难轮次，不能直接写成机制。"
    )
    grid_rows = []
    for method in METHODS:
        for agg in AGGS:
            for gamma in ALL_GAMMAS:
                s1 = _score_of(runs, method, agg, gamma, 7001)
                s2 = _score_of(runs, method, agg, gamma, 7002)
                grid_rows.append({
                    "method": method, "agg": agg, "gamma": gamma,
                    "s7001": s1, "s7002": s2,
                    "mean_pct": None if s1 is None or s2 is None else 0.5 * (s1 + s2),
                })
    fixed_rows = _fixed_effects(runs)
    norm_rows = []
    for method in METHODS:
        for agg in AGGS:
            for gamma in ALL_GAMMAS:
                vals = [run["norms"] for run in runs if run["healthy"] and run["norms"] and run["method"] == method and run["agg"] == agg and run["gamma"] == gamma]
                if len(vals) != 2:
                    continue
                norm_rows.append({
                    "method": method, "agg": agg, "gamma": gamma,
                    "norm_head_w": _mean([item["norm_head_w"] for item in vals]),
                    "norm_head_b": _mean([item["norm_head_b"] for item in vals]),
                    "norm_nonhead": _mean([item["norm_nonhead"] for item in vals]),
                })
    curve_rows = []
    window_rows = []
    run_rows = []
    for run in runs:
        run_rows.append({key: run[key] for key in ("run_id", "source", "method", "agg", "gamma", "full_seed", "healthy", "reason", "score_pct", "path")})
        if not run["healthy"]:
            continue
        for rnd in range(0, 501, 10):
            row = run["metrics"][rnd]
            curve_rows.append({
                "run_id": run["run_id"], "round": rnd,
                "val_acc": row["val_acc"], "val_loss": row["val_loss"],
            })
        for name in WINDOWS:
            window_rows.append({"run_id": run["run_id"], "window": name, **{k: v for k, v in run["windows"][name].items() if k != "pcts"}})
    counts_rows, round_rows, response_rows = _labels(runs)
    loss_rows = _paired_loss(runs)
    response_rows.extend(loss_rows)
    inventory = json.loads((OUT / "INVENTORY.json").read_text(encoding="utf-8"))
    reuse_rows = []
    for item in inventory["m4_runs"]:
        reuse_rows.append({
            "run_id": item["run_id"],
            "note": f"只读，验证分差 {item['tuning_absdiff_pp']:.3e} pp，诊断 {item['update_diag']}，路径 {item['path']}",
        })
    selection_sentence = "，".join(
        f"{key}={cell['selected_gamma']}" for key, cell in common_cells.items()
    )
    boundary_sentence = "共同网格上有单元贴边。" if boundary else "共同网格上四个单元都不贴边。"
    if len(usable) != 2:
        direction_sentence = "两个种子的配对效应不完整。"
    elif same_direction:
        direction_sentence = "cwmed 上的 H*−L* 与 E 在两个种子上同号且都不为零。"
    else:
        direction_sentence = "cwmed 上的 H*−L* 或 E 在两个种子上不同向，或有一项为零。"
    lowest = edges(shared)[0] if shared else None
    lowest_best = any(cell["selected_gamma"] == lowest for cell in common_cells.values())
    flat = any(len(cell["flat_within_0.25pp"]) > 1 for cell in common_cells.values())
    payload = {
        "new_healthy": int(new_healthy),
        "old_healthy": int(old_healthy),
        "new_stop": int(new_stop),
        "new_missing": int(new_missing),
        "new_metric_rows": int(metric_rows),
        "new_client_rows": int(client_rows),
        "new_diag_rows": int(diag_rows),
        "old_cells": old_cells,
        "common_cells": common_cells,
        "full_cells": full_cells,
        "shared_grid": shared,
        "blocked": bool(blocked),
        "worth": bool(worth),
        "judgement": judgement,
        "advantage_mean": advantage_mean,
        "E_mean": e_mean,
        "effect_rows": effect_rows,
        "fixed_rows": fixed_rows,
        "grid_rows": grid_rows,
        "compare_rows": compare_rows,
        "norm_rows": norm_rows,
        "reuse_rows": reuse_rows,
        "selection_sentence": selection_sentence,
        "boundary_sentence": boundary_sentence,
        "direction_sentence": direction_sentence,
        "same_direction": bool(same_direction),
        "lowest_best": bool(lowest_best),
        "flat": bool(flat),
        "stability_sentence": stability_sentence,
        "narrow_sentence": narrow_sentence,
        "boundary": bool(boundary),
        "anomaly_text": _anomaly_text(new_runs),
        "label_sentence": f"标签响应行数 {len(response_rows)}。常数序列的 Spearman 记为 NA。",
    }
    payload["conclusion"] = _conclusion(payload)
    _write_tables(run_rows, grid_rows, fixed_rows, effect_rows, window_rows, curve_rows, counts_rows, round_rows, response_rows)
    _plots(runs, full_cells)
    selection = {
        "written_at": runner.now(),
        "old_cells": old_cells,
        "full_cells": full_cells,
        "common_grid": shared,
        "common_cells": common_cells,
        "advantage_mean_pp": advantage_mean,
        "E_mean_pp": e_mean,
        "worth_independent_confirmation": worth,
        "blocked": blocked,
        "same_direction": same_direction,
        "boundary": boundary,
    }
    (SUMMARY / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    (SUMMARY / "checks.json").write_text(json.dumps({
        "new_healthy": int(new_healthy),
        "old_healthy": int(old_healthy),
        "new_metric_rows": int(metric_rows),
        "new_client_rows": int(client_rows),
        "new_diag_rows": int(diag_rows),
        "expected_if_32_healthy": {"metrics": 16032, "clients": 160000, "diag": 1600},
        "advantage_mean_pp": advantage_mean,
        "E_mean_pp": e_mean,
    }, indent=2) + "\n", encoding="utf-8")
    _check_tables(grid_rows, common_cells)
    md_path = _write_md(payload, [
        "runs.csv", "grid.csv", "paired.csv", "windows.csv", "validation_curves.csv",
        "client_label_counts.csv", "round_label_stats.csv", "label_response.csv",
    ])
    _package(md_path)
    return md_path

def _anomaly_text(new_runs):
    bad = [run for run in new_runs if not run["healthy"]]
    if not bad:
        return "32 条新任务都健康。没有把失败运行记成零分。"
    return "未纳入选参的新任务：" + "；".join(f"{run['run_id']}（{run['reason']}）" for run in bad)

def _write_tables(run_rows, grid_rows, fixed_rows, effect_rows, window_rows, curve_rows, counts_rows, round_rows, response_rows):
    def dump(name, rows):
        frame = pd.DataFrame(rows)
        frame.to_csv(SUMMARY / name, index=False, float_format="%.17g")
    dump("runs.csv", run_rows)
    dump("grid.csv", grid_rows)
    paired = list(fixed_rows)
    for row in effect_rows:
        if row["ok"]:
            paired.append({"gamma": "SELECTED", "seed": row["seed"], "cwmed_H_minus_L": row["cwmed_H_minus_L"], "umean_H_minus_L": row["umean_H_minus_L"], "E": row["E"]})
    dump("paired.csv", paired)
    dump("windows.csv", window_rows)
    dump("validation_curves.csv", curve_rows)
    dump("client_label_counts.csv", counts_rows)
    dump("round_label_stats.csv", round_rows)
    dump("label_response.csv", response_rows)

def _check_tables(grid_rows, common_cells):
    frame = pd.read_csv(SUMMARY / "grid.csv", dtype={"method": str, "agg": str, "gamma": str})
    for row in grid_rows:
        match = frame[(frame["method"] == row["method"]) & (frame["agg"] == row["agg"]) & (frame["gamma"] == row["gamma"])]
        if len(match) != 1:
            raise RuntimeError("grid csv lost a row")
        if row["mean_pct"] is None:
            continue
        if abs(float(match.iloc[0]["mean_pct"]) - float(row["mean_pct"])) > 1e-9:
            raise RuntimeError("grid csv mean does not match the computed mean")
    for key, cell in common_cells.items():
        if cell["status"] != "selected":
            continue
        method, agg = key.split("_")
        scores = frame[(frame["method"] == method) & (frame["agg"] == agg) & (frame["gamma"] == cell["selected_gamma"])]
        csv_mean = float(scores.iloc[0]["mean_pct"])
        chosen = next(item["mean_pct"] for item in cell["scores"] if item["gamma"] == cell["selected_gamma"])
        if abs(csv_mean - float(chosen)) > 1e-9:
            raise RuntimeError(f"selection mean for {key} does not match grid.csv")

def _package(md_path):
    digest = runner.sha256(md_path)
    (OUT / "M5_ALL_IN_ONE.md.sha256").write_text(f"{digest}  M5_ALL_IN_ONE.md\n", encoding="utf-8")
    manifest_lines = [f"{digest}  M5_ALL_IN_ONE.md"]
    zip_path = OUT / "m5_headlr_stability_pkg.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in runner.CODE.rglob("*"):
            if not path.is_file():
                continue
            if "data" in path.parts or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            handle.write(path, Path("code_m5_headlr_stability") / path.relative_to(runner.CODE))
        for folder in (SUMMARY,):
            for path in folder.rglob("*"):
                if path.is_file():
                    handle.write(path, Path("summary") / path.relative_to(SUMMARY))
        for name in ("M5_ALL_IN_ONE.md", "M5_ALL_IN_ONE.md.sha256", "PROTOCOL.md", "SMOKE_REPORT.md", "STATUS.md", "ETA.md", "ERRATA.md"):
            path = OUT / name
            if path.exists():
                handle.write(path, name)
    zip_digest = runner.sha256(zip_path)
    (OUT / "m5_headlr_stability_pkg.zip.sha256").write_text(f"{zip_digest}  m5_headlr_stability_pkg.zip\n", encoding="utf-8")
    for path in (OUT / "dev").rglob("*"):
        if path.is_file() and path.name != "ckpt.pt":
            manifest_lines.append(f"{runner.sha256(path)}  {path.relative_to(OUT).as_posix()}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    TEMP.mkdir(parents=True, exist_ok=True)
    for name in ("M5_ALL_IN_ONE.md", "M5_ALL_IN_ONE.md.sha256", "m5_headlr_stability_pkg.zip", "m5_headlr_stability_pkg.zip.sha256"):
        target = TEMP / name
        target.write_bytes((OUT / name).read_bytes())
