import csv
import hashlib
import json
import zipfile
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

import m6_run as runner
from m6_keys import (
    AGGS,
    CLOSE_PP,
    BENEFIT_PP,
    FLAT_PP,
    METHODS,
    POSITIVE,
    PRIMARY,
    SEEDS,
    TIE_PP,
    TINY,
    WINDOWS,
    ZERO,
)

OUT = runner.OUT
M4 = runner.M4
M5 = runner.M5
SUMMARY = OUT / "summary"
TEMP = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=8))
OLD_M5 = ("0.0625", "0.125", "0.25", "0.35")
OLD_M4 = ("0.50", "0.70", "1.00", "1.40")
TAIL_COUNT = {"primary": 2, "w310": 4, "w110": 8}
PROBE_SPANS = {"primary": (401, 500), "w310": (301, 500), "w110": (101, 500)}
HUNDRED = {
    "r10_100": tuple(range(10, 101, 10)),
    "r110_200": tuple(range(110, 201, 10)),
    "r210_300": tuple(range(210, 301, 10)),
    "r310_400": tuple(range(310, 401, 10)),
    "r410_500": tuple(range(410, 501, 10)),
}
CURVE_CSV = (
    "runs.csv", "grid.csv", "paired.csv", "windows.csv", "validation_curves.csv",
    "probe_results.csv", "probe_pairs.csv", "freeze_checks.csv", "replay_checks.csv",
    "checkpoint_index.csv",
)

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

def _sample_sd(values):
    array = np.asarray(list(values), dtype=np.float64)
    if array.size < 2:
        return None
    return float(array.std(ddof=1))

def _detrend_sd(rounds, values):
    x = np.asarray(list(rounds), dtype=np.float64)
    y = np.asarray(list(values), dtype=np.float64)
    design = np.column_stack([np.ones(x.size), x])
    coef, *_rest = np.linalg.lstsq(design, y, rcond=None)
    return float((y - design @ coef).std(ddof=1))

def _tails(values, count):
    ordered = sorted(float(v) for v in values)
    return _mean(ordered[:count]), _mean(ordered[-count:])

def _window_pct(by_round, rounds):
    props = []
    for rnd in rounds:
        value = by_round[int(rnd)]["val_acc"]
        if value is None or value != value:
            raise RuntimeError(f"missing validation at round {rnd}")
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

def _curve_dir(method, agg, gamma, seed, freeze):
    if freeze == "sf":
        return OUT / "dev" / f"dev_SF_{agg}_g0_s{seed}", "m6"
    if freeze == "ff":
        return OUT / "dev" / f"dev_FF_{agg}_g0_s{seed}", "m6"
    if gamma in TINY:
        return OUT / "dev" / f"dev_{method}_{agg}_g{gamma}_s{seed}", "m6"
    if gamma in OLD_M5:
        return M5 / "dev" / f"dev_{method}_{agg}_g{gamma}_s{seed}", "m5"
    if gamma in OLD_M4:
        return M4 / "dev" / f"dev_{method}_{agg}_g{gamma}_s{seed}", "m4"
    raise RuntimeError(gamma)

def _specs():
    rows = []
    for gamma in POSITIVE:
        for method in METHODS:
            for agg in AGGS:
                for seed in SEEDS:
                    rows.append((method, agg, gamma, seed, "normal"))
    for freeze in ("sf", "ff"):
        for agg in AGGS:
            for seed in SEEDS:
                rows.append(("L", agg, ZERO, seed, freeze))
    return rows

def _window_record(by_round, name, rounds):
    score, pcts = _window_pct(by_round, rounds)
    low, high = _tails(pcts, TAIL_COUNT[name])
    losses = [float(by_round[int(rnd)]["val_loss"]) for rnd in rounds]
    start, stop = PROBE_SPANS[name]
    probes = [float(by_round[rnd]["probe_loss"]) for rnd in range(start - 1, stop + 1)]
    diffs = [abs(probes[i] - probes[i - 1]) for i in range(1, len(probes))]
    return {
        "accuracy_mean_pct": score,
        "accuracy_sd_pp": _sample_sd(pcts),
        "low_pct": low,
        "high_pct": high,
        "detrend_sd_pp": _detrend_sd(rounds, pcts),
        "val_loss_mean": _mean(losses),
        "probe_mean_abs_diff": _mean(diffs),
        "n_points": len(pcts),
    }

def collect_runs():
    runs = []
    curves = []
    for method, agg, gamma, seed, freeze in _specs():
        path, source = _curve_dir(method, agg, gamma, seed, freeze)
        healthy = (path / "DONE").exists() and (path / "metrics.parquet").exists()
        reason = "" if healthy else "missing DONE or metrics"
        by_round = _load_metrics(path) if healthy else {}
        if healthy and any(by_round.get(rnd, {}).get("val_acc") is None for rnd in range(0, 501, 10)):
            healthy = False
            reason = "a validation point is missing"
        record = {
            "method": method, "agg": agg, "gamma": gamma, "seed": int(seed),
            "freeze_mode": freeze, "source": source, "path": str(path),
            "healthy": healthy, "reason": reason,
        }
        if healthy:
            for name, rounds in {**WINDOWS, **HUNDRED}.items():
                if name in WINDOWS:
                    record[name] = _window_record(by_round, name, rounds)
                else:
                    score, _pcts = _window_pct(by_round, rounds)
                    record[name] = {"accuracy_mean_pct": score}
            record["round500_pct"] = float(by_round[500]["val_acc"]) * 100.0
            record["round500_loss"] = float(by_round[500]["val_loss"])
            for rnd, row in by_round.items():
                curves.append({
                    "method": method, "agg": agg, "gamma": gamma, "seed": int(seed),
                    "freeze_mode": freeze, "round": int(rnd),
                    "probe_loss": row["probe_loss"], "val_acc": row["val_acc"], "val_loss": row["val_loss"],
                })
        runs.append(record)
    return runs, curves

def _lookup(runs, method, agg, gamma, seed, freeze="normal"):
    for run in runs:
        if (run["method"], run["agg"], run["gamma"], run["seed"], run["freeze_mode"]) == (method, agg, gamma, int(seed), freeze):
            return run if run["healthy"] else None
    return None

def _score(runs, method, agg, gamma, seed, freeze="normal", window="primary"):
    run = _lookup(runs, method, agg, gamma, seed, freeze)
    if run is None:
        return None
    return float(run[window]["accuracy_mean_pct"])

def _select(runs):
    chosen = []
    for method in METHODS:
        for agg in AGGS:
            per_gamma = {}
            ok = True
            for gamma in POSITIVE:
                scores = [_score(runs, method, agg, gamma, seed) for seed in SEEDS]
                if any(item is None for item in scores):
                    ok = False
                    break
                per_gamma[gamma] = _mean(scores)
            if not ok:
                chosen.append({"method": method, "agg": agg, "ok": False, "reason": "a positive gamma is missing"})
                continue
            peak = max(per_gamma.values())
            tied = [gamma for gamma, score in per_gamma.items() if abs(score - peak) <= TIE_PP]
            selected = min(tied, key=lambda gamma: (abs(float(Decimal(gamma)) - 1.0), float(Decimal(gamma))))
            others = [score for gamma, score in per_gamma.items() if gamma != selected]
            sf = [_score(runs, "L", agg, ZERO, seed, "sf") for seed in SEEDS]
            sf_mean = None if any(item is None for item in sf) else _mean(sf)
            near = [gamma for gamma, score in per_gamma.items() if abs(score - per_gamma[selected]) <= FLAT_PP]
            chosen.append({
                "method": method, "agg": agg, "ok": True,
                "selected_gamma": selected,
                "selected_mean_pct": per_gamma[selected],
                "runner_up_gap_pp": per_gamma[selected] - max(others),
                "boundary": selected in (POSITIVE[0], POSITIVE[-1]),
                "edge": "low" if selected == POSITIVE[0] else ("high" if selected == POSITIVE[-1] else "interior"),
                "sf_gap_pp": None if sf_mean is None else per_gamma[selected] - sf_mean,
                "within_0.25pp": " ".join(near),
                "scores": per_gamma,
            })
    return chosen

def _gap(runs, left, right, agg, seed, window="primary"):
    left_score = _score(runs, *left[:3], seed, left[3] if len(left) == 4 else "normal", window)
    right_score = _score(runs, *right[:3], seed, right[3] if len(right) == 4 else "normal", window)
    if left_score is None or right_score is None:
        return None
    return left_score - right_score

def _pair_rows(runs):
    definitions = [
        ("L0.0625_minus_L1", ("L", "ignored", "0.0625"), ("L", "ignored", "1.00")),
        ("SF_minus_L0.0625", ("L", "ignored", ZERO, "sf"), ("L", "ignored", "0.0625")),
        ("FF_minus_SF", ("L", "ignored", ZERO, "ff"), ("L", "ignored", ZERO, "sf")),
        ("SF_minus_L1", ("L", "ignored", ZERO, "sf"), ("L", "ignored", "1.00")),
        ("L0.03125_minus_SF", ("L", "ignored", "0.03125"), ("L", "ignored", ZERO, "sf")),
        ("L0.015625_minus_SF", ("L", "ignored", "0.015625"), ("L", "ignored", ZERO, "sf")),
    ]
    rows = []
    for name, left, right in definitions:
        for agg in AGGS:
            seed_gaps = {}
            for seed in SEEDS:
                left_key = (left[0], agg, left[2]) + (() if len(left) == 3 else (left[3],))
                right_key = (right[0], agg, right[2]) + (() if len(right) == 3 else (right[3],))
                seed_gaps[seed] = _gap(runs, left_key, right_key, agg, seed)
            if any(value is None for value in seed_gaps.values()):
                continue
            for seed, value in seed_gaps.items():
                rows.append({"contrast": name, "kind": "absolute", "agg": agg, "seed": int(seed), "gap_pp": value})
            rows.append({"contrast": name, "kind": "absolute", "agg": agg, "seed": "mean", "gap_pp": _mean(seed_gaps.values())})
            selective = []
            for seed in SEEDS:
                cw = seed_gaps[seed]
                selective.append(cw)
            _ = selective
        for seed in list(SEEDS) + ["mean"]:
            cw = [row["gap_pp"] for row in rows if row["contrast"] == name and row["agg"] == "cwmed" and row["seed"] == (seed if seed == "mean" else int(seed))]
            um = [row["gap_pp"] for row in rows if row["contrast"] == name and row["agg"] == "umean" and row["seed"] == (seed if seed == "mean" else int(seed))]
            if cw and um:
                rows.append({"contrast": name, "kind": "selective", "agg": "D", "seed": seed if seed == "mean" else int(seed), "gap_pp": cw[0] - um[0]})
    for gamma in POSITIVE:
        for agg in AGGS:
            gaps = {}
            for seed in SEEDS:
                gaps[seed] = _gap(runs, ("H", agg, gamma), ("L", agg, gamma), agg, seed)
            if any(value is None for value in gaps.values()):
                continue
            for seed, value in gaps.items():
                rows.append({"contrast": f"H_minus_L_g{gamma}", "kind": "absolute", "agg": agg, "seed": int(seed), "gap_pp": value})
            rows.append({"contrast": f"H_minus_L_g{gamma}", "kind": "absolute", "agg": agg, "seed": "mean", "gap_pp": _mean(gaps.values())})
        for seed in list(SEEDS) + ["mean"]:
            cw = [row["gap_pp"] for row in rows if row["contrast"] == f"H_minus_L_g{gamma}" and row["agg"] == "cwmed" and str(row["seed"]) == str(seed)]
            um = [row["gap_pp"] for row in rows if row["contrast"] == f"H_minus_L_g{gamma}" and row["agg"] == "umean" and str(row["seed"]) == str(seed)]
            if cw and um:
                rows.append({"contrast": f"H_minus_L_g{gamma}", "kind": "selective", "agg": "D", "seed": seed if seed == "mean" else int(seed), "gap_pp": cw[0] - um[0]})
    return rows

def _find(rows, contrast, agg, seed):
    for row in rows:
        if row["contrast"] == contrast and row["agg"] == agg and str(row["seed"]) == str(seed):
            return float(row["gap_pp"])
    return None

def _screening(runs, pairs, probe_pairs):
    lines = []
    close = [_find(pairs, "SF_minus_L0.0625", "cwmed", seed) for seed in SEEDS]
    if all(value is not None and abs(value) <= CLOSE_PP for value in close):
        lines.append("在 cwmed 上，两颗种子的 SF 与 L 0.0625 都落在正负 0.25 个百分点以内，冻结和这一小步接近。")
    else:
        shown = ", ".join(f"种子 {seed} 为 {value}" for seed, value in zip(SEEDS, close))
        lines.append(f"在 cwmed 上，SF 减 L 0.0625 没有同时落在正负 0.25 个百分点以内。实际差（百分点）是 {shown}。")
    helped, hurt = [], []
    for gamma in POSITIVE:
        gaps = [_gap(runs, ("L", "cwmed", gamma), ("L", "cwmed", ZERO, "sf"), "cwmed", seed) for seed in SEEDS]
        if any(value is None for value in gaps):
            continue
        mean_gap = _mean(gaps)
        if all(value > 0 for value in gaps) and mean_gap >= BENEFIT_PP:
            helped.append(f"{gamma}（均值 {mean_gap:.6f}）")
        if all(value < 0 for value in gaps) and mean_gap <= -BENEFIT_PP:
            hurt.append(f"{gamma}（均值 {mean_gap:.6f}）")
    if helped:
        lines.append("在 cwmed 上，这些正 gamma 的 L 在两颗种子上都高于 SF，且均值差至少 0.5 个百分点，可以记为小的正向更新可能有帮助的候选：" + "，".join(helped) + "。")
    else:
        lines.append("在 cwmed 上，没有正 gamma 的 L 同时在两颗种子上高于 SF 且均值差达到 0.5 个百分点。")
    if hurt:
        lines.append("在 cwmed 上，这些正 gamma 的 L 在两颗种子上都低于 SF，且均值差至少 0.5 个百分点：" + "，".join(hurt) + "。")
    ff = [_find(pairs, "FF_minus_SF", "cwmed", seed) for seed in SEEDS]
    if all(value is not None and abs(value) <= CLOSE_PP for value in ff):
        lines.append("FF 减 SF 在 cwmed 的两颗种子上都落在正负 0.25 个百分点以内。这一比较单独阅读，不并进服务器冻结和正 gamma 的结论。")
    elif all(value is not None and value > 0 for value in ff) and _mean(ff) >= BENEFIT_PP:
        lines.append(f"FF 减 SF 在 cwmed 的两颗种子上都为正，均值 {_mean(ff):.6f} 个百分点。这只说明允许本地头适应、同时服务器头固定时的差别。")
    elif all(value is not None and value < 0 for value in ff) and _mean(ff) <= -BENEFIT_PP:
        lines.append(f"FF 减 SF 在 cwmed 的两颗种子上都为负，均值 {_mean(ff):.6f} 个百分点。这只说明允许本地头适应、同时服务器头固定时的差别。")
    else:
        lines.append("FF 减 SF 在 cwmed 上没有达到单独的接近或 0.5 个百分点门槛。实际两颗种子的差是 " + ", ".join(str(value) for value in ff) + "。")
    native = [_probe_gap(probe_pairs, "L0.0625", "L1", "cwmed", seed, "0.001", "native_pp") for seed in SEEDS]
    probed = [_probe_gap(probe_pairs, "L0.0625", "L1", "cwmed", seed, "0.001", "probe_pp") for seed in SEEDS]
    lam_means = []
    for lam in ("0.0001", "0.001", "0.01"):
        vals = [_probe_gap(probe_pairs, "L0.0625", "L1", "cwmed", seed, lam, "probe_pp") for seed in SEEDS]
        lam_means.append(None if any(value is None for value in vals) else _mean(vals))
    if all(value is not None for value in probed) and all(value > 0 for value in probed) and _mean(probed) >= BENEFIT_PP and all(value is not None and value > 0 for value in lam_means):
        lines.append("cwmed 上，L 0.0625 减 L 1 的统一探针差在两颗种子上都为正，均值至少 0.5 个百分点，并且三个 lambda 的均值同向。按本轮锁定的规则，这是值得另做独立检验的表示差别。")
    elif all(value is not None for value in probed) and all(value < 0 for value in probed) and _mean(probed) <= -BENEFIT_PP and all(value is not None and value < 0 for value in lam_means):
        lines.append("cwmed 上，L 0.0625 减 L 1 的统一探针差在两颗种子上都为负，均值幅度至少 0.5 个百分点，并且三个 lambda 的均值同向。按本轮锁定的规则，这是值得另做独立检验的表示差别。")
    else:
        lines.append("统一探针的主对照没有同时满足两颗种子同号、均值达到 0.5 个百分点、以及三个 lambda 同向。")
    if all(value is not None for value in native + probed) and abs(_mean(native)) >= BENEFIT_PP and all(abs(value) <= CLOSE_PP for value in probed):
        lines.append("原生头的差距明显，而两颗种子的主探针差都落在正负 0.25 个百分点以内。重拟合之后，这个差距变小。")
    if any(value is None for value in probed) or (probed[0] is not None and probed[1] is not None and probed[0] * probed[1] < 0):
        lines.append("两颗种子的主探针差不同号，或者有一颗没有探针结果。")
    if any(value is not None for value in lam_means) and any(left is not None and right is not None and left * right < 0 for left, right in zip(lam_means, lam_means[1:])):
        lines.append("不同 lambda 下的探针均值方向不一致，正则敏感。")
    window_note = _window_conflict(runs)
    if window_note:
        lines.append(window_note)
    lines.append("以上是开发筛选，两颗历史种子不能当作确认性检验。结论只覆盖这次任务和这批开发数据。")
    return lines

def _contrast_keys(name):
    table = {
        "L0.0625_minus_L1": (("L", "cwmed", "0.0625"), ("L", "cwmed", "1.00")),
        "SF_minus_L0.0625": (("L", "cwmed", ZERO, "sf"), ("L", "cwmed", "0.0625")),
    }
    return table[name]

def _window_conflict(runs):
    notes = []
    for name in ("L0.0625_minus_L1", "SF_minus_L0.0625"):
        left, right = _contrast_keys(name)
        signs = []
        for window in ("primary", "w310", "w110"):
            gaps = [_gap(runs, left, right, "cwmed", seed, window) for seed in SEEDS]
            if any(value is None for value in gaps):
                return "有窗口缺少对照，不能判断窗口是否冲突。"
            mean_gap = _mean(gaps)
            signs.append(0 if abs(mean_gap) <= 1e-9 else (1 if mean_gap > 0 else -1))
        if len(set(signs)) > 1:
            notes.append(name)
    if not notes:
        return ""
    return "这些对照在主窗口和辅助窗口的两种子均值方向不一致：" + "，".join(notes) + "。"

def _probe_gap(rows, left, right, agg, seed, lam, field):
    for row in rows:
        if row["left"] == left and row["right"] == right and row["agg"] == agg and int(row["seed"]) == int(seed) and row["lambda"] == lam and int(row["round"]) == 500:
            return float(row[field])
    return None

def _probe_tables():
    path = OUT / "probe_results.jsonl"
    if not path.exists():
        return [], []
    results = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in results:
        row["gamma"] = str(row["gamma"])
        row["lambda"] = str(row["lambda"])
        row["full_seed"] = int(row["full_seed"])
        row["round"] = int(row["round"])
    index = {}
    for row in results:
        index[(row["group"], row["agg"], row["full_seed"], row["round"], row["lambda"])] = row
    pairs = []
    wanted = [
        ("L0.0625", "L1"),
        ("SF", "L0.0625"),
        ("FF", "SF"),
        ("L0.03125", "SF"),
        ("L0.015625", "SF"),
    ]
    for left, right in wanted:
        for agg in AGGS:
            for seed in SEEDS:
                for rnd in (100, 300, 500):
                    lams = ("0.0001", "0.001", "0.01") if rnd == 500 else ("0.001",)
                    for lam in lams:
                        a = index.get((left, agg, seed, rnd, lam))
                        b = index.get((right, agg, seed, rnd, lam))
                        if a is None or b is None:
                            continue
                        native = (float(a["native_val_acc"]) - float(b["native_val_acc"])) * 100.0
                        probed = (float(a["val_acc"]) - float(b["val_acc"])) * 100.0
                        pairs.append({
                            "left": left, "right": right, "agg": agg, "seed": int(seed),
                            "round": rnd, "lambda": lam,
                            "native_pp": native, "probe_pp": probed,
                            "native_minus_probe_pp": native - probed,
                        })
    return results, pairs

def _freeze_rows():
    rows = []
    for freeze, prefix in (("sf", "dev_SF"), ("ff", "dev_FF")):
        for agg in AGGS:
            for seed in SEEDS:
                path = OUT / "dev" / f"{prefix}_{agg}_g0_s{seed}" / "freeze_trace.jsonl"
                if not path.exists():
                    continue
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    rows.append({
                        "freeze_mode": freeze, "agg": agg, "seed": int(seed),
                        "round": int(item["round"]),
                        "head_equal_init": bool(item["head_equal_init"]),
                        "max_client_head_disp": item["max_client_head_disp"],
                        "norm_head_update": item["norm_head_update"],
                        "norm_backbone": item["norm_backbone"],
                        "head_disp_init": item["head_disp_init"],
                    })
    return rows

def _replay_rows():
    path = OUT / "REPLAY_CHECKS.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["rows"]

def _checkpoint_rows():
    rows = []
    for path in sorted(OUT.rglob("round_*.pt")):
        sidecar = path.with_suffix(".sha256")
        digest = sidecar.read_text(encoding="utf-8").strip() if sidecar.exists() else ""
        rows.append({"path": str(path), "sha256": digest})
    return rows

def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".16g")
    return str(value)

def _dump(rows, name):
    SUMMARY.mkdir(parents=True, exist_ok=True)
    columns = []
    seen = set()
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
    if not text.endswith("\n"):
        raise RuntimeError(f"{name} has no trailing newline")
    body = text.splitlines()
    if len(body) != len(rows) + 1:
        raise RuntimeError(f"{name} row count {len(body) - 1} != {len(rows)}")
    return text

def _check_strings(name, columns):
    frame = pd.read_csv(SUMMARY / name, dtype=str)
    for column in columns:
        if frame[column].isna().any():
            raise RuntimeError(f"{name} lost {column}")
    return frame

def _fmt(value):
    if value is None:
        return "缺失"
    return format(float(value), ".8g")

def _md_table(rows, columns):
    head = "| " + " | ".join(columns) + " |"
    bar = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(str(row[column]) for column in columns) + " |" for row in rows]
    return "\n".join([head, bar, *body])

def _review(curves, freeze_rows, replays):
    new_keys = set()
    for gamma in TINY:
        for method in METHODS:
            for agg in AGGS:
                for seed in SEEDS:
                    new_keys.add((method, agg, gamma, seed, "normal"))
    for freeze in ("sf", "ff"):
        for agg in AGGS:
            for seed in SEEDS:
                new_keys.add(("L", agg, ZERO, seed, freeze))
    probe_rows = [
        {
            "method": row["method"], "agg": row["agg"], "gamma": row["gamma"],
            "seed": row["seed"], "freeze_mode": row["freeze_mode"], "round": row["round"],
            "probe_loss": row["probe_loss"],
        }
        for row in curves
        if (row["method"], row["agg"], row["gamma"], row["seed"], row["freeze_mode"]) in new_keys
    ]
    anchor_rows = []
    for gamma, root in (("0.0625", M5), ("1.00", M4)):
        for agg in AGGS:
            for seed in SEEDS:
                path = root / "dev" / f"dev_L_{agg}_g{gamma}_s{seed}" / "metrics.parquet"
                frame = pd.read_parquet(path)
                for row in frame.to_dict("records"):
                    anchor_rows.append({
                        "gamma": gamma, "agg": agg, "seed": int(seed), "round": int(row["round"]),
                        "probe_loss": float(row["probe_loss"]),
                    })
    lines = [
        "# M6 复核摘录",
        "",
        f"生成时间 {_now()}。这里是 24 条新训练的逐轮 probe_loss、四条 L 0.0625 与四条 L 1.00 旧曲线的逐轮 probe_loss，以及 SF/FF 的逐轮冻结校验。",
        "",
        "新训练的 probe_loss 不替代验证精度。锚点沿用旧曲线。",
        "",
        "## 新训练逐轮 probe_loss",
        "",
        "```csv",
        _dump(probe_rows, "review_new_probe_loss.csv").rstrip("\n"),
        "```",
        "",
        "## 锚点逐轮 probe_loss",
        "",
        "```csv",
        _dump(anchor_rows, "review_anchor_probe_loss.csv").rstrip("\n"),
        "```",
        "",
        "## 逐轮冻结校验",
        "",
        "```csv",
        _dump(freeze_rows, "review_freeze_rounds.csv").rstrip("\n"),
        "```",
        "",
        "## 回放对照",
        "",
        "```csv",
        _dump(replays, "review_replay_checks.csv").rstrip("\n"),
        "```",
        "",
    ]
    return "\n".join(lines)

def _counts():
    dev_done = len(list((OUT / "dev").glob("*/DONE"))) if (OUT / "dev").exists() else 0
    replay_done = len(list((OUT / "replay").glob("*/DONE"))) if (OUT / "replay").exists() else 0
    stop = len(list(OUT.glob("*/*/STOP"))) if OUT.exists() else 0
    return dev_done, replay_done, stop

def _code_note():
    names = ("pv_lib.py", "phaseE_lib.py", "mechA_lib.py", "data.py", "model.py", "server.py", "aggregators.py", "train.py", "gate_lib.py", "derive.py", "canon/aggregate.py")
    same = []
    for name in names:
        left = _sha(runner.CODE / name)
        right = _sha(M5.parent.parent / "code_m5_headlr_stability" / name)
        same.append(f"{name} {'与 M5 一致' if left == right else '与 M5 不同'}")
    return same

def analyze():
    runs, curves = collect_runs()
    chosen = _select(runs)
    pairs = _pair_rows(runs)
    probe_results, probe_pairs = _probe_tables()
    freeze_rows = _freeze_rows()
    replays = _replay_rows()
    checkpoints = _checkpoint_rows()
    run_rows = []
    window_rows = []
    grid_rows = []
    for run in runs:
        base = {
            "method": run["method"], "agg": run["agg"], "gamma": run["gamma"],
            "seed": run["seed"], "freeze_mode": run["freeze_mode"], "source": run["source"],
            "healthy": run["healthy"], "reason": run["reason"],
        }
        if run["healthy"]:
            base.update({
                "primary_pct": run["primary"]["accuracy_mean_pct"],
                "primary_sd_pp": run["primary"]["accuracy_sd_pp"],
                "primary_low_pct": run["primary"]["low_pct"],
                "primary_high_pct": run["primary"]["high_pct"],
                "primary_detrend_sd_pp": run["primary"]["detrend_sd_pp"],
                "primary_val_loss": run["primary"]["val_loss_mean"],
                "primary_probe_mad": run["primary"]["probe_mean_abs_diff"],
                "w310_pct": run["w310"]["accuracy_mean_pct"],
                "w110_pct": run["w110"]["accuracy_mean_pct"],
                "round500_pct": run["round500_pct"],
                "round500_loss": run["round500_loss"],
            })
            for name in HUNDRED:
                base[name] = run[name]["accuracy_mean_pct"]
            grid_rows.append({
                "method": run["method"], "agg": run["agg"], "gamma": run["gamma"],
                "seed": run["seed"], "freeze_mode": run["freeze_mode"],
                "primary_pct": run["primary"]["accuracy_mean_pct"],
            })
            for name in WINDOWS:
                window_rows.append({
                    "method": run["method"], "agg": run["agg"], "gamma": run["gamma"],
                    "seed": run["seed"], "freeze_mode": run["freeze_mode"], "window": name,
                    **run[name],
                })
        run_rows.append(base)
    tables = {
        "runs.csv": run_rows,
        "grid.csv": grid_rows,
        "paired.csv": pairs,
        "windows.csv": window_rows,
        "validation_curves.csv": curves,
        "probe_results.csv": probe_results,
        "probe_pairs.csv": probe_pairs,
        "freeze_checks.csv": freeze_rows,
        "replay_checks.csv": replays,
        "checkpoint_index.csv": checkpoints,
    }
    embedded = []
    for name in CURVE_CSV:
        text = _dump(tables[name], name)
        embedded.append((name, text, len(tables[name])))
    _check_strings("grid.csv", ["method", "agg", "gamma", "freeze_mode"])
    _check_strings("paired.csv", ["contrast", "agg", "seed"])
    if not probe_results:
        pass
    else:
        checked = _check_strings("probe_results.csv", ["gamma", "lambda", "group", "agg"])
        if not set(checked["gamma"]).issubset(set(POSITIVE) | {ZERO}):
            raise RuntimeError("probe gamma left the whitelist")
        if int((checked["n_train"] != "45000").sum()) or int((checked["n_val"] != "5000").sum()):
            raise RuntimeError("probe sample count is not 45000 and 5000")
    sentences = _screening(runs, pairs, probe_pairs)
    aligned = []
    for row in probe_results:
        if int(row["round"]) != 500 or str(row["lambda"]) != "0.001":
            continue
        run = _lookup(runs, "L", row["agg"], str(row["gamma"]), int(row["full_seed"]), row["freeze_mode"])
        if run is None:
            continue
        aligned.append(abs(float(row["native_val_acc"]) * 100.0 - float(run["round500_pct"])))
    if aligned and max(aligned) > 1e-4:
        sentences.append(f"有探针的原生头第 500 轮精度与对应曲线相差超过 1e-4 个百分点，最大差 {max(aligned):.8g}。")
    elif aligned:
        sentences.append(f"主 lambda 的原生头第 500 轮精度与曲线对齐，最大差 {max(aligned):.8g} 个百分点。")
    selection_view = []
    for row in chosen:
        if not row["ok"]:
            selection_view.append({"method": row["method"], "agg": row["agg"], "selected_gamma": "无效", "boundary": "", "edge": "", "runner_up_gap_pp": "", "sf_gap_pp": "", "within_0.25pp": row["reason"]})
        else:
            selection_view.append({
                "method": row["method"], "agg": row["agg"], "selected_gamma": row["selected_gamma"],
                "boundary": row["boundary"], "edge": row["edge"],
                "runner_up_gap_pp": _fmt(row["runner_up_gap_pp"]),
                "sf_gap_pp": _fmt(row["sf_gap_pp"]), "within_0.25pp": row["within_0.25pp"],
            })
    dev_done, replay_done, stop = _counts()
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8")) if (OUT / "RUN_PLAN.json").exists() else {"jobs": [], "replay_l1": None}
    failed = []
    for marker in OUT.glob("*/*/STOP"):
        failed.append(str(marker.parent.name) + " STOP")
    for marker in OUT.glob("*/*/FAILED"):
        failed.append(str(marker.parent.name) + " FAILED")
    nonconv = [f"{row.get('run_id')} round {row.get('round')} lambda {row.get('lambda')}" for row in probe_results if not row.get("success")]
    review = _review(curves, freeze_rows, replays)
    (OUT / "M6_REVIEW.md").write_text(review, encoding="utf-8")
    blocks = []
    for name, text, nrows in embedded:
        blocks.append(f"### {name}\n\n数据行 {nrows}。\n\n```csv\n{text.rstrip()}\n```")
    fence_text = "\n\n".join(blocks)
    body = [
        "# M6 冻结探针",
        "",
        f"生成时间 {_now()}。这是开发筛选，不是确认实验。精度差先对比例取均值，再乘 100，单位是百分点。SF 是共享的零点，不放上对数轴，也不进入正 gamma 的选择。",
        "",
        "## 结论",
        "",
        *sentences,
        "",
        "主对照是固定配置，不是新网格上的赢家。L 0.0625 减 L 1 看的是原来的小步和原来的一步。SF 减 L 0.0625 把服务器头的小更新改成零。FF 减 SF 同时比较客户端是否还在本地适应头。FF 减普通 L 动了两个地方，不能单独记到服务器上。",
        "",
        "## 正 gamma 选择",
        "",
        "十条正 gamma 按两颗种子等权的主窗口验证精度选择。差距不超过 1e-6 个百分点时，先取更接近 1 的，再取更小的。",
        "",
        _md_table(selection_view, ["method", "agg", "selected_gamma", "boundary", "edge", "runner_up_gap_pp", "sf_gap_pp", "within_0.25pp"]),
        "",
        "## 固定对照",
        "",
        "绝对差是同一聚合器上的验证精度差。选择性差是 D(X) 减 D(Y)，D 是 cwmed 减 umean。",
        "",
        _md_table(
            [{"contrast": row["contrast"], "kind": row["kind"], "agg": row["agg"], "seed": row["seed"], "gap_pp": _fmt(row["gap_pp"])} for row in pairs if row["contrast"] in {
                "L0.0625_minus_L1", "SF_minus_L0.0625", "FF_minus_SF", "SF_minus_L1", "L0.03125_minus_SF", "L0.015625_minus_SF",
            } or str(row["seed"]) == "mean"],
            ["contrast", "kind", "agg", "seed", "gap_pp"],
        ),
        "",
        "## 探针",
        "",
        "探针在全部训练结束后离线拟合。训练集 45000，验证集 5000。主 lambda 是 0.001。0.0001 和 0.01 只在第 500 轮做敏感性，不按模型挑最好的 lambda。探针差是这种协议下的线性可读性，不除以原生差距。",
        "",
        f"探针结果 {len(probe_results)} 行，对照 {len(probe_pairs)} 行。未收敛 {len(nonconv)} 条。",
        "",
        *([nonconv_line for nonconv_line in nonconv] or ["没有未收敛的探针。"]),
        "",
        "## 完成情况",
        "",
        f"计划训练 {len(plan['jobs'])} 条。开发目录 DONE {dev_done}，回放目录 DONE {replay_done}，STOP {stop}。L1 是否回放：{plan.get('replay_l1')}。",
        "",
        "失败或停止：" + ("；".join(failed) if failed else "无。"),
        "",
        "数值文件与 M5 的关系：",
        "",
        *[f"- {line}" for line in _code_note()],
        "",
        "新代码是 m6_keys.py、m6_train.py、m6_probe.py、m6_run.py、m6_analyze.py。旧阶段目录没有改。",
        "",
        "训练完成之后，探针的 logits 核对从整批一次矩阵乘改成逐批比较。整批 float32 乘法和分批前向可以差到大约 1e-4，逐批结果必须为零。已经完成的训练运行没有重训。",
        "",
        "## 附录",
        "",
        fence_text,
        "",
        review,
        "",
        "## 结果位置",
        "",
        f"- 报告：{OUT / 'M6_ALL_IN_ONE.md'}",
        f"- 原始日志和模型：{OUT}",
        f"- 代码：{runner.CODE}",
        "",
    ]
    document = "\n".join(body) + "\n"
    if document.count("```") % 2 != 0:
        raise RuntimeError("markdown fence count is odd")
    dest = OUT / "M6_ALL_IN_ONE.md"
    dest.write_text(document, encoding="utf-8")
    _package(dest)
    return dest

def _package(report):
    digest = _sha(report)
    (OUT / "M6_ALL_IN_ONE.md.sha256").write_text(digest + "\n", encoding="utf-8")
    zip_path = OUT / "m6_freeze_probe_pkg.zip"
    seen = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for folder, root in ((runner.CODE, runner.CODE.parent), (OUT, OUT.parent)):
            for path in folder.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix in {".pt", ".pyc", ".zip"} or path.name.endswith(".npy"):
                    continue
                parts = set(path.parts)
                if "data" in parts or "__pycache__" in parts or "checkpoints" in parts:
                    continue
                if path.suffix in {".parquet", ".jsonl"} or path.name.endswith(".log"):
                    continue
                rel = str(path.relative_to(root)).replace("\\", "/")
                if rel in seen:
                    continue
                seen.add(rel)
                archive.write(path, rel)
    zip_sha = _sha(zip_path)
    (OUT / "m6_freeze_probe_pkg.zip.sha256").write_text(zip_sha + "\n", encoding="utf-8")
    TEMP.mkdir(parents=True, exist_ok=True)
    for src in (report, OUT / "M6_ALL_IN_ONE.md.sha256", zip_path, OUT / "m6_freeze_probe_pkg.zip.sha256"):
        target = TEMP / src.name
        target.write_bytes(src.read_bytes())
    print(f"REPORT {report} {digest}")
    print(f"ZIP {zip_path} {zip_sha}")
