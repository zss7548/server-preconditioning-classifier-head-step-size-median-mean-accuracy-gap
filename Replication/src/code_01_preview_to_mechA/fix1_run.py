import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pv_lib as pv
from aggregators import _tau_and_scaled
from data import ROOT
from model import flatten_params
from phase_record import file_sha256
from pv_run import _k_f, _preview_pack
from server import configure_runtime, fedadam_step, initial_state
from tests.test_fix1 import _wtrmean_v1_reference
from train import get_device

OUT = ROOT / "out" / "fix1"
PREVIEW = ROOT / "out" / "preview"
SEEDS = (7001, 7002, 7101, 7102, 7103, 7104, 7105)
REPLAYS = (
    "fedadam_E_wtrmean_0.0025_s7101",
    "fedadam_E_ntrmean_0.005_s7101",
    "sgd_F_wtrmean_0.5_s7101",
)
SUMMARY_ROUNDS = (301, 302, 303, 305, 310, 315, 320)
CODE = ROOT

def _seed_of(name):
    return int(name.rsplit("_s", 1)[1])

def _runs():
    found = []
    for block in ("pv1", "pv3"):
        for path in (PREVIEW / block).iterdir():
            if path.is_dir() and (path / "clients.parquet").exists():
                found.append(path)
    return found

def _frame(path):
    frame = pd.read_parquet(path / "clients.parquet", columns=["round", "client_id", "n_i"])
    return frame.sort_values(["round", "client_id"]).reset_index(drop=True)

def sampling():
    grouped = {seed: [] for seed in SEEDS}
    for path in _runs():
        grouped[_seed_of(path.name)].append(path)
    notes = []
    chosen = {}
    for seed in SEEDS:
        paths = sorted(grouped[seed], key=lambda item: item.name)
        if not paths:
            raise RuntimeError(f"no clients.parquet for seed {seed}")
        base = _frame(paths[0])
        same = True
        for path in paths[1:]:
            if not base.equals(_frame(path)):
                same = False
                break
        notes.append((seed, len(paths), same, paths[0].name))
        chosen[seed] = base
        print(f"sampling {seed} runs {len(paths)} same {same}", flush=True)
    rows = []
    for seed, frame in chosen.items():
        for record in frame.itertuples(index=False):
            rows.append((seed, int(record.round), int(record.client_id), int(record.n_i)))
    rows.sort()
    with (OUT / "sampling_by_seed.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["full_seed", "round", "client_id", "n_i"])
        writer.writerows(rows)
    return notes, chosen

def _enum(counts):
    counts = [int(c) for c in counts]
    total = sum(counts)
    if total % 10 != 0:
        return total, False, 0, False
    target = total // 10
    masks = []
    for mask in range(1, 1024):
        acc = 0
        bits = mask
        index = 0
        while bits:
            if bits & 1:
                acc += counts[index]
            index += 1
            bits >>= 1
        if acc == target:
            masks.append(mask)
    found = set(masks)
    has = False
    full = (1 << 10) - 1
    for mask in masks:
        comp = full ^ mask
        sub = comp
        while sub:
            if sub in found:
                has = True
                break
            sub = (sub - 1) & comp
        if has:
            break
    return total, True, len(masks), has

def branch_enum(chosen):
    rows = []
    summary = []
    for seed in SEEDS:
        frame = chosen[seed]
        n_div = n_sub = n_pair = 0
        rounds = 0
        for rnd, part in frame.groupby("round", sort=True):
            counts = [int(v) for v in part.sort_values("client_id")["n_i"].tolist()]
            total, div, n_masks, has = _enum(counts)
            rounds += 1
            n_div += int(div)
            n_sub += int(n_masks > 0)
            n_pair += int(has)
            rows.append((seed, int(rnd), total, div, n_masks, has))
        summary.append((seed, rounds, n_div, n_sub, n_pair))
        print(f"enum {seed} divisible {n_div} subsets {n_sub} disjoint {n_pair}", flush=True)
    with (OUT / "branch_enum.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["full_seed", "round", "N", "n_mod10_zero", "n_subsets_sum_N10", "has_disjoint_pair"])
        for seed, rnd, total, div, n_masks, has in rows:
            writer.writerow([seed, rnd, total, str(div).lower(), n_masks, str(has).lower()])
    return rows, summary

def _affected(seed):
    names = []
    for block in ("pv1", "pv3"):
        for path in (PREVIEW / block).iterdir():
            if not path.is_dir() or not path.name.endswith(f"_s{seed}"):
                continue
            if "_wtrmean_" in path.name or "_ntrmean_" in path.name:
                names.append(f"{block}/{path.name}")
    return sorted(names)

def _locate(name):
    direct = PREVIEW / "pv3" / name
    if direct.exists():
        return direct, name
    parts = name.split("_")
    server, mode, agg = parts[0], parts[1], parts[2]
    seed = parts[-1]
    matches = [
        path for path in (PREVIEW / "pv3").iterdir()
        if path.is_dir() and path.name.startswith(f"{server}_{mode}_{agg}_") and path.name.endswith("_" + seed)
    ]
    if len(matches) != 1:
        raise RuntimeError(f"could not locate {name}: {matches}")
    return matches[0], matches[0].name

def _old_aggregate(agg, parts, steps):
    if agg == "wtrmean":
        return _wtrmean_v1_reference(parts)
    if agg == "ntrmean":
        tau, scaled = _tau_and_scaled(parts, steps)
        return _wtrmean_v1_reference(scaled) * tau
    raise RuntimeError(agg)

def replay_bitwise(device):
    records = []
    located = []
    for name in REPLAYS:
        path, actual = _locate(name)
        located.append((name, actual, path))
    for name, actual, path in located:
        job = json.loads((path / "spec.json").read_text(encoding="utf-8"))
        seed = int(job["full_seed"])
        pv.install_vary_all(seed)
        cfg = pv.make_cfg(job["step"], 5)
        model = pv.create_vary_model(device, seed)
        state = initial_state(flatten_params(model), cfg)
        state.eps = pv.EPS
        pack = _preview_pack(seed)
        k_f = _k_f(seed) if job["mode"] == "F" else None
        saved = pd.read_parquet(path / "metrics.parquet", columns=["round", "probe_loss"])
        from model import load_params
        load_params(model, state.theta)
        for rnd in range(1, 6):
            parts, _records, steps = pv._one_round(model, pack, cfg, state, rnd, seed, job["mode"], k_f)
            g_new = pv._aggregate(job["agg"], parts, steps)
            g_old = _old_aggregate(job["agg"], parts, steps)
            vectors_equal = bool(torch.equal(g_new, g_old))
            if job["server"] == "fedadam":
                state.tau = float(job["step"])
                state.eps = pv.EPS
                fedadam_step(state, g_new)
            else:
                pv.server_sgd_step(state, g_new, job["step"])
            load_params(model, state.theta)
            probe, _val, _test = pv._observe(model, pack, rnd)
            saved_probe = float(saved.loc[saved["round"] == rnd, "probe_loss"].iloc[0])
            probe_equal = float(probe) == saved_probe
            records.append({
                "requested": name,
                "actual": actual,
                "round": rnd,
                "vectors_equal": vectors_equal,
                "probe_equal": probe_equal,
                "probe_replay": float(probe),
                "probe_saved": saved_probe,
            })
            print(f"replay {actual} round {rnd} vectors {vectors_equal} probe {probe_equal}", flush=True)
            if not probe_equal:
                return records, located, False
    return records, located, True

def _write_replay(records):
    with (OUT / "replay_bitwise.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "requested", "actual", "round", "vectors_equal", "probe_equal", "probe_replay", "probe_saved",
        ])
        writer.writeheader()
        for row in records:
            writer.writerow(row)

def replay_rst(device):
    pack = pv.legacy_pack()
    summary_rows = []
    all_detail = []
    for op in ("RST_mv", "RST_t"):
        for seed in pv.PVS_SEEDS:
            detail = []
            spec = {"run_id": f"fix1_{op}_s{seed}", "full_seed": int(seed), "op": op}
            rows, _diags, _fork = pv.run_pvs(spec, pack, device, end_round=320, detail=detail)
            saved = pd.read_parquet(PREVIEW / "pvs" / f"{op}_s{seed}" / "metrics.parquet", columns=["round", "probe_loss"])
            ok = True
            for row in rows:
                rnd = int(row["round"])
                saved_probe = float(saved.loc[saved["round"] == rnd, "probe_loss"].iloc[0])
                if float(row["probe_loss"]) != saved_probe:
                    ok = False
                    print(f"probe mismatch {op} {seed} round {rnd}", flush=True)
                    break
            dest = OUT / "rst_diag" / f"{op}_s{seed}"
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / "diag_fix1.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(detail[0].keys()))
                writer.writeheader()
                writer.writerows(detail)
            for item in detail:
                item["op"] = op
                item["full_seed"] = int(seed)
                all_detail.append(item)
            print(f"rst {op} {seed} probe_ok {ok}", flush=True)
            if not ok:
                return all_detail, False
    frame = pd.DataFrame(all_detail)
    lines = []
    for op in ("RST_mv", "RST_t"):
        for rnd in SUMMARY_ROUNDS:
            part = frame[(frame["op"] == op) & (frame["round"] == rnd)]
            row = {"op": op, "round": int(rnd)}
            for column in ("ratio", "cos", "c", "r", "r2"):
                values = part[column].to_numpy(dtype=np.float64)
                row[f"{column}_mean"] = float(values.mean())
                row[f"{column}_min"] = float(values.min())
                row[f"{column}_max"] = float(values.max())
            lines.append(row)
    pd.DataFrame(lines).to_csv(OUT / "rst_diag_summary.csv", index=False)
    return all_detail, True

def _span(path, name):
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines, start=1) if line.startswith(f"def {name}"))
    end = len(lines)
    for index in range(start, len(lines)):
        if lines[index].startswith("def "):
            end = index
            break
    while end > start and lines[end - 1].strip() == "":
        end -= 1
    return start, end

def _questions(text):
    (OUT / "QUESTIONS.md").write_text(text, encoding="utf-8")

def _report(text):
    (OUT / "FIX_REPORT.md").write_text(text, encoding="utf-8")

def build_report(sample_notes, summary, replay_rows, rst_ran, stopped):
    agg = CODE / "aggregators.py"
    lib = CODE / "pv_lib.py"
    w_lo, w_hi = _span(agg, "wtrmean")
    c_lo, c_hi = _span(agg, "ctwmean")
    n_lo, n_hi = _span(agg, "nctwmean")
    a_lo, a_hi = _span(lib, "_aggregate")
    p_lo, p_hi = _span(lib, "run_pvs")
    fix_line = next(
        i for i, line in enumerate(lib.read_text(encoding="utf-8").splitlines(), start=1)
        if line.startswith("FIX_AGGS")
    )
    tests = json.loads((OUT / "tests_fix1.json").read_text(encoding="utf-8"))
    lines = ["# fix1 报告", ""]
    lines.append("## 1. 改动的文件与行号")
    lines.append("")
    lines.append(f"- `aggregators.py` 的 `wtrmean`：修改前第 99–122 行，修改后第 {w_lo}–{w_hi} 行。")
    lines.append(f"- `aggregators.py` 新增 `ctwmean` 第 {c_lo}–{c_hi} 行，`nctwmean` 第 {n_lo}–{n_hi} 行。")
    lines.append("- `aggregators.py` 的 `mean`、`umean`、`trimmed_mean`、`coordinate_median`、`nova`、`wcwmed`、`ncwmed`、`clip_mean` 没有改。")
    lines.append(f"- `pv_lib.py` 新增 `FIX_AGGS`，在第 {fix_line} 行。`E_AGGS` 与 `F_AGGS` 没有改。")
    lines.append(f"- `pv_lib.py` 的 `_aggregate`：修改前第 243–262 行，修改后第 {a_lo}–{a_hi} 行。")
    lines.append(f"- `pv_lib.py` 的 `run_pvs`：修改前第 405–486 行，修改后第 {p_lo}–{p_hi} 行。")
    lines.append(f"- `tests/test_fix1.py` 是新文件，第 1–{len((CODE / 'tests' / 'test_fix1.py').read_text(encoding='utf-8').splitlines())} 行。")
    lines.append(f"- `fix1_run.py` 是新文件，第 1–{len(Path(__file__).read_text(encoding='utf-8').splitlines())} 行。")
    lines.append("- `tests/test_pv.py`、`pv_run.py`、`pv_report.py` 没有改。")
    lines.append("")
    lines.append("## 2. 单元测试")
    lines.append("")
    for item in tests["results"]:
        lines.append(f"- {item['name']}: {'通过' if item['pass'] else '不通过'}。{item['detail']}")
    lines.append("")
    lines.append("## 3. 抽样一致性")
    lines.append("")
    for seed, count, same, name in sample_notes:
        word = "相同" if same else "不相同"
        lines.append(f"- 种子 {seed}：{count} 个 run 的 (round, client_id, n_i) {word}。导出使用 `{name}`。")
    lines.append("")
    lines.append("## 4. 触发条件枚举")
    lines.append("")
    lines.append("| full_seed | 总轮数 | N 能被 10 整除 | 至少一个子集 | 不相交子集对 |")
    lines.append("|---:|---:|---:|---:|---:|")
    for seed, rounds, n_div, n_sub, n_pair in summary:
        lines.append(f"| {seed} | {rounds} | {n_div} | {n_sub} | {n_pair} |")
    lines.append("")
    lines.append("## 5. 短重放逐位对比")
    lines.append("")
    if replay_rows is None:
        lines.append("未执行。")
    else:
        lines.append("| run | round | 聚合向量逐位相同 | probe_loss 逐位相同 |")
        lines.append("|---|---:|---|---|")
        for row in replay_rows:
            lines.append(
                f"| {row['actual']} | {row['round']} | {str(row['vectors_equal']).lower()} | {str(row['probe_equal']).lower()} |"
            )
    lines.append("")
    lines.append("## 6. 重置诊断")
    lines.append("")
    if not rst_ran:
        lines.append("未执行。")
    else:
        frame = pd.read_csv(OUT / "rst_diag_summary.csv")
        header = list(frame.columns)
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for record in frame.itertuples(index=False):
            cells = []
            for value in record:
                if isinstance(value, float):
                    cells.append(f"{value:.8g}")
                else:
                    cells.append(str(value))
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 7. 停下的情况")
    lines.append("")
    lines.append(stopped if stopped else "没有。")
    lines.append("")
    lines.append("## 8. 措辞自查")
    lines.append("")
    body = "\n".join(lines)
    hits = [
        number for number, line in enumerate(body.splitlines(), start=1)
        if any(word in line for word in ("等效", "证明", "完全"))
    ]
    lines.append(f"- 本节之前含“等效”“证明”“完全”的行号：{hits if hits else '无'}。")
    lines.append("")
    return "\n".join(lines) + "\n"

def pack():
    freeze = OUT / "pip_freeze.txt"
    import subprocess
    import sys
    freeze.write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    zip_path = OUT / "fix_pkg.zip"
    members = [
        (CODE / "aggregators.py", "code/aggregators.py"),
        (CODE / "pv_lib.py", "code/pv_lib.py"),
        (CODE / "tests" / "test_pv.py", "code/tests/test_pv.py"),
        (CODE / "tests" / "test_fix1.py", "code/tests/test_fix1.py"),
        (OUT / "aggregators.py.orig", "code/aggregators.py.orig"),
        (OUT / "pv_lib.py.orig", "code/pv_lib.py.orig"),
        (OUT / "FIX_REPORT.md", "fix1/FIX_REPORT.md"),
        (OUT / "tests_fix1_report.md", "fix1/tests_fix1_report.md"),
        (OUT / "QUESTIONS.md", "fix1/QUESTIONS.md"),
        (OUT / "sampling_by_seed.csv", "fix1/sampling_by_seed.csv"),
        (OUT / "branch_enum.csv", "fix1/branch_enum.csv"),
        (OUT / "pip_freeze.txt", "fix1/pip_freeze.txt"),
    ]
    for extra in ("replay_bitwise.csv", "rst_diag_summary.csv"):
        path = OUT / extra
        if path.exists():
            members.append((path, f"fix1/{extra}"))
    rst = OUT / "rst_diag"
    if rst.exists():
        for path in rst.glob("*/diag_fix1.csv"):
            members.append((path, f"fix1/rst_diag/{path.parent.name}/diag_fix1.csv"))
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for src, dest in members:
            handle.write(src, dest)
    digest = file_sha256(zip_path)
    (OUT / "fix_pkg.sha256").write_text(digest + "  fix_pkg.zip\n", encoding="utf-8")
    return digest

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    notes, chosen = sampling()
    if any(not same for _seed, _count, same, _name in notes):
        text = "第 5.1 节：同一 full_seed 下 (round, client_id, n_i) 不相同。\n"
        _questions(text)
        _report(build_report(notes, [], None, False, "第 5.1 节抽样不一致，已停下。"))
        print(pack(), flush=True)
        return
    rows, summary = branch_enum(chosen)
    triggered = [row for row in rows if row[5]]
    if triggered:
        chunks = ["第 5.2 节发现 has_disjoint_pair 为真。", ""]
        for seed, rnd, total, _div, _n, _has in triggered:
            frame = chosen[seed]
            part = frame[frame["round"] == rnd].sort_values("client_id")
            sizes = ", ".join(str(int(v)) for v in part["n_i"].tolist())
            names = ", ".join(_affected(seed))
            chunks.append(f"- 种子 {seed} 第 {rnd} 轮，N={total}，n_i=[{sizes}]。run：{names}")
        _questions("\n".join(chunks) + "\n")
        _report(build_report(notes, summary, None, False, "第 5.2 节存在不相交子集对，已停下。短重放和重置重放未执行。"))
        print(pack(), flush=True)
        return
    _questions("没有\n")
    configure_runtime()
    device = get_device()
    replay_rows, _located, probe_ok = replay_bitwise(device)
    _write_replay(replay_rows)
    if not probe_ok:
        bad = next(row for row in replay_rows if not row["probe_equal"])
        _questions(
            f"第 5.3 节 probe_loss 不一致：{bad['actual']} 第 {bad['round']} 轮，"
            f"重放 {bad['probe_replay']!r}，记录 {bad['probe_saved']!r}。\n"
        )
        _report(build_report(notes, summary, replay_rows, False, "第 5.3 节 probe_loss 与已有记录不同，已停下。"))
        print(pack(), flush=True)
        return
    _detail, rst_ok = replay_rst(device)
    if not rst_ok:
        _questions("第 6.3 节 probe_loss 与已有记录不同。\n")
        _report(build_report(notes, summary, replay_rows, False, "第 6.3 节 probe_loss 与已有记录不同，已停下。"))
        print(pack(), flush=True)
        return
    _report(build_report(notes, summary, replay_rows, True, ""))
    digest = pack()
    report = OUT / "FIX_REPORT.md"
    report.write_text(
        report.read_text(encoding="utf-8")
        + f"\n`fix_pkg.zip` 的 sha256 是 `{digest}`。这一行写在打包之后，包内的报告不含这一行。\n",
        encoding="utf-8",
    )
    print(digest, flush=True)

if __name__ == "__main__":
    main()
