import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
A_OUT = PROJECT / "out" / "mechA"
B_OUT = PROJECT / "out" / "B"
C0_REPORT = PROJECT / "out" / "C0" / "C0_REPORT.md"
T_CRIT = 2.1314
SEEDS = list(range(7301, 7317))
SERVERS = ("S0", "S1", "C", "L", "G", "S3")
AGGS = ("umean", "cwmed")
REQUIRED_TESTS = (
    [f"X{i}" for i in range(1, 8)]
    + [f"V{i}" for i in range(1, 13)]
    + [f"U{i}" for i in range(1, 8)]
    + [f"W{i}" for i in range(1, 5)]
)
NUMBER = re.compile(
    r"均值\s+([+-eE0-9.]+)，SD\s+([+-eE0-9.]+)，95% CI \[([+-eE0-9.]+),\s*([+-eE0-9.]+)\]"
)

def _sha(path):
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()

def _stop(text):
    B_OUT.mkdir(parents=True, exist_ok=True)
    (B_OUT / "QUESTIONS_B.md").write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    print(text, flush=True)
    raise SystemExit(2)

def _ci(values):
    x = np.asarray(values, dtype=np.float64)
    n = int(x.size)
    if n != 16:
        _stop(f"配对样本数是 {n}，不是 16。")
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = T_CRIT * sd / math.sqrt(n)
    return {"mean": mean, "sd": sd, "lo95": mean - half, "hi95": mean + half}

def _parse_line(text, prefix):
    for line in text.splitlines():
        if line.startswith(prefix):
            found = NUMBER.search(line)
            if found is None:
                _stop(f"A 报告里这一行无法核对：{line}")
            mean, sd, lo, hi = (float(piece) for piece in found.groups())
            return {"mean": mean, "sd": sd, "lo95": lo, "hi95": hi}
    _stop(f"A 报告缺少以 {prefix} 开头的行。")

def _close(got, printed):
    for key in ("mean", "sd", "lo95", "hi95"):
        if abs(got[key] - printed[key]) > 1e-6:
            return False
    return True

def _s1_high_edge(report):
    blocks = re.split(r"(?m)^### ", report)
    found = {}
    for block in blocks:
        if not block.startswith("S1 "):
            continue
        agg = block.split()[1]
        steps = []
        chosen = None
        unresolved = None
        for line in block.splitlines():
            match = re.match(r"- 步长 ([0-9.]+):", line)
            if match:
                steps.append(match.group(1))
                if "选定" in line:
                    chosen = match.group(1)
            if line.startswith("- 边缘未解决："):
                unresolved = "是" in line
        if not steps or chosen is None or unresolved is None:
            _stop(f"A 报告的 S1 {agg} 选参块不完整。")
        high = bool(unresolved) and float(chosen) == max(float(token) for token in steps)
        found[agg] = {"unresolved": unresolved, "chosen": chosen, "high": high}
    if set(found) != {"umean", "cwmed"}:
        _stop("A 报告里没有同时给出 S1 umean 和 S1 cwmed 的选参块。")
    flags = {item["high"] for item in found.values()}
    if len(flags) != 1:
        _stop("S1 的 umean 与 cwmed 对上端边缘未解决的标注不一致，本说明没有覆盖这种情况。")
    return found, flags.pop()

def _completeness():
    report_path = A_OUT / "MECHA_REPORT.md"
    zip_path = A_OUT / "mechA_pkg.zip"
    sha_path = A_OUT / "mechA_pkg.sha256"
    questions = A_OUT / "QUESTIONS.md"
    effects = A_OUT / "csv" / "per_seed_effects.csv"
    missing = [str(path) for path in (report_path, zip_path, sha_path, questions, effects) if not path.exists()]
    if missing:
        _stop("A 尚未完整完成，缺少：\n" + "\n".join(missing))
    recorded = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual = _sha(zip_path)
    if recorded != actual:
        _stop(f"mechA_pkg.sha256 与压缩包不一致。记录 {recorded}，实际 {actual}。")
    if questions.read_text(encoding="utf-8").strip() != "没有":
        _stop("out/mechA/QUESTIONS.md 的内容不是“没有”。")
    report = report_path.read_text(encoding="utf-8")
    for name in REQUIRED_TESTS:
        line = next((item for item in report.splitlines() if item.startswith(f"- {name}:")), "")
        passed = "通过" in line or (name.startswith("U") and f"{name} PASS" in report)
        if not passed:
            _stop(f"A 报告中 {name} 不是通过。")
    frame = pd.read_csv(effects)
    seeds = sorted(int(v) for v in frame["full_seed"].tolist())
    if seeds != SEEDS:
        _stop(f"per_seed_effects.csv 的种子不是 7301–7316：{seeds}")
    confirm = A_OUT / "confirm"
    done = [path for path in confirm.iterdir() if path.is_dir() and (path / "DONE").exists()] if confirm.exists() else []
    stopped = [path for path in confirm.iterdir() if path.is_dir() and (path / "STOP").exists()] if confirm.exists() else []
    bad = [path.name for path in done if (path / "DONE").read_text(encoding="utf-8").strip() != "ok"]
    if len(done) != 192 or stopped or bad:
        _stop(f"确认 run 不是 192 个 ok。DONE {len(done)}，STOP {len(stopped)}，内容异常 {bad}。")
    return report, actual

def _values(report):
    frame = pd.read_csv(A_OUT / "csv" / "per_seed_effects.csv")
    needed = [f"A_{server}_{agg}" for server in SERVERS for agg in AGGS]
    missing = [name for name in needed if name not in frame.columns]
    if missing:
        _stop("per_seed_effects.csv 缺少列：" + ", ".join(missing))
    d_values = {
        server: frame[f"A_{server}_cwmed"].to_numpy(dtype=np.float64) - frame[f"A_{server}_umean"].to_numpy(dtype=np.float64)
        for server in SERVERS
    }
    computed = {
        "M_L": _ci(d_values["L"] - d_values["S0"]),
        "M_G": _ci(d_values["G"] - d_values["S0"]),
        "M_S1": _ci(d_values["S1"] - d_values["S0"]),
        "I_A": _ci(d_values["S3"] - d_values["S0"]),
    }
    printed = {
        "M_L": _parse_line(report, "- M(L)："),
        "M_G": _parse_line(report, "- M(G)："),
        "M_S1": _parse_line(report, "- M(S1)："),
        "I_A": _parse_line(report, "- I = D(S3) - D(S0)："),
    }
    for key in computed:
        if not _close(computed[key], printed[key]):
            _stop(f"{key} 与 A 报告相差超过 1e-6。脚本 {computed[key]}，报告 {printed[key]}。")
    return computed

def write_plans():
    report, digest = _completeness()
    computed = _values(report)
    _s1, high = _s1_high_edge(report)
    protocol = json.loads((A_OUT / "protocol_constants_mechA.json").read_text(encoding="utf-8"))
    for row in protocol["steps"]:
        if row["server"] == "S1" and bool(row["unresolved"]) != _s1[row["agg"]]["unresolved"]:
            _stop("protocol_constants_mechA.json 与 A 报告的 S1 边缘未解决标注不一致。")
    r1 = computed["M_G"]["lo95"] > 1.0
    r2 = computed["M_L"]["lo95"] > 1.0
    r3 = computed["M_S1"]["lo95"] > 1.0
    r5 = computed["I_A"]["lo95"] <= 1.0
    note = "A 中主交互的第二次复现未超过 1 pp" if r5 else ""
    b_servers = ["S0", "S1", "C"]
    if r2:
        b_servers.append("L")
    if r1:
        b_servers.append("G")
    b_servers.append("S3")
    c_servers = ["S0", "C", "S3"]
    if r1:
        c_servers.append("G")
    if r2:
        c_servers.append("L")
    if r3:
        c_servers.append("S1")
    if not C0_REPORT.exists():
        _stop("C0_REPORT.md 还不存在，C_PLAN 不能写数据统计摘要。")
    rules = {
        "R1": r1, "R2": r2, "R3": r3, "R3_prime": not r3,
        "R4": high, "R4_prime": not high, "R5": r5, "R6": not (r1 or r2),
    }
    b_plan = {
        "A_pkg_sha256": digest,
        "values": computed,
        "rules": rules,
        "servers": b_servers,
        "s1_grid": [0.4, 0.8, 1.6, 3.2] if high else [0.1, 0.2, 0.4, 0.8],
        "r5_note": note,
    }
    c_plan = {
        "servers": c_servers,
        "rules": rules,
        "r5_note": note,
        "c0_summary": C0_REPORT.read_text(encoding="utf-8"),
    }
    B_OUT.mkdir(parents=True, exist_ok=True)
    for name, payload in (("B_PLAN.json", b_plan), ("C_PLAN.json", c_plan)):
        path = B_OUT / name
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (B_OUT / f"{name}.sha256").write_text(_sha(path) + "\n", encoding="utf-8")
    (B_OUT / "QUESTIONS_B.md").write_text("没有\n", encoding="utf-8")
    print("wrote B_PLAN.json and C_PLAN.json", flush=True)

if __name__ == "__main__":
    write_plans()
