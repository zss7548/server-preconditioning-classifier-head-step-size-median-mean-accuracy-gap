from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "skew128"
TEMP = Path(__file__).resolve().parent

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def write_report():
    analysis = json.loads((OUT / "summary" / "analysis.json").read_text(encoding="utf-8"))
    recompute = json.loads((OUT / "summary" / "independent_recompute.json").read_text(encoding="utf-8"))
    lock = json.loads((OUT / "FREEZE_LOCK.json").read_text(encoding="utf-8"))
    q = analysis["tests"]["Q"]
    lines = [
        "# skew128 合订本",
        "",
        f"- 种子：{lock['seeds']}",
        f"- 正式训练：128 条，完成情况见 STATUS 与独立复算",
        f"- 独立复算训练轮次：{recompute['train_rounds']}，客户端记录：{recompute['client_rows']}，测试时点：{recompute['test_points']}",
        f"- 两份 Q 最大绝对差：{recompute['max_abs_q_diff_pp']} pp",
        "",
        "## 唯一主比较 Q",
        "",
        f"- 均值 {q['mean']} pp",
        f"- 样本标准差 {q['sd']}",
        f"- 95% CI [{q['ci_low']}, {q['ci_high']}]",
        f"- t {q['t']}，双侧 p {q['p']}，df {q['df']}",
        f"- 正/零/负：{q['n_pos']}/{q['n_zero']}/{q['n_neg']}",
        f"- 符号翻转比例 {analysis['tests']['sign_flip']['proportion']}",
        "- 实用幅度参照 0.50 pp 只用于写作，不是检验阈值。",
        "",
        "## 逐种子 Q",
        "",
        "| seed | Q | B_lo | B_hi | W_m | W_u |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analysis["per_seed"]:
        lines.append(f"| {row['seed']} | {row['Q']} | {row['B_lo']} | {row['B_hi']} | {row['W_m']} | {row['W_u']} |")
    lines.extend(["", "精度差单位为 pp。准确率先由 [0,1] 比例乘 100 一次。", ""])
    (OUT / "SKEW128_ALL_IN_ONE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    run_rows = []
    eval_rows = []
    for job in plan["jobs"]:
        dest = Path(job["dest"])
        run_rows.append({k: job[k] for k in ("run_id", "full_seed", "partition", "agg", "eta", "method_key", "gamma")})
        for line in (dest / "test_eval.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row.update({"run_id": job["run_id"], "seed": job["full_seed"], "partition": job["partition"]})
                eval_rows.append(row)
    pd.DataFrame(run_rows).to_csv(OUT / "summary" / "run_index.csv", index=False)
    pd.DataFrame(eval_rows).to_csv(OUT / "summary" / "eval_points.csv", index=False)
    pd.DataFrame(analysis["per_seed"]).drop(columns=["acc"], errors="ignore").to_csv(OUT / "summary" / "cell_means.csv", index=False)
    pd.DataFrame([q]).to_csv(OUT / "summary" / "tests.csv", index=False)
    pd.DataFrame(analysis["tests"]["leave_one_out"]).to_csv(OUT / "summary" / "sensitivity.csv", index=False)
    part_rows = []
    for seed in lock["seeds"]:
        meta = json.loads((OUT / "splits" / f"seed_{seed}" / "summary.json").read_text(encoding="utf-8"))["meta"]
        part_rows.append({"seed": seed, "tv_s": meta["S"]["tv_mean"], "tv_m": meta["M"]["tv_mean"], "digest_s": meta["S"]["digest16"], "digest_m": meta["M"]["digest16"]})
    pd.DataFrame(part_rows).to_csv(OUT / "summary" / "partition_summary.csv", index=False)
    if not (OUT / "summary" / "pairing_audit.csv").exists():
        pd.DataFrame([{"status": "pending_full_pairing_audit"}]).to_csv(OUT / "summary" / "pairing_audit.csv", index=False)
    if not (OUT / "summary" / "legacy_checks.csv").exists():
        pd.DataFrame([{"status": "legacy_not_finished"}]).to_csv(OUT / "summary" / "legacy_checks.csv", index=False)

    audit = OUT / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    src_dir = audit / "src"
    if src_dir.exists():
        shutil.rmtree(src_dir)
    src_dir.mkdir()
    for name in json.loads((OUT / "CODE_MANIFEST.json").read_text(encoding="utf-8"))["files"]:
        target = src_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CODE / name, target)
    for name in (
        "PROTOCOL.md",
        "RUN_PLAN.json",
        "FIXED_CONFIGS.json",
        "CODE_MANIFEST.json",
        "DATA_MANIFEST.json",
        "FREEZE_LOCK.json",
        "EXPOSURE_LOG.md",
        "REPLAY_CHECK.json",
        "CPU_CHECKS.json",
        "PARTITION_CHECK.json",
        "TEST_UNLOCK.json",
        "VAL_RECHECK.json",
    ):
        src = OUT / name
        if src.exists():
            shutil.copy2(src, audit / name)

    zip_path = OUT / "skew128_review.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT / "SKEW128_ALL_IN_ONE.md", "SKEW128_ALL_IN_ONE.md")
        for folder in ("summary", "audit"):
            for path in (OUT / folder).rglob("*"):
                if path.is_file():
                    zf.write(path, str(path.relative_to(OUT)).replace("\\", "/"))
    digest = sha256_file(zip_path)
    (OUT / "skew128_review.zip.sha256").write_text(digest + "\n", encoding="utf-8")
    for name in ("SKEW128_ALL_IN_ONE.md", "skew128_review.zip", "skew128_review.zip.sha256"):
        shutil.copy2(OUT / name, TEMP / name)
    return {"zip": str(zip_path), "sha256": digest}

if __name__ == "__main__":
    write_report()
