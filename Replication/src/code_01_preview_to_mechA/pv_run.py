import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd

import pv_lib as pv
from data import ROOT, load_config, split_hash
from phase_record import append_record, file_sha256, script_sha256
from server import configure_runtime
from train import LOCAL_LR, LOCAL_MOMENTUM, get_device

PY = sys.executable
OUT = pv.OUT
PRED = OUT / "predictions_pv.json"
PRED_META = OUT / "predictions_pv.meta.json"
PROTOCOL0 = OUT / "protocol_constants_pv0.json"
PROTOCOL = OUT / "protocol_constants_pv.json"
PROTOCOL_META = OUT / "protocol_constants_pv.meta.json"
SPEC_MD = Path(__file__).resolve().parent
WIDTH = 3

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def _slice_spec():
    text = SPEC_MD.read_text(encoding="utf-8")
    s13 = text.index("### 1.3")
    s14 = text.index("### 1.4")
    s3 = text.index("## 3. PV-0")
    s8 = text.index("## 8. PV-S")
    return text[s13:s14].strip(), text[s3:s8].strip()

def _write_facts(stats, val_idx, pool_idx):
    probe = set(range(48000, 50000))
    val = set(int(i) for i in val_idx.tolist())
    pool = set(int(i) for i in pool_idx.tolist())
    train_ids = set(range(50000))
    lines = [
        "# PV-0 事实核查",
        "",
        f"写入时间：{now()}",
        "",
        "1. 本地优化器是 SGD。学习率 0.01，动量 0，dampening 0，权重衰减 0，nesterov 关闭。",
        "   这些常数在 `train.py` 第 21–25 行。`phaseE_lib.py` 第 315–322 行的整 epoch 本地训练使用同一组常数。",
        "   没有学习率调度。动量为 0，所以 FedNova 的 a_i 取实际步数 K_i，不使用带动量的公式。",
        "2. 本地 batch 是 32。`train.py` 第 97–105 行的 DataLoader 不打乱、不丢弃最后一批。",
        "   整 epoch 模式每个 epoch 打乱一次，见 `phaseE_lib.py` 第 326 行。配置里 epochs 为 1。",
        "3. 现有划分是 100 个客户端、Dirichlet α=0.1。`data.py` 的 `build_split`（第 187 行起）按类别 0 到 9 做 class_perm 和 dirichlet，",
        "   再用 `largest_remainder`（第 144 行）。样本数不足 10 时，`_repair_min_samples`（第 240 行）从当前最大客户端搬一个已有样本。",
        "   新划分使用同一套余数和修补函数。随机数改成一个生成器，种子是 `derive(\"pv_partition\", full_seed)`。",
        "   类别仍按 0 到 9 的顺序，每个类别先排列再抽取 Dirichlet。",
        "4. 每轮从 100 个客户端里无放回抽 10 个，抽中后按 id 升序。`phaseE_lib.py` 第 298–307 行。抽样不看客户端样本数。",
        "5. 客户端更新是本地参数减去服务器参数，见 `phaseE3_lib.py` 第 116 行。",
        "   FedAdam 把这个聚合向量加进 m 和 v，再把 `tau * m_hat / (sqrt(v_hat) + eps)` 加到参数上，见 `server.py` 第 64–86 行。",
        "   符号和 Δ 相同：聚合向量是更新方向，不是损失对参数的梯度。",
        "6. probe_loss 用官方训练集索引 [48000, 50000) 的 2000 张。`config.yaml` 第 5–6 行，`data.py` 的 `prepare_pack` 按这个区间切片，",
        f"   `train.py` 第 163 行起的 evaluate 用求和损失再除以张数。新验证集与这 2000 张重叠 {len(probe & val)} 张，",
        f"   其中 {len(probe & pool)} 张留在客户端池里。probe 集合没有改。",
        "",
        "验证集、客户端池、官方测试集：验证集 5000 张和客户端池 45000 张合起来是官方训练集 50000 张，两者交集为 0。",
        f"并集等于全部训练索引：{set(val) | set(pool) == train_ids}。官方测试集是单独的 10000 张，不使用训练索引。",
        "",
        "验证集的抽法：每个类别用同一个 `derive(\"pv_valsplit\", 20261201)` 生成器排列后取前 500 张，类别从 0 到 9。",
        "保存前把索引进升序，集合不变。留在客户端池里的图像保持官方训练集里的原顺序。",
        "",
        "固定步数的下一轮排列从 pass_index = 1 开始，之后 2、3、…。第一轮排列沿用没有 pass_index 的 `local_order`。",
        "步长网格每一档是前一档的 2 倍。边缘向外补的一档也按这个倍数，小端除以 2，大端乘以 2。",
        "标签分布熵用 2 为底。",
        "",
        "各划分的样本数、步数和 K_F 见 `splits/partition_stats.json`。",
        "",
    ]
    for row in stats:
        lines.append(
            f"- 种子 {row['full_seed']}: n 最小/中位/最大 {row['n_min']}/{row['n_median']}/{row['n_max']}，"
            f"最大比最小 {row['n_ratio']:.4f}；ceil(n/32) 最小/中位/最大 {row['k_min']}/{row['k_median']}/{row['k_max']}；"
            f"K_F {row['K_F']}；标签熵中位数 {row['entropy_median']:.4f}；修补搬动 {row['moved']}。"
        )
    (OUT / "FACTS_pv.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def _median(values):
    ordered = sorted(values)
    return 0.5 * (ordered[49] + ordered[50])

def prepare():
    if any((OUT / "pv1").glob("**/DONE")) or any((OUT / "pv3").glob("**/DONE")) or any((OUT / "pvs").glob("**/DONE")):
        raise SystemExit("preview training already has DONE runs; refusing to rewrite the splits")
    if LOCAL_MOMENTUM != 0.0:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "QUESTIONS.md").write_text(
            "本地 SGD 的动量不是 0。PV-0 停下，没有按无动量公式计算 a_i。\n",
            encoding="utf-8",
        )
        raise SystemExit("local momentum is not 0")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "splits").mkdir(parents=True, exist_ok=True)
    base = pv.load_base()
    val_idx = pv.build_val_idx(base["y_numpy"])
    np.save(OUT / "splits" / "val_idx.npy", val_idx)
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    pool_idx = np.flatnonzero(pool).astype(np.int64)
    y_pool = base["y_numpy"][pool_idx]
    stats = []
    k_map = {}
    for seed in pv.PARTITION_SEEDS:
        clients, moved = pv.build_partition(y_pool, seed)
        path = OUT / "splits" / f"partition_{seed}.npz"
        payload = {f"c{i}": clients[i] for i in range(100)}
        counts = np.asarray([int(a.shape[0]) for a in clients], dtype=np.int64)
        payload["counts"] = counts
        np.savez_compressed(path, **payload)
        ks = [pv.k_of(int(n)) for n in counts.tolist()]
        ent = [pv.label_entropy(y_pool[clients[i]]) for i in range(100)]
        k_f = pv.k_f_from_counts(counts.tolist())
        k_map[str(seed)] = k_f
        stats.append({
            "full_seed": int(seed),
            "n_min": int(counts.min()),
            "n_median": _median(counts.tolist()),
            "n_max": int(counts.max()),
            "n_ratio": float(counts.max()) / float(counts.min()),
            "k_min": int(min(ks)),
            "k_median": _median(ks),
            "k_max": int(max(ks)),
            "K_F": int(k_f),
            "entropy_median": _median(ent),
            "moved": int(moved),
            "split_hash": split_hash(clients),
            "file_sha256": file_sha256(path),
        })
        print(f"partition {seed} K_F={k_f} moved={moved}", flush=True)
    (OUT / "splits" / "partition_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (OUT / "splits" / "val_idx.sha256").write_text(file_sha256(OUT / "splits" / "val_idx.npy") + "\n", encoding="utf-8")
    protocol0 = {
        "written_at": now(),
        "K_F": k_map,
        "definition": "K_F is floor of the average of the 50th and 51st ceil(n_i/32) after sorting 100 clients",
    }
    PROTOCOL0.write_text(json.dumps(protocol0, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_facts(stats, val_idx, pool_idx)
    section_13, sections_3_7 = _slice_spec()
    PRED.write_text(json.dumps({
        "document": str(SPEC_MD),
        "section_1_3": section_13,
        "sections_3_to_7": sections_3_7,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    PRED_META.write_text(json.dumps({
        "sha256": file_sha256(PRED),
        "written_at": now(),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"predictions {file_sha256(PRED)}", flush=True)

def _require_predictions():
    if not PRED.exists() or not PRED_META.exists():
        raise SystemExit("predictions_pv.json is missing; refusing to train")
    digest = file_sha256(PRED)
    meta = json.loads(PRED_META.read_text(encoding="utf-8"))
    if meta.get("sha256") != digest:
        raise SystemExit("predictions_pv.json sha256 does not match the value captured before training")
    return digest

def _load_partition(seed):
    blob = np.load(OUT / "splits" / f"partition_{seed}.npz")
    return [blob[f"c{i}"] for i in range(100)]

def _preview_pack(seed):
    base = pv.load_base()
    val_idx = np.load(OUT / "splits" / "val_idx.npy")
    clients = _load_partition(seed)
    return pv.preview_pack(base, val_idx, clients)

def _k_f(seed):
    payload = json.loads(PROTOCOL0.read_text(encoding="utf-8"))
    return int(payload["K_F"][str(int(seed))])

def _finish(job, started, status, reason):
    record = {
        "run_id": job["run_id"],
        "phase": "preview",
        "block": job["block"],
        "script": str(Path(__file__).resolve()),
        "script_sha256": script_sha256(Path(__file__).resolve()),
        "config": {key: job.get(key) for key in (
            "server", "mode", "agg", "step", "full_seed", "end", "op", "kind",
        )},
        "seed": job.get("full_seed"),
        "round_start": 301 if job["kind"] == "pvs" else 0,
        "round_end": job.get("end", 500),
        "local_lr": LOCAL_LR,
        "eps": pv.EPS,
        "beta1": pv.BETA1,
        "beta2": pv.BETA2,
        "K_F": None if job.get("mode") != "F" else _k_f(job["full_seed"]),
        "predictions_sha256": job.get("predictions_sha256"),
        "protocol_sha256": job.get("protocol_sha256"),
        "torch_version": __import__("torch").__version__,
        "cuda_version": __import__("torch").version.cuda,
        "cudnn_deterministic": bool(__import__("torch").backends.cudnn.deterministic),
        "start_time": started,
        "end_time": now(),
        "status": status,
        "reason": reason,
    }
    append_record("preview", record)

def worker():
    job = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    dest = ROOT / job["dest"]
    if (dest / "DONE").exists() or (dest / "STOP").exists():
        return
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    (dest / "spec.json").write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    started = now()
    status = "failed"
    reason = ""
    try:
        digest = _require_predictions()
        if job.get("predictions_sha256") != digest:
            raise SystemExit("job predictions sha256 does not match the locked file")
        if job["block"] == "pv3":
            if file_sha256(PROTOCOL) != job.get("protocol_sha256"):
                raise SystemExit("protocol_constants_pv.json sha256 does not match the value captured before PV-3")
        configure_runtime()
        device = get_device()
        if job["kind"] == "fresh":
            pack = _preview_pack(job["full_seed"])
            k_f = _k_f(job["full_seed"]) if job["mode"] == "F" else None
            rows, clients = pv.run_fresh(job, pack, device, k_f=k_f)
            pd.DataFrame(rows).to_parquet(dest / "metrics.parquet", index=False)
            pd.DataFrame(clients).to_parquet(dest / "clients.parquet", index=False)
        elif job["kind"] == "pvs":
            pack = pv.legacy_pack()
            try:
                rows, diags, fork_check = pv.run_pvs(job, pack, device)
            except pv.StopBranch as exc:
                if exc.fork_check is not None:
                    (dest / "fork_check.json").write_text(
                        json.dumps(exc.fork_check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                    )
                raise
            pd.DataFrame(rows).to_parquet(dest / "metrics.parquet", index=False)
            pd.DataFrame(diags).to_parquet(dest / "diag.parquet", index=False)
            (dest / "fork_check.json").write_text(
                json.dumps(fork_check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
        else:
            raise RuntimeError(job["kind"])
        status = "ok"
    except pv.StopBranch as exc:
        status = "stopped"
        reason = str(exc)
        (dest / "STOP").write_text(reason + "\n", encoding="utf-8")
        print(f"STOP {job['run_id']}: {reason}", flush=True)
    except Exception as exc:
        status = "failed"
        reason = repr(exc)
        traceback.print_exc()
    _finish(job, started, status, reason)
    if status == "ok":
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
        return
    if status == "stopped":
        raise SystemExit(2)
    raise SystemExit(1)

def _skip(job):
    dest = ROOT / job["dest"]
    return (dest / "DONE").exists() or (dest / "STOP").exists()

def _write_eta(samples, remaining_full, remaining_fork):
    mean = sum(samples) / len(samples)
    full_hours = remaining_full * mean / WIDTH / 3600.0
    fork_hours = remaining_fork * mean * (200.0 / 500.0) / WIDTH / 3600.0
    text = "\n".join([
        "# ETA",
        "",
        f"写入时间：{now()}",
        f"前 3 条完整 500 轮的墙钟秒数：{', '.join(f'{v:.1f}' for v in samples)}",
        f"平均 {mean:.1f} 秒/条。并发 {WIDTH}。",
        f"尚未完成的 500 轮 run：{remaining_full}。按这个速度约 {full_hours:.2f} 小时。",
        f"PV-S 还有 {remaining_fork} 条 200 轮。按轮数比例约 {fork_hours:.2f} 小时。",
        "固定步数的 run 比整 epoch 短，这个估计按整 epoch 的速度，偏慢。",
        "若选参落在网格边缘，每个这样的组合再加 2 条，这里还没有计入。",
        "",
    ])
    (OUT / "ETA.md").write_text(text, encoding="utf-8")
    print(text, flush=True)

def run_pool(jobs):
    pending = [dict(job, attempt=int(job.get("attempt", 0))) for job in jobs]
    running = []
    queue = OUT / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    samples = []
    eta_done = (OUT / "ETA.md").exists()
    while pending or running:
        while pending and len(running) < WIDTH:
            job = pending.pop(0)
            if _skip(job):
                print(f"skip {job['run_id']}", flush=True)
                continue
            path = queue / f"{job['run_id']}.json"
            path.write_text(json.dumps(job), encoding="utf-8")
            proc = subprocess.Popen([PY, "-u", str(ROOT / "pv_run.py"), "worker", str(path)], cwd=str(ROOT))
            running.append((proc, job, time.time()))
            print(f"start {job['run_id']}", flush=True)
        if not running:
            break
        still = []
        progressed = False
        for proc, job, started in running:
            rc = proc.poll()
            if rc is None:
                still.append((proc, job, started))
                continue
            progressed = True
            elapsed = time.time() - started
            print(f"exit {job['run_id']} rc={rc} seconds={elapsed:.1f}", flush=True)
            if rc not in (0, 2) and int(job.get("attempt", 0)) == 0:
                dest = ROOT / job["dest"]
                if dest.exists() and not (dest / "STOP").exists():
                    shutil.rmtree(dest, ignore_errors=True)
                job["attempt"] = 1
                pending.append(job)
            elif job.get("block") == "pv1" and int(job.get("end", 500)) == 500 and rc == 0:
                samples.append(elapsed)
            if not eta_done and len(samples) >= 3:
                remaining_full = sum(1 for item in pending if item.get("block") == "pv1")
                remaining_full += sum(1 for proc2, job2, _st in still if job2.get("block") == "pv1")
                remaining_fork = sum(1 for item in pending if item.get("kind") == "pvs")
                remaining_fork += sum(1 for proc2, job2, _st in still if job2.get("kind") == "pvs")
                _write_eta(samples[:3], remaining_full, remaining_fork)
                eta_done = True
        running = still
        if not progressed:
            try:
                running[0][0].wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    print("pool idle", flush=True)

def _fresh_job(server, mode, agg, step, seed, block, digest, protocol_sha=None):
    token = pv.step_token(step)
    run_id = f"{block}_{server}_{mode}_{agg}_{token}_s{seed}"
    return {
        "run_id": run_id,
        "kind": "fresh",
        "block": block,
        "server": server,
        "mode": mode,
        "agg": agg,
        "step": float(step),
        "full_seed": int(seed),
        "end": 500,
        "dest": f"out/preview/{block}/{server}_{mode}_{agg}_{token}_s{seed}",
        "predictions_sha256": digest,
        "protocol_sha256": protocol_sha,
    }

def pv1_jobs(digest):
    jobs = []
    for server, steps in (("fedadam", pv.ADAM_STEPS), ("sgd", pv.SGD_STEPS)):
        for mode, aggs in (("E", pv.E_AGGS), ("F", pv.F_AGGS)):
            for agg in aggs:
                for step in steps:
                    for seed in pv.SEEDS_PV1:
                        jobs.append(_fresh_job(server, mode, agg, step, seed, "pv1", digest))
    return jobs

def pvs_jobs(digest):
    jobs = []
    for op in ("ROTC_r040_p090", "ROTC_r040_p099", "RST_mv", "RST_t"):
        for seed in pv.PVS_SEEDS:
            jobs.append({
                "run_id": f"pvs_{op}_s{seed}",
                "kind": "pvs",
                "block": "pvs",
                "op": op,
                "server": "fedadam",
                "mode": "E",
                "agg": "wmean",
                "step": 0.01,
                "full_seed": int(seed),
                "end": 500,
                "dest": f"out/preview/pvs/{op}_s{seed}",
                "predictions_sha256": digest,
            })
    return jobs

def _window_val(path):
    frame = pd.read_parquet(path, columns=["round", "val_acc"])
    rows = frame[frame["round"].isin(list(range(410, 501, 10)))]
    if len(rows) != 10 or rows["val_acc"].isna().any():
        raise RuntimeError(f"missing val_acc window in {path}")
    return float(rows["val_acc"].mean())

def _metrics_path(server, mode, agg, token, seed):
    return OUT / "pv1" / f"{server}_{mode}_{agg}_{token}_s{seed}" / "metrics.parquet"

def _choose_tokens(server, mode, agg, tokens):
    scored = []
    for token in tokens:
        vals = []
        for seed in pv.SEEDS_PV1:
            path = _metrics_path(server, mode, agg, token, seed)
            if not path.exists():
                raise RuntimeError(f"missing selection run {path}")
            vals.append(_window_val(path))
        scored.append((sum(vals) / len(vals), token, float(token)))
    scored.sort(key=lambda item: (-item[0], item[2]))
    return scored[0][1], scored

def select_and_extend(digest):
    extra = []
    plan = []
    for server, base_steps in (("fedadam", pv.ADAM_STEPS), ("sgd", pv.SGD_STEPS)):
        tokens = [pv.step_token(step) for step in base_steps]
        for mode, aggs in (("E", pv.E_AGGS), ("F", pv.F_AGGS)):
            for agg in aggs:
                chosen, scored = _choose_tokens(server, mode, agg, tokens)
                extend = None
                if chosen == tokens[0]:
                    extend = float(base_steps[0]) / 2.0
                elif chosen == tokens[-1]:
                    extend = float(base_steps[-1]) * 2.0
                extend_token = None if extend is None else pv.step_token(extend)
                plan.append({
                    "server": server,
                    "mode": mode,
                    "agg": agg,
                    "base_tokens": tokens,
                    "chosen_token": chosen,
                    "extend_token": extend_token,
                    "scored": scored,
                })
                if extend is not None:
                    for seed in pv.SEEDS_PV1:
                        extra.append(_fresh_job(server, mode, agg, extend, seed, "pv1", digest))
    (OUT / "selection_base.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return extra

def write_protocol():
    choices = []
    base = json.loads((OUT / "selection_base.json").read_text(encoding="utf-8"))
    for row in base:
        tokens = list(row["base_tokens"])
        if row["extend_token"] is not None:
            tokens.append(row["extend_token"])
        chosen, scored = _choose_tokens(row["server"], row["mode"], row["agg"], tokens)
        choices.append({
            "server": row["server"],
            "mode": row["mode"],
            "agg": row["agg"],
            "step_token": chosen,
            "step": float(chosen),
            "extended": row["extend_token"] is not None,
            "grid_tokens": tokens,
            "val_mean": scored,
        })
    payload = {"written_at": now(), "choices": choices}
    PROTOCOL.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    digest = file_sha256(PROTOCOL)
    PROTOCOL_META.write_text(json.dumps({"sha256": digest, "written_at": now()}, indent=2) + "\n", encoding="utf-8")
    print(f"protocol {digest}", flush=True)
    return digest

def pv3_jobs(pred_digest, protocol_digest):
    payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    jobs = []
    for row in payload["choices"]:
        for seed in pv.SEEDS_PV3:
            jobs.append(_fresh_job(
                row["server"], row["mode"], row["agg"], float(row["step_token"]), seed, "pv3",
                pred_digest, protocol_digest,
            ))
    return jobs

def _tests_passed():
    path = OUT / "tests_report.json"
    if not path.exists():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    return bool(payload.get("pass")) and len(payload.get("results", [])) == 7

def train():
    if not _tests_passed():
        raise SystemExit("unit checks have not all passed")
    digest = _require_predictions()
    jobs = pv1_jobs(digest)
    jobs[3:3] = pvs_jobs(digest)
    run_pool(jobs)
    extra = select_and_extend(digest)
    if extra:
        print(f"edge extension {len(extra)} runs", flush=True)
        run_pool(extra)
    protocol_digest = write_protocol()
    run_pool(pv3_jobs(digest, protocol_digest))
    import pv_report
    pv_report.write_report()

def main():
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "worker":
        worker()
    elif cmd == "train":
        train()
    else:
        raise SystemExit(f"unknown command {cmd}")

if __name__ == "__main__":
    main()
