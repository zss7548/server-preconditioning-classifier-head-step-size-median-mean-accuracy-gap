import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from m6_keys import PRIMARY_LAMBDA

def objective_and_grad(vec, features, labels, lam, n_class):
    n_row, width = features.shape
    weights = vec[: n_class * width].reshape(n_class, width)
    bias = vec[n_class * width :]
    logits = features @ weights.T + bias
    shift = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - shift)
    probs = exp / exp.sum(axis=1, keepdims=True)
    picked = probs[np.arange(n_row), labels]
    loss = float(-np.log(np.maximum(picked, 1e-300)).mean())
    penalty = 0.5 * float(lam) * float(np.square(weights).sum())
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n_row), labels] = 1.0
    dlogits = (probs - one_hot) / float(n_row)
    grad_w = dlogits.T @ features + float(lam) * weights
    grad_b = dlogits.sum(axis=0)
    grad = np.concatenate([grad_w.reshape(-1), grad_b])
    return loss + penalty, grad, loss

def metrics_from_logits(logits, labels):
    n_row = logits.shape[0]
    shift = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - shift)
    log_probs = logits - shift - np.log(exp.sum(axis=1, keepdims=True))
    loss = float(-log_probs[np.arange(n_row), labels].mean())
    acc = float((logits.argmax(axis=1) == labels).mean())
    return loss, acc

def fit_probe(features, labels, lam, max_total=1000):
    from scipy.optimize import minimize

    n_class = 10
    width = features.shape[1]
    vec = np.zeros(n_class * width + n_class, dtype=np.float64)
    total = 0
    success = False
    message = ""
    first_budget = 300
    while total < max_total and not success:
        budget = first_budget if total == 0 else max_total - total
        result = minimize(
            lambda current: objective_and_grad(current, features, labels, lam, n_class)[:2],
            vec,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(budget), "gtol": 1e-7, "ftol": 1e-12},
        )
        vec = np.asarray(result.x, dtype=np.float64)
        gained = int(result.nit)
        total += gained
        success = bool(result.success)
        message = str(result.message)
        if not success and (gained <= 0 or total >= max_total):
            break
    value, grad, train_ce = objective_and_grad(vec, features, labels, lam, n_class)
    weights = vec[: n_class * width].reshape(n_class, width)
    bias = vec[n_class * width :]
    train_loss, train_acc = metrics_from_logits(features @ weights.T + bias, labels)
    return {
        "success": success,
        "iterations": total,
        "grad_inf": float(np.max(np.abs(grad))),
        "objective": float(value),
        "train_ce": float(train_ce),
        "train_acc": train_acc,
        "message": message,
        "weights": weights,
        "bias": bias,
    }

def _standardize(train_x, val_x):
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0, ddof=0)
    near = int(np.sum(std < 1e-6))
    scale = np.maximum(std, 1e-6)
    return (train_x - mean) / scale, (val_x - mean) / scale, near

def extract_features(model, images, batch_size=500):
    import torch
    from train import make_loader

    model.eval()
    captured = []
    logits_chunks = []

    def hook(_module, inputs):
        captured.append(inputs[0].detach())

    handle = model.fc2.register_forward_pre_hook(hook)
    device = next(model.parameters()).device
    with torch.no_grad():
        for xb, _yb in make_loader(images, torch.zeros(images.shape[0], dtype=torch.long), batch_size):
            logits_chunks.append(model(xb.to(device)).detach().cpu())
    handle.remove()
    features = torch.cat(captured, dim=0).cpu()
    batch_err = 0.0
    offset = 0
    with torch.no_grad():
        for logits in logits_chunks:
            width = int(logits.shape[0])
            piece = features[offset:offset + width].to(device)
            manual = model.fc2(piece).detach().cpu()
            batch_err = max(batch_err, float((manual - logits).abs().max().item()))
            offset += width
    if batch_err != 0.0 or offset != int(features.shape[0]):
        raise RuntimeError(f"fc2 input does not reproduce the batch logits, max abs {batch_err}")
    return features.numpy().astype(np.float64), batch_err

def native_val(model, pack):
    from train import evaluate

    return evaluate(model, pack.x_val, pack.y_val, 500)

def load_model(snapshot, device):
    import torch
    from model import SmallCNN

    blob = torch.load(snapshot, map_location="cpu", weights_only=False)
    model = SmallCNN().to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob

def run_saved_probe(snapshot, pack, lam_list, device):
    import torch

    torch.set_num_threads(4)
    model, blob = load_model(snapshot, device)
    native_loss, native_acc = native_val(model, pack)
    train_raw, train_err = extract_features(model, pack.x_pool)
    val_raw, val_err = extract_features(model, pack.x_val)
    y_train = pack.y_pool.numpy().astype(np.int64)
    y_val = pack.y_val.numpy().astype(np.int64)
    if train_raw.shape != (45000, 128) or val_raw.shape != (5000, 128):
        raise RuntimeError(f"unexpected feature shape {train_raw.shape} {val_raw.shape}")
    if max(train_err, val_err) != 0.0:
        raise RuntimeError(f"fc2(features) disagrees with forward logits by {max(train_err, val_err)}")
    train_x, val_x, near = _standardize(train_raw, val_raw)
    rows = []
    for lam in lam_list:
        fitted = fit_probe(train_x, y_train, float(lam))
        val_loss, val_acc = metrics_from_logits(val_x @ fitted["weights"].T + fitted["bias"], y_val)
        rows.append({
            "round": int(blob["round"]),
            "run_id": blob["run_id"],
            "lambda": format(lam, "f"),
            "primary": format(lam, "f") == format(PRIMARY_LAMBDA, "f"),
            "success": fitted["success"],
            "iterations": fitted["iterations"],
            "grad_inf": fitted["grad_inf"],
            "objective": fitted["objective"],
            "train_ce": fitted["train_ce"],
            "train_acc": fitted["train_acc"],
            "val_ce": val_loss,
            "val_acc": val_acc,
            "native_val_loss": native_loss,
            "native_val_acc": native_acc,
            "logit_max_abs": max(train_err, val_err),
            "near_constant_dims": near,
            "n_train": 45000,
            "n_val": 5000,
            "message": fitted["message"],
            "snapshot_sha256": blob["sha256"],
        })
    return rows

def probe_plan_rows():
    from m6_keys import AGGS, SEEDS, dev_run_id, replay_run_id

    groups = [
        ("L1", "replay-or-m4", "1.00", "normal"),
        ("L0.0625", "replay", "0.0625", "normal"),
        ("L0.03125", "dev", "0.03125", "normal"),
        ("L0.015625", "dev", "0.015625", "normal"),
        ("SF", "dev", "0", "sf"),
        ("FF", "dev", "0", "ff"),
    ]
    jobs = []
    for _name, _kind, gamma, freeze in groups:
        for agg in AGGS:
            for seed in SEEDS:
                if freeze == "normal" and gamma == "0.0625":
                    run_id = replay_run_id(agg, gamma, seed)
                elif freeze == "normal" and gamma == "1.00":
                    run_id = f"m4_L_{agg}_g1.00_s{seed}"
                else:
                    run_id = dev_run_id("L", agg, gamma, seed, freeze)
                jobs.append({"group": _name, "run_id": run_id, "agg": agg, "seed": seed, "gamma": gamma, "freeze_mode": freeze})
    if len(jobs) != 24:
        raise RuntimeError(f"probe plan has {len(jobs)} endpoints")
    return jobs

def _snapshot_path(item, rnd):
    import m6_run as runner
    from m6_keys import dev_run_id, replay_run_id

    if item["gamma"] == "1.00":
        replay = runner.OUT / "replay" / replay_run_id(item["agg"], "1.00", item["seed"]) / "checkpoints" / f"round_{rnd:04d}.pt"
        reuse = runner.OUT / "reuse_l1" / f"dev_L_{item['agg']}_g1.00_s{item['seed']}" / "checkpoints" / f"round_{rnd:04d}.pt"
        if replay.exists():
            return replay
        if rnd == 500 and reuse.exists():
            return reuse
        return None
    if item["gamma"] == "0.0625":
        path = runner.OUT / "replay" / replay_run_id(item["agg"], "0.0625", item["seed"]) / "checkpoints" / f"round_{rnd:04d}.pt"
        return path if path.exists() else None
    run_id = dev_run_id("L", item["agg"], item["gamma"], item["seed"], item["freeze_mode"])
    path = runner.OUT / "dev" / run_id / "checkpoints" / f"round_{rnd:04d}.pt"
    return path if path.exists() else None

def execute_probes(blocked=None):
    import torch
    from decimal import Decimal
    import m6_run as runner
    from m6_keys import LAMBDAS, PRIMARY_LAMBDA
    from train import configure_runtime, get_device

    blocked = set(blocked or [])
    os.environ["HEAD_FORBID_TEST"] = "1"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    configure_runtime()
    torch.set_num_threads(4)
    device = get_device()
    dest = runner.OUT / "probe_results.jsonl"
    done = set()
    if dest.exists():
        for line in dest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["run_id"], int(row["round"]), row["lambda"]))
    packs = {}
    for item in probe_plan_rows():
        identity = replay_identity(item)
        if identity in blocked:
            runner.log(f"probe skip blocked {identity}")
            continue
        for rnd in (100, 300, 500):
            path = _snapshot_path(item, rnd)
            if path is None:
                continue
            lambdas = LAMBDAS if rnd == 500 else (PRIMARY_LAMBDA,)
            identity = path_run_id(path)
            pending = [lam for lam in lambdas if (identity, rnd, format(lam, "f")) not in done]
            if not pending:
                continue
            if item["seed"] not in packs:
                packs[item["seed"]] = runner._load_pack(item["seed"])
            runner.log(f"probe {path.parent.parent.name} round {rnd}")
            for row in run_saved_probe(path, packs[item["seed"]], pending, device):
                row["group"] = item["group"]
                row["agg"] = item["agg"]
                row["full_seed"] = item["seed"]
                row["gamma"] = item["gamma"]
                row["freeze_mode"] = item["freeze_mode"]
                with dest.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                done.add((row["run_id"], int(row["round"]), row["lambda"]))

def replay_identity(item):
    from m6_keys import replay_run_id

    if item["gamma"] in ("0.0625", "1.00") and item["freeze_mode"] == "normal":
        return replay_run_id(item["agg"], item["gamma"], item["seed"])
    return ""

def path_run_id(path):
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob["run_id"]
