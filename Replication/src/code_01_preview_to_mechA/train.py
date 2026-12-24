import hashlib
import json
import os
import subprocess
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import OUT, ROOT, assert_spec, load_config, prepare_pack
from derive import derive
from model import create_initialized_model, flatten_params, load_params
from server import configure_runtime, fedadam_step, initial_state

LOCAL_LR = 0.01
LOCAL_MOMENTUM = 0.0
LOCAL_DAMPENING = 0.0
LOCAL_WEIGHT_DECAY = 0.0
LOCAL_NESTEROV = False

ROUND_COLS = [
    "round",
    "norm_g",
    "norm_theta_step",
    "eff_step_norm",
    "eq_p10",
    "eq_p50",
    "eq_p90",
    "eq_p99",
    "probe_loss",
    "probe_acc",
    "test_acc",
]
CLIENT_COLS = ["round", "client_id", "n_samples", "norm_delta"]
SOURCE_FILES = ["derive.py", "data.py", "model.py", "server.py", "train.py"]

def source_fingerprint() -> str:
    h = hashlib.sha256()
    for name in SOURCE_FILES:
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def git_hash():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None

def write_config_json(cfg, device):
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": cfg,
        "git_hash": git_hash(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "numpy": np.__version__,
        "python": sys.version,
    }
    with open(OUT / "config.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

def require_determinism():
    path = OUT / "determinism.json"
    if not path.exists():
        raise SystemExit("A1 missing: run check_determinism.py before train.py")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if not rec.get("pass") or not rec.get("torch_equal"):
        raise SystemExit("A1 did not pass")
    if rec.get("fingerprint") != source_fingerprint():
        raise SystemExit("training sources changed after A1; rerun check_determinism.py")

def make_loader(x, y, batch_size):
    return DataLoader(
        TensorDataset(x, y),
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=False,
    )

def l2(t) -> float:
    return float(torch.linalg.vector_norm(t.detach(), ord=2).item())

def spatial_quantiles(eff):
    values = eff.detach().abs().float().cpu().numpy()
    q = np.quantile(values, [0.1, 0.5, 0.9, 0.99])
    return [float(v) for v in q]

def sample_clients(round_idx, cfg):
    n_clients = int(cfg["split"]["n_clients"])
    k = int(cfg["server"]["clients_per_round"])
    picked = np.random.default_rng(derive("client_sample", int(round_idx))).choice(
        n_clients, size=k, replace=False
    )
    ids = sorted(int(i) for i in picked)
    if len(ids) != k or len(set(ids)) != k:
        raise RuntimeError("client sample is not 10 unique ids")
    return ids

def local_train(model, pack, cid, round_idx, cfg):
    model.train()
    idx_all = pack.clients[int(cid)]
    n = int(idx_all.shape[0])
    batch_size = int(cfg["local"]["batch_size"])
    epochs = int(cfg["local"]["epochs"])
    opt = torch.optim.SGD(
        model.parameters(),
        lr=LOCAL_LR,
        momentum=LOCAL_MOMENTUM,
        dampening=LOCAL_DAMPENING,
        weight_decay=LOCAL_WEIGHT_DECAY,
        nesterov=LOCAL_NESTEROV,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    device = next(model.parameters()).device
    for _epoch in range(epochs):
        order = np.random.default_rng(derive("local_order", int(round_idx), int(cid))).permutation(n)
        chosen = idx_all[order]
        xs = pack.x_pool[torch.from_numpy(chosen)]
        ys = pack.y_pool[torch.from_numpy(chosen)]
        for xb, yb in make_loader(xs, ys, batch_size):
            xb = xb.to(device, non_blocking=False)
            yb = yb.to(device, non_blocking=False)
            opt.zero_grad(set_to_none=False)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.zero_grad(set_to_none=True)
    return n

def evaluate(model, x, y, batch_size):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    correct = torch.zeros((), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    seen = 0
    with torch.no_grad():
        for xb, yb in make_loader(x, y, batch_size):
            xb = xb.to(device, non_blocking=False)
            yb = yb.to(device, non_blocking=False)
            logits = model(xb)
            total_loss = total_loss + loss_fn(logits, yb)
            correct = correct + (logits.argmax(dim=1) == yb).to(torch.float32).sum()
            seen += int(yb.shape[0])
    if was_training:
        model.train()
    if seen != int(y.shape[0]):
        raise RuntimeError(f"eval saw {seen} rows, expected {int(y.shape[0])}")
    n = float(seen)
    return float((total_loss / n).item()), float((correct / n).item())

def one_round(model, pack, cfg, state, round_idx, keep_delta=False):
    ids = sample_clients(round_idx, cfg)
    parts = []
    for cid in ids:
        load_params(model, state.theta)
        n_j = local_train(model, pack, cid, round_idx, cfg)
        local = flatten_params(model)
        delta = local - state.theta
        rec = {
            "client_id": int(cid),
            "n_samples": int(n_j),
            "norm_delta": l2(delta),
        }
        if keep_delta:
            rec["delta"] = delta.detach().cpu().clone()
        parts.append((cid, n_j, delta, rec))
    n_total = int(sum(p[1] for p in parts))
    g = torch.zeros_like(state.theta)
    for _cid, n_j, delta, _rec in parts:
        g = g + delta * (float(n_j) / float(n_total))
    eff, theta_before = fedadam_step(state, g)
    norm_eff = l2(eff)
    norm_step = l2(state.theta - theta_before)
    err = abs(norm_eff - norm_step)
    if not err < 1e-6:
        raise AssertionError(
            f"A2 failed at round {round_idx}: ||dtheta||={norm_step} ||eff||={norm_eff} err={err}"
        )
    load_params(model, state.theta)
    return {
        "ids": ids,
        "clients": [p[3] for p in parts],
        "g": g.detach(),
        "eff": eff.detach(),
        "norm_g": l2(g),
        "norm_theta_step": norm_step,
        "eff_step_norm": norm_eff,
        "a2_err": err,
        "eq": spatial_quantiles(eff),
        "n_total": n_total,
    }

def should_store_trace(round_idx, cfg) -> bool:
    lo, hi = cfg["trace"]["full_rounds"]
    if lo <= round_idx <= hi:
        return True
    step = int(cfg["trace"]["sparse_step"])
    return round_idx > hi and round_idx % step == 0

def cpu_f32(t):
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous()

def empty_trace():
    return {"g": {}, "m": {}, "v": {}, "eff": {}}

def blank_round_row(round_idx, probe_loss, probe_acc):
    return {
        "round": int(round_idx),
        "norm_g": None,
        "norm_theta_step": None,
        "eff_step_norm": None,
        "eq_p10": None,
        "eq_p50": None,
        "eq_p90": None,
        "eq_p99": None,
        "probe_loss": probe_loss,
        "probe_acc": probe_acc,
        "test_acc": None,
    }

def save_snapshot(state, cfg, round_idx):
    path = OUT / "fork" / "snapshot.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if int(state.t) != int(round_idx):
        raise RuntimeError(f"snapshot t {state.t} != round {round_idx}")
    torch.save(
        {
            "theta": cpu_f32(state.theta),
            "m": cpu_f32(state.m),
            "v": cpu_f32(state.v),
            "t": int(state.t),
            "round": int(round_idx),
            "config": cfg,
        },
        path,
    )

def save_resume(payload):
    path = OUT / "resume.pt"
    tmp = OUT / "resume.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)

def training_complete() -> bool:
    rounds = OUT / "rounds.parquet"
    clients = OUT / "clients.parquet"
    trace = OUT / "trace.pt"
    if not (rounds.exists() and clients.exists() and trace.exists()):
        return False
    import pandas as pd

    df = pd.read_parquet(rounds)
    have = set(int(r) for r in df["round"])
    return 0 in have and 600 in have

def bootstrap_pack():
    cfg = load_config()
    assert_spec(cfg)
    for r, expect in [(1, True), (100, True), (101, False), (110, True), (115, False), (600, True)]:
        if should_store_trace(r, cfg) != expect:
            raise RuntimeError(f"trace rule mismatch at round {r}")
    pack, split = prepare_pack(cfg)
    print(
        f"split verified min={min(split['counts'])} sum={sum(split['counts'])} moved={split['moved']}",
        flush=True,
    )
    return cfg, pack, split

def run_segment(
    model,
    pack,
    cfg,
    state,
    start,
    end,
    round_rows,
    client_rows,
    trace,
    *,
    write_snapshot,
    capture_v_rounds,
    captured,
    log,
    log_prefix,
):
    max_a2 = 0.0
    for r in range(int(start), int(end) + 1):
        t0 = time.perf_counter()
        stats = one_round(model, pack, cfg, state, r, keep_delta=False)
        probe_loss, probe_acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
        test_acc = None
        if r % int(cfg["eval"]["test_every"]) == 0:
            _test_loss, test_acc = evaluate(model, pack.x_test, pack.y_test, cfg["eval"]["test_batch"])
        eq = stats["eq"]
        round_rows.append(
            {
                "round": int(r),
                "norm_g": stats["norm_g"],
                "norm_theta_step": stats["norm_theta_step"],
                "eff_step_norm": stats["eff_step_norm"],
                "eq_p10": eq[0],
                "eq_p50": eq[1],
                "eq_p90": eq[2],
                "eq_p99": eq[3],
                "probe_loss": probe_loss,
                "probe_acc": probe_acc,
                "test_acc": test_acc,
            }
        )
        for rec in stats["clients"]:
            client_rows.append(
                {
                    "round": int(r),
                    "client_id": rec["client_id"],
                    "n_samples": rec["n_samples"],
                    "norm_delta": rec["norm_delta"],
                }
            )
        if trace is not None and should_store_trace(r, cfg):
            trace["g"][r] = cpu_f32(stats["g"])
            trace["m"][r] = cpu_f32(state.m)
            trace["v"][r] = cpu_f32(state.v)
            trace["eff"][r] = cpu_f32(stats["eff"])
        if write_snapshot and r == int(cfg["fork"]["at_round"]):
            save_snapshot(state, cfg, r)
        if r in capture_v_rounds:
            captured[r] = cpu_f32(state.v)
        max_a2 = max(max_a2, stats["a2_err"])
        dt = time.perf_counter() - t0
        test_txt = "" if test_acc is None else f" test_acc={test_acc:.4f}"
        log(
            f"{log_prefix}round {r} probe_loss={probe_loss:.6f} probe_acc={probe_acc:.4f}"
            f"{test_txt} eff={stats['eff_step_norm']:.6e} a2={stats['a2_err']:.3e} {dt:.2f}s"
        )
    return max_a2

def _resume_payload(state, round_rows, client_rows, trace, next_round, captured):
    return {
        "next_round": int(next_round),
        "theta": cpu_f32(state.theta),
        "m": cpu_f32(state.m),
        "v": cpu_f32(state.v),
        "t": int(state.t),
        "tau": float(state.tau),
        "bias_correction": bool(state.bias_correction),
        "round_rows": round_rows,
        "client_rows": client_rows,
        "trace": trace,
        "v_301": captured.get(301),
    }

def load_resume(cfg, device):
    ckpt = torch.load(OUT / "resume.pt", map_location="cpu", weights_only=False)
    if abs(float(ckpt["tau"]) - float(cfg["server"]["tau"])) > 0:
        raise RuntimeError("resume tau does not match config")
    if bool(ckpt["bias_correction"]) is not True:
        raise RuntimeError("resume bias_correction is not the main-run value")
    state = initial_state(ckpt["theta"].to(device=device, dtype=torch.float32), cfg)
    state.m = ckpt["m"].to(device=device, dtype=torch.float32)
    state.v = ckpt["v"].to(device=device, dtype=torch.float32)
    state.t = int(ckpt["t"])
    captured = {}
    if ckpt.get("v_301") is not None:
        captured[301] = ckpt["v_301"]
    return state, ckpt["round_rows"], ckpt["client_rows"], ckpt["trace"], int(ckpt["next_round"]), captured

def finalize(round_rows, client_rows, trace, log):
    from analysis import write_client_table, write_main_artifacts, write_round_table

    write_round_table(round_rows, OUT / "rounds.parquet")
    write_client_table(client_rows, OUT / "clients.parquet")
    torch.save(trace, OUT / "trace.pt")
    write_main_artifacts()
    resume = OUT / "resume.pt"
    if resume.exists():
        resume.unlink()
    log("main artifacts written")

def main():
    configure_runtime()
    require_determinism()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fork").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    if training_complete():
        from analysis import write_main_artifacts

        write_main_artifacts()
        print("training already complete; refreshed main artifacts", flush=True)
        return
    cfg, pack, _split = bootstrap_pack()
    device = get_device()
    write_config_json(cfg, device)
    model = create_initialized_model(device)
    n_param = int(flatten_params(model).numel())
    resume_path = OUT / "resume.pt"
    fresh = not resume_path.exists()
    log_f = open(OUT / "train.log", "w" if fresh else "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"device={device} params={n_param} buffers={len(list(model.buffers()))}")
    if len(list(model.buffers())) != 0:
        raise RuntimeError("A3: model has buffers")
    captured = {}
    if fresh:
        state = initial_state(flatten_params(model), cfg)
        load_params(model, state.theta)
        if state.m.shape != state.theta.shape or state.v.shape != state.theta.shape:
            raise RuntimeError("A3: m/v do not match theta")
        probe_loss, probe_acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
        round_rows = [blank_round_row(0, probe_loss, probe_acc)]
        client_rows = []
        trace = empty_trace()
        next_round = 1
        log(f"round 0 probe_loss={probe_loss:.6f} probe_acc={probe_acc:.4f}")
    else:
        state, round_rows, client_rows, trace, next_round, captured = load_resume(cfg, device)
        load_params(model, state.theta)
        log(f"resume next_round={next_round} t={state.t}")
    end = int(cfg["server"]["rounds"])
    if next_round <= end:
        rounds_before = len(round_rows)

        def on_boundary(r):
            if r % 25 == 0 or r in (int(cfg["fork"]["at_round"]), 301, end):
                save_resume(_resume_payload(state, round_rows, client_rows, trace, r + 1, captured))
                log(f"resume saved at round {r}")

        max_a2 = 0.0
        for r in range(next_round, end + 1):
            max_a2 = max(
                max_a2,
                run_segment(
                    model,
                    pack,
                    cfg,
                    state,
                    r,
                    r,
                    round_rows,
                    client_rows,
                    trace,
                    write_snapshot=True,
                    capture_v_rounds={301},
                    captured=captured,
                    log=log,
                    log_prefix="",
                ),
            )
            if r == 301 and 301 in captured:
                torch.save(captured[301], OUT / "fork" / "v_301.pt")
            on_boundary(r)
        if len(round_rows) - rounds_before != end - next_round + 1:
            raise RuntimeError("round row count drifted")
        log(f"max A2 abs err={max_a2:.3e}")
    if int(state.t) != end:
        raise RuntimeError(f"finished with t={state.t}, expected {end}")
    v_path = OUT / "fork" / "v_301.pt"
    if not v_path.exists():
        if 301 not in captured:
            raise RuntimeError("missing v after round 301")
        torch.save(captured[301], v_path)
    finalize(round_rows, client_rows, trace, log)
    log_f.close()

if __name__ == "__main__":
    main()
