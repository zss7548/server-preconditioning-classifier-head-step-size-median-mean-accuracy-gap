import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import json

import hashlib
from pathlib import Path

import pandas as pd
import torch

import train as train_mod
from canon.aggregate import aggregate
from data import ROOT, load_config, prepare_pack
from exp_c import _install_sampler
from model import create_initialized_model, flatten_params, load_params
from phase_record import append_record, assert_phase_dir, output_entry, script_sha256
from server import configure_runtime, fedadam_step, initial_state
from train import evaluate, get_device, local_train

DEST = ROOT / "out" / "phaseA" / "canon"

def _one(tag, pack, cfg, device):
    _install_sampler(2026)
    model = create_initialized_model(device)
    state = initial_state(flatten_params(model), cfg)
    load_params(model, state.theta)
    rows = []
    probe_loss, probe_acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
    rows.append({"round": 0, "probe_loss": probe_loss, "probe_acc": probe_acc, "test_acc": None, "norm_eff": None})
    for rnd in range(1, 51):
        ids = train_mod.sample_clients(rnd, cfg)
        parts = []
        for cid in ids:
            load_params(model, state.theta)
            n_j = local_train(model, pack, cid, rnd, cfg)
            delta = flatten_params(model) - state.theta
            parts.append((cid, n_j, delta))
        g = aggregate(parts)
        eff, theta_before = fedadam_step(state, g)
        load_params(model, state.theta)
        probe_loss, probe_acc = evaluate(model, pack.x_probe, pack.y_probe, cfg["eval"]["probe_batch"])
        test_acc = None
        if rnd % int(cfg["eval"]["test_every"]) == 0:
            _loss, test_acc = evaluate(model, pack.x_test, pack.y_test, cfg["eval"]["test_batch"])
        rows.append(
            {
                "round": rnd,
                "probe_loss": probe_loss,
                "probe_acc": probe_acc,
                "test_acc": test_acc,
                "norm_eff": float(torch.linalg.vector_norm(eff).item()),
            }
        )
        if rnd % 10 == 0:
            print(f"{tag} round {rnd} probe_loss={probe_loss:.6f}", flush=True)
    theta = flatten_params(model).detach().cpu().contiguous()
    return rows, theta

def _sha(tensor) -> str:
    raw = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()

def _first_diff(left, right):
    for a, b in zip(left, right):
        if a["probe_loss"] != b["probe_loss"] or a["test_acc"] != b["test_acc"]:
            return int(a["round"])
    return None

def _against_exp1(rows):
    log_map = {}
    for line in (ROOT / "out" / "exp1" / "train.log").read_text(encoding="utf-8").splitlines():
        if "probe_loss=" not in line or "round " not in line:
            continue
        head, _rest = line.split("probe_loss=", 1)
        rnd = int(head.strip().split()[-1])
        loss_tok = line.split("probe_loss=", 1)[1].split()[0]
        acc_tok = None
        if "test_acc=" in line:
            acc_tok = line.split("test_acc=", 1)[1].split()[0]
        log_map[rnd] = (loss_tok, acc_tok)
    stored = pd.read_parquet(ROOT / "out" / "exp1" / "rounds.parquet")
    stored_loss = {int(r): float(v) for r, v in zip(stored["round"], stored["probe_loss"])}
    report = {"first_diff_round": None, "max_abs_probe": 0.0, "log_string_mismatch_round": None}
    for row in rows:
        rnd = int(row["round"])
        if rnd not in stored_loss:
            continue
        gap = abs(row["probe_loss"] - stored_loss[rnd])
        if gap > report["max_abs_probe"]:
            report["max_abs_probe"] = gap
        if row["probe_loss"] != stored_loss[rnd] and report["first_diff_round"] is None:
            report["first_diff_round"] = rnd
        tok, acc_tok = log_map.get(rnd, (None, None))
        if tok is not None and f"{row['probe_loss']:.6f}" != tok and report["log_string_mismatch_round"] is None:
            report["log_string_mismatch_round"] = rnd
        if acc_tok is not None and row["test_acc"] is not None and f"{row['test_acc']:.4f}" != acc_tok:
            if report["log_string_mismatch_round"] is None:
                report["log_string_mismatch_round"] = rnd
    return report

def main():
    assert_phase_dir(DEST)
    DEST.mkdir(parents=True, exist_ok=True)
    configure_runtime()
    cfg = load_config()
    pack, _split = prepare_pack(cfg)
    device = get_device()
    print(f"canon device={device}", flush=True)
    first_rows, first_theta = _one("run1", pack, cfg, device)
    second_rows, second_theta = _one("run2", pack, cfg, device)
    bitwise = _first_diff(first_rows, second_rows) is None and torch.equal(first_theta, second_theta)
    payload = {
        "bitwise_pair": bitwise,
        "first_diff_round_between_runs": _first_diff(first_rows, second_rows),
        "theta_sha256_run1": _sha(first_theta),
        "theta_sha256_run2": _sha(second_theta),
        "against_exp1": _against_exp1(first_rows),
        "aggregate": "clients sorted by id, float32, weight n_j/sum n_j; canon/aggregate.py",
        "server_step": "server.fedadam_step",
    }
    frame = pd.DataFrame(first_rows)
    frame.to_parquet(DEST / "run1.parquet", index=False)
    pd.DataFrame(second_rows).to_parquet(DEST / "run2.parquet", index=False)
    (DEST / "canon50.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    if not bitwise:
        raise SystemExit("canon pair is not bitwise identical")
    append_record(
        "phaseA",
        {
            "run_id": "canon50",
            "phase": "A4",
            "script": "canon/replay50.py",
            "script_sha256": script_sha256(Path(__file__).resolve()),
            "config": cfg,
            "seed": 2026,
            "round_start": 0,
            "round_end": 50,
            "outputs": [output_entry(DEST / "run1.parquet", len(first_rows)), output_entry(DEST / "canon50.json")],
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "start_time": None,
            "end_time": None,
            "status": "ok" if bitwise else "bitwise_fail",
        },
    )

if __name__ == "__main__":
    main()
