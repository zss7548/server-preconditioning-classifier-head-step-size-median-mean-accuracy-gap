from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

import pv_lib as pv
from model import load_params
from phaseE_lib import create_vary_model
from skew_partition import load_partition
from train import evaluate

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "skew128"
PRIMARY_EVAL = tuple(range(310, 501, 10))
VAL_TAIL = tuple(range(410, 501, 10))

def _pack(full_seed, partition, include_test):
    if include_test:
        if not (OUT / "TEST_UNLOCK.json").exists():
            raise RuntimeError("test unlock lock is missing")
        os.environ.pop("HEAD_FORBID_TEST", None)
    else:
        os.environ["HEAD_FORBID_TEST"] = "1"
    base = pv.load_base(include_test=include_test)
    val_idx = np.load(PROJECT / "out" / "preview" / "splits" / "val_idx.npy").astype(np.int64)
    clients, _path = load_partition(OUT, full_seed, partition)
    pack = pv.preview_pack(base, val_idx, clients)
    if include_test and not pack.test_loaded:
        raise RuntimeError("test split missing")
    if not include_test and pack.test_loaded:
        raise RuntimeError("test split loaded")
    return pack

def _counts(model, x, y, batch=500):
    loss, acc = evaluate(model, x, y, batch)
    n = int(y.shape[0])
    correct = int(round(float(acc) * n))
    if abs(correct / n - float(acc)) > 1e-6:
        raise RuntimeError("accuracy is not an integer count over n")
    return {"loss": float(loss), "acc": float(acc), "correct": correct, "n": n}

def load_model(blob, device, full_seed):
    model = create_vary_model(device, int(full_seed))
    model.load_state_dict(blob["state_dict"])
    load_params(model, blob["theta"].to(device))
    model.eval()
    return model

def recompute_val(dest, device):
    dest = Path(dest)
    spec = json.loads((dest / "spec.json").read_text(encoding="utf-8"))
    pack = _pack(spec["full_seed"], spec["partition"], include_test=False)
    metrics = {}
    with (dest / "metrics.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            metrics[int(row["round"])] = row
    bad = []
    rows = []
    for rnd in VAL_TAIL:
        path = dest / "eval_states" / f"round_{rnd:04d}.pt"
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = load_model(blob, device, spec["full_seed"])
        got = _counts(model, pack.x_val, pack.y_val)
        old = metrics[rnd]
        if old.get("val_correct") is None or int(old["val_correct"]) != got["correct"]:
            bad.append(f"val correct round {rnd}: log={old.get('val_correct')} recomputed={got['correct']}")
        if abs(float(old["val_acc"]) - got["acc"]) > 1e-7:
            bad.append(f"val acc round {rnd}")
        rows.append({"round": rnd, **got})
    return {"run_id": spec["run_id"], "ok": not bad, "bad": bad, "rows": rows}

def eval_test_run(dest, device):
    dest = Path(dest)
    spec = json.loads((dest / "spec.json").read_text(encoding="utf-8"))
    pack = _pack(spec["full_seed"], spec["partition"], include_test=True)
    out_path = dest / "test_eval.jsonl"
    if out_path.exists():
        out_path.unlink()
    rows = []
    for rnd in PRIMARY_EVAL:
        path = dest / "eval_states" / f"round_{rnd:04d}.pt"
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = load_model(blob, device, spec["full_seed"])
        got = _counts(model, pack.x_test, pack.y_test)
        row = {"round": rnd, "test_loss": got["loss"], "test_acc": got["acc"], "test_correct": got["correct"], "test_n": got["n"]}
        rows.append(row)
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
    return rows
