import json
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

from model import create_initialized_model, flatten_params, load_params
from server import configure_runtime, initial_state
from train import OUT, bootstrap_pack, get_device, one_round, source_fingerprint

def _run_once(pack, cfg, device):
    model = create_initialized_model(device)
    state = initial_state(flatten_params(model), cfg)
    load_params(model, state.theta)
    saved = []
    for r in (1, 2):
        saved.append(one_round(model, pack, cfg, state, r, keep_delta=True))
    return saved

def main():
    configure_runtime()
    cfg, pack, _split = bootstrap_pack()
    device = get_device()
    print(f"A1 device={device}", flush=True)
    first = _run_once(pack, cfg, device)
    second = _run_once(pack, cfg, device)
    n_deltas = 0
    max_abs = 0.0
    for left, right in zip(first, second):
        if left["ids"] != right["ids"]:
            raise SystemExit(f"A1 FAIL client ids {left['ids']} vs {right['ids']}")
        for a, b in zip(left["clients"], right["clients"]):
            if a["client_id"] != b["client_id"] or a["n_samples"] != b["n_samples"]:
                raise SystemExit(f"A1 FAIL client record {a['client_id']}")
            diff = float((a["delta"] - b["delta"]).abs().max().item())
            max_abs = max(max_abs, diff)
            if not torch.equal(a["delta"], b["delta"]):
                raise SystemExit(f"A1 FAIL torch.equal client {a['client_id']} max_abs={diff}")
            n_deltas += 1
    if n_deltas != 20:
        raise SystemExit(f"A1 FAIL expected 20 deltas, got {n_deltas}")
    payload = {
        "pass": True,
        "rounds": 2,
        "n_deltas": n_deltas,
        "torch_equal": True,
        "max_abs": max_abs,
        "fingerprint": source_fingerprint(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "determinism.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"A1 PASS n_deltas={n_deltas} max_abs={max_abs}", flush=True)

if __name__ == "__main__":
    main()
