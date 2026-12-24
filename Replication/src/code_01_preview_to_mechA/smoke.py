import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np

import mechA_lib as mech
import pv_lib as pv
from server import configure_runtime
from train import get_device

def main():
    configure_runtime()
    device = get_device()
    base = pv.load_base()
    val_idx = pv.build_val_idx(base["y_numpy"])
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    y_pool = base["y_numpy"][np.flatnonzero(pool).astype(np.int64)]
    clients, _moved = pv.build_partition(y_pool, 7301)
    pack = pv.preview_pack(base, val_idx, clients)
    spec = {
        "run_id": "smoke",
        "server": "S0",
        "agg": "umean",
        "step": 1.0,
        "full_seed": 7301,
        "end": 2,
        "phase": "confirm",
    }
    rows, _clients, _rounds, _denoms, _layers, _ties = mech.run_mecha(spec, pack, device, record_diag=False)
    for row in rows:
        if int(row["round"]) > 0:
            print(f"probe round {int(row['round'])} {float(row['probe_loss']):.8f}", flush=True)
    print("SMOKE_OK", flush=True)

if __name__ == "__main__":
    main()
