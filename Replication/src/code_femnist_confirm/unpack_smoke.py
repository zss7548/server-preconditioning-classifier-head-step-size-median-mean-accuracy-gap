import sys

import torch

from agg import aggregate
from model import HEAD, TinyCNN, check_model, param_slices
from server_step import FiniteFault, State, _coord_names, assign_theta, flatten, server_step

def main():
    torch.manual_seed(0)
    model = TinyCNN()
    total, head = check_model(model)
    if (total, head) != (608702, 31806):
        raise SystemExit("parameter count changed")
    slices = param_slices(model)
    if _coord_names("H", slices) != set(HEAD) or _coord_names("R", slices) != {n for n, *_ in slices} - set(HEAD):
        raise SystemExit("partition changed")
    theta = flatten(model)
    copied = theta.clone()
    assign_theta(model, copied)
    if any(p.untyped_storage().data_ptr() == copied.untyped_storage().data_ptr() for p in model.parameters()):
        raise SystemExit("assign shared storage")
    parts = [(f"w{i:02d}", 1, torch.full((8,), float(i))) for i in range(10)]
    if aggregate("umean", parts).shape != (8,):
        raise SystemExit("umean")
    state = State(theta.clone())
    _eff, _summary = server_step(state, torch.ones_like(state.theta) * 1e-4, 0.001, slices, "L")
    if state.t != 1:
        raise SystemExit("moment was not advanced once")
    state = State(torch.zeros(theta.numel()))
    try:
        server_step(state, torch.full_like(state.theta, 1.0e20), 0.001, slices, "C")
        raise SystemExit("overflow was accepted")
    except FiniteFault as exc:
        if exc.stage != "G_SQUARE" or state.t != 0:
            raise SystemExit("overflow was not rejected before commit")
    print("UNPACK_SMOKE_OK")
    return 0

if __name__ == "__main__":
    sys.exit(main())
