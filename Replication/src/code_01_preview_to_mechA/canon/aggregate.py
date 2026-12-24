import torch

def aggregate(parts):
    ordered = sorted(parts, key=lambda item: int(item[0]))
    if not ordered:
        raise RuntimeError("aggregate got no clients")
    n_total = int(sum(int(item[1]) for item in ordered))
    if n_total <= 0:
        raise RuntimeError("aggregate n_total is not positive")
    g = torch.zeros_like(ordered[0][2])
    for _cid, n_j, delta in ordered:
        g = g + delta * (float(n_j) / float(n_total))
    return g
