import torch

from canon.aggregate import aggregate

def _ordered(parts):
    ordered = sorted(parts, key=lambda item: int(item[0]))
    if len(ordered) != 10:
        raise RuntimeError(f"aggregator expected 10 clients, got {len(ordered)}")
    return ordered

def mean(parts, cap=None):
    return aggregate(_ordered(parts))

def coordinate_median(parts, cap=None):
    ordered = _ordered(parts)
    values, _idx = torch.sort(torch.stack([item[2] for item in ordered], dim=0), dim=0)
    return (values[4] + values[5]) * 0.5

def trimmed_mean(parts, cap=None):
    ordered = _ordered(parts)
    values, _idx = torch.sort(torch.stack([item[2] for item in ordered], dim=0), dim=0)
    return values[1:-1].mean(dim=0)

def umean(parts, cap=None):
    ordered = _ordered(parts)
    values = torch.stack([item[2] for item in ordered], dim=0)
    return values.mean(dim=0)

def clip_mean(parts, cap):
    if cap is None:
        raise RuntimeError("clip_mean requires C")
    clipped = []
    for cid, n_j, delta in _ordered(parts):
        norm = torch.linalg.vector_norm(delta, ord=2)
        if float(norm) > float(cap):
            delta = delta * (float(cap) / norm)
        clipped.append((cid, n_j, delta))
    return aggregate(clipped)

AGGREGATORS = {
    "mean": mean,
    "cwmed": coordinate_median,
    "trmean": trimmed_mean,
    "clip": clip_mean,
    "umean": umean,
}

def _stack_ten(parts):
    ordered = _ordered(parts)
    values = torch.stack([item[2] for item in ordered], dim=0)
    counts = torch.tensor([int(item[1]) for item in ordered], dtype=torch.int64, device=values.device)
    if int(counts.min().item()) <= 0:
        raise RuntimeError("aggregator client has no samples")
    return ordered, values, counts

def _kept_tenths(counts_sorted, n_total):
    left = (torch.cumsum(counts_sorted, dim=0) - counts_sorted) * 10
    right = left + counts_sorted * 10
    lo = torch.tensor(int(n_total), dtype=torch.int64, device=counts_sorted.device)
    hi = torch.tensor(9 * int(n_total), dtype=torch.int64, device=counts_sorted.device)
    return torch.clamp(torch.minimum(right, hi) - torch.maximum(left, lo), min=0)

def wtrmean(parts, cap=None):
    _ordered_rows, values, counts = _stack_ten(parts)
    n_total = int(counts.sum().item())
    if int(counts.min().item()) == int(counts.max().item()):
        vals, _idx = torch.sort(values, dim=0)
        return vals[1:-1].mean(dim=0)
    vals, idx = torch.sort(values, dim=0)
    counts_sorted = counts[idx]
    kept = _kept_tenths(counts_sorted, n_total)
    weight = kept.to(dtype=torch.float64)
    if bool((weight.sum(dim=0) <= 0).any().item()):
        raise RuntimeError("wtrmean removed every client on at least one coordinate")
    weighted = (vals.to(dtype=torch.float64) * weight).sum(dim=0) / weight.sum(dim=0)
    return weighted.to(dtype=vals.dtype)

def wcwmed(parts, cap=None):
    _ordered_rows, values, counts = _stack_ten(parts)
    n_total = int(counts.sum().item())
    vals, idx = torch.sort(values, dim=0)
    cum = torch.cumsum(counts[idx], dim=0)
    reached = cum * 2 >= n_total
    if not bool(reached.any(dim=0).all().item()):
        raise RuntimeError("wcwmed cumulative weight never reached 1/2")
    k = reached.to(dtype=torch.int64).argmax(dim=0)
    at = cum.gather(0, k.view(1, -1)).view(-1)
    exact = at * 2 == n_total
    if bool((exact & (k == 9)).any().item()):
        raise RuntimeError("wcwmed exact 1/2 fell on the last client")
    k2 = torch.clamp(k + 1, max=9)
    current = vals.gather(0, k.view(1, -1)).view(-1)
    nxt = vals.gather(0, k2.view(1, -1)).view(-1)
    return torch.where(exact, (current + nxt) * 0.5, current)

def _tau_and_scaled(parts, steps):
    ordered = _ordered(parts)
    n_total = int(sum(int(item[1]) for item in ordered))
    tau = 0.0
    scaled = []
    for cid, n_j, delta in ordered:
        if int(cid) not in steps:
            raise RuntimeError(f"missing a_i for client {cid}")
        a_i = float(steps[int(cid)])
        if not a_i > 0.0:
            raise RuntimeError(f"a_i must be positive, got {a_i}")
        tau += (float(n_j) / float(n_total)) * a_i
        scaled.append((cid, n_j, delta / a_i))
    return tau, scaled

def nova(parts, cap=None, steps=None):
    if steps is None:
        raise RuntimeError("nova requires a_i")
    ordered = _ordered(parts)
    n_total = int(sum(int(item[1]) for item in ordered))
    tau = 0.0
    g = torch.zeros_like(ordered[0][2])
    for cid, n_j, delta in ordered:
        a_i = float(steps[int(cid)])
        if not a_i > 0.0:
            raise RuntimeError(f"a_i must be positive, got {a_i}")
        p_i = float(n_j) / float(n_total)
        tau += p_i * a_i
        g = g + (delta / a_i) * p_i
    return g * tau

def ntrmean(parts, cap=None, steps=None):
    if steps is None:
        raise RuntimeError("ntrmean requires a_i")
    tau, scaled = _tau_and_scaled(parts, steps)
    return wtrmean(scaled) * tau

def ncwmed(parts, cap=None, steps=None):
    if steps is None:
        raise RuntimeError("ncwmed requires a_i")
    tau, scaled = _tau_and_scaled(parts, steps)
    return wcwmed(scaled) * tau

def ctwmean(parts, cap=None):
    _ordered_rows, values, counts = _stack_ten(parts)
    if int(counts.min().item()) == int(counts.max().item()):
        vals, _idx = torch.sort(values, dim=0)
        return vals[1:-1].mean(dim=0)
    vals, idx = torch.sort(values, dim=0)
    tied = (vals[0] == vals[1]) | (vals[-1] == vals[-2])
    if not bool(tied.any().item()):
        kept_counts = counts[idx][1:-1]
        kept_vals = vals[1:-1]
        weight = kept_counts.to(dtype=torch.float64)
        if bool((weight.sum(dim=0) <= 0).any().item()):
            raise RuntimeError("ctwmean removed every client on at least one coordinate")
        weighted = (kept_vals.to(dtype=torch.float64) * weight).sum(dim=0) / weight.sum(dim=0)
        return weighted.to(dtype=vals.dtype)
    lo = values.min(dim=0).values
    hi = values.max(dim=0).values
    same = lo == hi
    is_lo = (values == lo.unsqueeze(0)).to(dtype=torch.float64)
    is_hi = (values == hi.unsqueeze(0)).to(dtype=torch.float64)
    n_lo = is_lo.sum(dim=0).clamp(min=1)
    n_hi = is_hi.sum(dim=0).clamp(min=1)
    r_lo = is_lo / n_lo.unsqueeze(0)
    r_hi = is_hi / n_hi.unsqueeze(0)
    weight = counts.to(dtype=torch.float64).unsqueeze(1) * (1.0 - r_lo - r_hi)
    den = weight.sum(dim=0)
    if bool(((den <= 0) & ~same).any().item()):
        raise RuntimeError("ctwmean kept no weight on at least one coordinate")
    num = (values.to(dtype=torch.float64) * weight).sum(dim=0)
    out = torch.where(same, lo.to(dtype=torch.float64), num / den.clamp(min=1))
    return out.to(dtype=values.dtype)

def nctwmean(parts, cap=None, steps=None):
    if steps is None:
        raise RuntimeError("nctwmean requires a_i")
    tau, scaled = _tau_and_scaled(parts, steps)
    return ctwmean(scaled) * tau
