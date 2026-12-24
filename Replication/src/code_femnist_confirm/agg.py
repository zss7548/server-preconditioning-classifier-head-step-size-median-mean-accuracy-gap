import torch

def _ordered(parts):
    ordered = sorted(parts, key=lambda item: str(item[0]))
    if len(ordered) != 10:
        raise RuntimeError(f"aggregator expected 10 clients, got {len(ordered)}")
    return ordered

def umean(parts):
    ordered = _ordered(parts)
    values = torch.stack([item[2] for item in ordered], dim=0)
    return values.mean(dim=0)

def coordinate_median(parts):
    ordered = _ordered(parts)
    values, _idx = torch.sort(torch.stack([item[2] for item in ordered], dim=0), dim=0)
    return (values[4] + values[5]) * 0.5

def aggregate(kind, parts):
    if kind == "umean":
        return umean(parts)
    if kind == "cwmed":
        return coordinate_median(parts)
    raise RuntimeError(kind)
