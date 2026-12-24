import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aggregators import ctwmean, nctwmean, trimmed_mean, wcwmed, wtrmean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fix1"
SEED = 20261202

def oracle_wtrmean(values, counts):
    paired = sorted((float(v), int(c), i) for i, (v, c) in enumerate(zip(values, counts)))
    total = sum(Fraction(c) for _v, c, _i in paired)
    lo = total / 10
    hi = 9 * total / 10
    cursor = Fraction(0)
    acc = 0.0
    mass = Fraction(0)
    for value, count, _i in paired:
        left = cursor
        right = cursor + Fraction(count)
        keep = min(right, hi) - max(left, lo)
        if keep > 0:
            acc += float(keep) * value
            mass += keep
        cursor = right
    if mass <= 0:
        raise RuntimeError("oracle_wtrmean kept no mass")
    return acc / float(mass)

def oracle_wcwmed(values, counts):
    paired = sorted((float(v), int(c), i) for i, (v, c) in enumerate(zip(values, counts)))
    total = sum(Fraction(c) for _v, c, _i in paired)
    half = total / 2
    cum = Fraction(0)
    for index, (value, count, _i) in enumerate(paired):
        cum += count
        if cum > half:
            return value
        if cum == half:
            return 0.5 * (value + paired[index + 1][0])
    raise RuntimeError("oracle_wcwmed did not reach half")

def oracle_ctwmean_ties(values, counts):
    vals = [float(v) for v in values]
    cts = [int(c) for c in counts]
    lo = min(vals)
    hi = max(vals)
    if lo == hi:
        return lo
    g_lo = [i for i, value in enumerate(vals) if value == lo]
    g_hi = [i for i, value in enumerate(vals) if value == hi]
    acc = Fraction(0)
    mass = Fraction(0)
    for i, (value, count) in enumerate(zip(vals, cts)):
        r_lo = Fraction(1, len(g_lo)) if i in g_lo else Fraction(0)
        r_hi = Fraction(1, len(g_hi)) if i in g_hi else Fraction(0)
        weight = Fraction(count) * (1 - r_lo - r_hi)
        acc += weight * Fraction(value)
        mass += weight
    if mass <= 0:
        raise RuntimeError("oracle_ctwmean_ties kept no mass")
    return float(acc / mass)

def oracle_ctwmean(values, counts):
    paired = sorted((float(v), int(c), i) for i, (v, c) in enumerate(zip(values, counts)))
    kept = paired[1:-1]
    mass = sum(Fraction(c) for _v, c, _i in kept)
    acc = sum(float(c) * v for v, c, _i in kept)
    return acc / float(mass)

def _v1_ordered(parts):
    ordered = sorted(parts, key=lambda item: int(item[0]))
    if len(ordered) != 10:
        raise RuntimeError(f"aggregator expected 10 clients, got {len(ordered)}")
    return ordered

def _v1_stack_ten(parts):
    ordered = _v1_ordered(parts)
    values = torch.stack([item[2] for item in ordered], dim=0)
    counts = torch.tensor([int(item[1]) for item in ordered], dtype=torch.int64, device=values.device)
    if int(counts.min().item()) <= 0:
        raise RuntimeError("aggregator client has no samples")
    return ordered, values, counts

def _v1_kept_tenths(counts_sorted, n_total):
    left = (torch.cumsum(counts_sorted, dim=0) - counts_sorted) * 10
    right = left + counts_sorted * 10
    lo = torch.tensor(int(n_total), dtype=torch.int64, device=counts_sorted.device)
    hi = torch.tensor(9 * int(n_total), dtype=torch.int64, device=counts_sorted.device)
    return torch.clamp(torch.minimum(right, hi) - torch.maximum(left, lo), min=0)

def _wtrmean_v1_reference(parts, cap=None):
    _ordered_rows, values, counts = _v1_stack_ten(parts)
    n_total = int(counts.sum().item())
    if int(counts.min().item()) == int(counts.max().item()):
        vals, _idx = torch.sort(values, dim=0)
        return vals[1:-1].mean(dim=0)
    vals, idx = torch.sort(values, dim=0)
    counts_sorted = counts[idx]
    kept = _v1_kept_tenths(counts_sorted, n_total)
    partial = ((kept > 0) & (kept != counts_sorted * 10)).any(dim=0)
    mask = (kept > 0).to(dtype=vals.dtype)
    count = mask.sum(dim=0)
    if bool((count <= 0).any().item()):
        raise RuntimeError("wtrmean removed every client on at least one coordinate")
    uniform = (vals * mask).sum(dim=0) / count
    weight = kept.to(dtype=torch.float64)
    weighted = (vals.to(dtype=torch.float64) * weight).sum(dim=0) / weight.sum(dim=0)
    return torch.where(partial, weighted.to(dtype=vals.dtype), uniform)

def _ctwmean_before_ties(parts, cap=None):
    ordered = sorted(parts, key=lambda item: int(item[0]))
    values = torch.stack([item[2] for item in ordered], dim=0)
    counts = torch.tensor([int(item[1]) for item in ordered], dtype=torch.int64, device=values.device)
    if int(counts.min().item()) == int(counts.max().item()):
        vals, _idx = torch.sort(values, dim=0)
        return vals[1:-1].mean(dim=0)
    vals, idx = torch.sort(values, dim=0)
    kept_counts = counts[idx][1:-1]
    kept_vals = vals[1:-1]
    weight = kept_counts.to(dtype=torch.float64)
    weighted = (kept_vals.to(dtype=torch.float64) * weight).sum(dim=0) / weight.sum(dim=0)
    return weighted.to(dtype=vals.dtype)

def _parts(values, counts):
    out = []
    for i, (value, count) in enumerate(zip(values, counts)):
        tensor = torch.tensor([np.float32(value)], dtype=torch.float32)
        out.append((i, int(count), tensor))
    return out

def _vector_parts(matrix, counts):
    out = []
    for i, count in enumerate(counts):
        out.append((i, int(count), torch.tensor(matrix[i], dtype=torch.float32)))
    return out

def _scale(values):
    return max(1.0, max(abs(float(v)) for v in values))

def _draw_values(rng, n=10):
    while True:
        values = rng.standard_normal(n).astype(np.float32)
        if len(set(float(v) for v in values)) == n:
            return values

def _draw_counts(rng, n=10, low=10, high=3000):
    return [int(v) for v in rng.integers(low, high + 1, size=n)]

def _single_boundary(rng):
    middle = _draw_counts(rng, 8)
    while sum(middle) % 8 != 0:
        middle[-1] += 1
    edge = sum(middle) // 8
    counts = [edge] + middle + [edge]
    noise = rng.standard_normal(10)
    values = np.empty(10, dtype=np.float64)
    values[0] = -100.0 + noise[0]
    values[1:9] = noise[1:9]
    values[9] = 100.0 + noise[9]
    return counts, values.astype(np.float32)

def _multi_boundary(rng):
    middle = _draw_counts(rng, 5)
    while sum(middle) % 8 != 0:
        middle[-1] += 1
    total_mid = sum(middle)
    tenth = total_mid // 8
    low_a = total_mid // 16
    low_b = tenth - low_a
    high_a = tenth // 3
    high_b = (tenth - high_a) // 2
    high_c = tenth - high_a - high_b
    counts = [low_a, low_b] + middle + [high_a, high_b, high_c]
    noise = rng.standard_normal(10)
    values = np.empty(10, dtype=np.float64)
    values[0] = -100.0 + noise[0]
    values[1] = -50.0 + noise[1]
    values[2:7] = noise[2:7]
    values[7] = 50.0 + noise[7]
    values[8] = 100.0 + noise[8]
    values[9] = 150.0 + noise[9]
    return counts, values.astype(np.float32)

def _split_total(rng, n_parts, total):
    if n_parts == 1:
        return [int(total)]
    cuts = np.sort(rng.choice(np.arange(1, int(total)), size=n_parts - 1, replace=False))
    edges = np.concatenate([[0], cuts, [int(total)]])
    return [int(edges[i + 1] - edges[i]) for i in range(n_parts)]

def _exact_half(rng):
    k = int(rng.integers(1, 10))
    total = int(rng.integers(40, 401))
    while total < max(k, 10 - k):
        total += 1
    counts = _split_total(rng, k, total) + _split_total(rng, 10 - k, total)
    values = np.arange(10, dtype=np.float32)
    return counts, values

def _fmt_example(counts, values):
    nums = ", ".join(str(int(c)) for c in counts)
    vals = ", ".join(repr(float(v)) for v in values)
    return f"n=[{nums}]；值=[{vals}]"

def _run_v9():
    preview = ROOT / "out" / "preview"
    backup = {}
    for name in ("tests_report.json", "tests_report.md"):
        path = preview / name
        backup[name] = path.read_bytes()
    try:
        env = os.environ.copy()
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        proc = subprocess.run(
            [sys.executable, "-u", str(ROOT / "tests" / "test_pv.py")],
            cwd=str(ROOT),
            env=env,
            text=True,
            capture_output=True,
        )
        text = proc.stdout + "\n" + proc.stderr
        return proc.returncode == 0, text
    finally:
        for name, data in backup.items():
            (preview / name).write_bytes(data)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(SEED))
    results = []
    examples = []

    values = np.arange(10, dtype=np.float32)
    counts = [10, 5, 5, 5, 5, 5, 5, 5, 45, 10]
    got = float(wtrmean(_parts(values, counts))[0])
    old = float(_wtrmean_v1_reference(_parts(values, counts))[0])
    v1_ok = abs(got - 6.25) <= 1e-6 and abs(old - 4.5) <= 1e-6
    results.append(("V1", v1_ok, f"修复后 {got:.8f}，旧参照 {old:.8f}"))

    worst = 0.0
    for _ in range(2000):
        counts = _draw_counts(rng)
        values = _draw_values(rng)
        got = float(wtrmean(_parts(values, counts))[0])
        ref = oracle_wtrmean(values, counts)
        worst = max(worst, abs(got - ref) / _scale(values))
    results.append(("V2", worst <= 1e-6, f"最大相对刻度差 {worst:.3e}"))

    mismatch = 0
    worst = 0.0
    made = []
    for i in range(500):
        counts, values = _single_boundary(rng) if i < 250 else _multi_boundary(rng)
        if i < 3 or 250 <= i < 253:
            made.append((i, counts, values))
        got = float(wtrmean(_parts(values, counts))[0])
        old = float(_wtrmean_v1_reference(_parts(values, counts))[0])
        ref = oracle_wtrmean(values, counts)
        scale = _scale(values)
        worst = max(worst, abs(got - ref) / scale)
        if abs(old - ref) / scale > 1e-6:
            mismatch += 1
    for index, counts, values in made:
        kind = "单客户端边界" if index < 250 else "多客户端边界"
        examples.append(f"{kind} 第 {index % 250 + 1} 组：{_fmt_example(counts, values)}")
    results.append(("V3", worst <= 1e-6 and mismatch > 0, f"最大相对刻度差 {worst:.3e}，旧代码不符 {mismatch} 组"))

    worst = 0.0
    for _ in range(2000):
        counts = _draw_counts(rng)
        values = _draw_values(rng)
        got = float(wcwmed(_parts(values, counts))[0])
        ref = oracle_wcwmed(values, counts)
        worst = max(worst, abs(got - ref) / _scale(values))
    for _ in range(200):
        counts, values = _exact_half(rng)
        got = float(wcwmed(_parts(values, counts))[0])
        ref = oracle_wcwmed(values, counts)
        worst = max(worst, abs(got - ref) / _scale(values))
    results.append(("V4", worst <= 1e-6, f"最大相对刻度差 {worst:.3e}"))

    worst = 0.0
    for _ in range(2000):
        counts = _draw_counts(rng)
        values = _draw_values(rng)
        got = float(ctwmean(_parts(values, counts))[0])
        ref = oracle_ctwmean(values, counts)
        worst = max(worst, abs(got - ref) / _scale(values))
    equal_worst = 0.0
    for _ in range(200):
        count = int(rng.integers(10, 3001))
        counts = [count] * 10
        values = _draw_values(rng)
        parts = _parts(values, counts)
        diff = float((ctwmean(parts) - trimmed_mean(parts)).abs().max())
        equal_worst = max(equal_worst, diff)
    results.append((
        "V5",
        worst <= 1e-6 and equal_worst <= 1e-7,
        f"参照最大相对刻度差 {worst:.3e}，等样本数最大绝对差 {equal_worst:.3e}",
    ))

    def _rel(got, ref):
        diff = float((got - ref).abs().max())
        denom = float(ref.abs().max())
        return diff if denom == 0.0 else diff / denom

    rel_def = 0.0
    for _ in range(200):
        counts = _draw_counts(rng)
        steps = {i: int(a) for i, a in enumerate(rng.integers(1, 89, size=10))}
        matrix = rng.standard_normal((10, 1000)).astype(np.float32)
        parts = _vector_parts(matrix, counts)
        n_total = float(sum(counts))
        tau = 0.0
        scaled = []
        for i, count in enumerate(counts):
            a_i = float(steps[i])
            tau += (float(count) / n_total) * a_i
            scaled.append((i, int(count), parts[i][2] / a_i))
        ref = ctwmean(scaled) * tau
        rel_def = max(rel_def, _rel(nctwmean(parts, steps=steps), ref))
    rel_equal = 0.0
    for _ in range(200):
        counts = _draw_counts(rng)
        a_i = int(rng.integers(1, 89))
        steps = {i: a_i for i in range(10)}
        matrix = rng.standard_normal((10, 1000)).astype(np.float32)
        parts = _vector_parts(matrix, counts)
        rel_equal = max(rel_equal, _rel(nctwmean(parts, steps=steps), ctwmean(parts)))
    results.append((
        "V6",
        rel_def <= 1e-6 and rel_equal <= 1e-6,
        f"定义最大相对差 {rel_def:.3e}，a_i 相等最大相对差 {rel_equal:.3e}",
    ))

    counts, _ = _single_boundary(rng)
    matrix = rng.standard_normal((10, 10000)).astype(np.float32)
    for col in range(5000):
        noise = rng.standard_normal(10)
        matrix[0, col] = np.float32(-100.0 + noise[0])
        matrix[1:9, col] = noise[1:9].astype(np.float32)
        matrix[9, col] = np.float32(100.0 + noise[9])
    got = wtrmean(_vector_parts(matrix, counts))
    picks = rng.choice(10000, size=500, replace=False)
    worst = 0.0
    for col in picks:
        column = [float(matrix[i, col]) for i in range(10)]
        ref = oracle_wtrmean(column, counts)
        worst = max(worst, abs(float(got[col]) - ref) / _scale(column))
    results.append(("V7", worst <= 1e-6, f"500 个坐标最大相对刻度差 {worst:.3e}"))

    same = 0
    for _ in range(1000):
        counts = _draw_counts(rng)
        if sum(counts) % 10 == 0:
            counts[-1] += 1
        matrix = rng.standard_normal((10, 1000)).astype(np.float32)
        parts = _vector_parts(matrix, counts)
        if torch.equal(wtrmean(parts), _wtrmean_v1_reference(parts)):
            same += 1
    results.append(("V8", same == 1000, f"逐位相同 {same}/1000"))

    base_values = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    base_counts = [100, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    swapped_counts = [1, 100, 1, 1, 1, 1, 1, 1, 1, 1]
    got_tie = ctwmean(_parts(base_values, base_counts))
    got_swap = ctwmean(_parts(base_values, swapped_counts))
    v10_err = abs(float(got_tie[0]) - (28 / 57.5))
    v10_ok = v10_err <= 1e-6 and torch.equal(got_tie, got_swap)
    results.append(("V10", v10_ok, f"绝对差 {v10_err:.3e}，交换编号逐位相同 {bool(torch.equal(got_tie, got_swap))}"))

    worst_perm = 0.0
    worst_oracle = 0.0
    alphabet = np.array([0, 1, 2, 3], dtype=np.float32)
    for _ in range(2000):
        counts = _draw_counts(rng, low=1, high=3000)
        while min(counts) == max(counts):
            counts = _draw_counts(rng, low=1, high=3000)
        values = alphabet[rng.integers(0, 4, size=10)]
        first = ctwmean(_parts(values, counts))
        ref = oracle_ctwmean_ties(values, counts)
        worst_oracle = max(worst_oracle, abs(float(first[0]) - ref) / _scale(values))
        for _shuffle in range(5):
            order = rng.permutation(10)
            other = ctwmean(_parts(values[order], [counts[int(i)] for i in order]))
            worst_perm = max(worst_perm, float((first - other).abs().max()))
    results.append((
        "V11",
        worst_perm <= 1e-7 and worst_oracle <= 1e-6,
        f"打乱编号最大绝对差 {worst_perm:.3e}，参照最大相对刻度差 {worst_oracle:.3e}",
    ))

    bitwise = 0
    for _ in range(1000):
        counts = _draw_counts(rng, low=1, high=3000)
        values = _draw_values(rng)
        parts = _parts(values, counts)
        if torch.equal(ctwmean(parts), _ctwmean_before_ties(parts)):
            bitwise += 1
    results.append(("V12", bitwise == 1000, f"与修复前逐位相同 {bitwise}/1000"))

    v9_ok, v9_text = _run_v9()
    tail = " ".join(line for line in v9_text.splitlines() if line.startswith("U"))
    results.append(("V9", v9_ok, tail if tail else "tests/test_pv.py 没有打印 U 行"))

    payload = {
        "seed": SEED,
        "results": [{"name": name, "pass": ok, "detail": detail} for name, ok, detail in results],
        "examples": examples,
        "pass": all(ok for _name, ok, _detail in results),
    }
    (OUT / "tests_fix1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# fix1 单元测试", "", f"随机数种子 {SEED}。", ""]
    for name, ok, detail in results:
        lines.append(f"- {name}: {'通过' if ok else '不通过'}。{detail}")
    lines.append("")
    lines.append("整齐截断构造的前 3 组：")
    lines.append("")
    for line in examples:
        lines.append(f"- {line}")
    lines.append("")
    (OUT / "tests_fix1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    if not payload["pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
