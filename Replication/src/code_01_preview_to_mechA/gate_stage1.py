import json
import math
from pathlib import Path

import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "gate"
WINDOW = list(range(410, 501, 10))
SEEDS = tuple(range(7201, 7209))

def _mean(server, agg, token, seed):
    path = OUT / "g4" / f"{server}_{agg}_{token}_s{seed}" / "metrics.parquet"
    frame = pd.read_parquet(path, columns=["round", "test_acc"])
    rows = frame[frame["round"].isin(WINDOW)].sort_values("round")
    if len(rows) != len(WINDOW) or rows["test_acc"].isna().any():
        raise RuntimeError(f"missing test window in {path}")
    return float(rows["test_acc"].mean()) * 100.0

def main():
    protocol = json.loads((OUT / "protocol_constants_gate.json").read_text(encoding="utf-8"))
    token = {}
    for row in protocol["steps"]:
        token[(row["server"], row["agg"])] = row["step_token"]
    values = []
    for seed in SEEDS:
        d3 = _mean("S3", "cwmed", token[("S3", "cwmed")], seed) - _mean("S3", "umean", token[("S3", "umean")], seed)
        d0 = _mean("S0", "cwmed", token[("S0", "cwmed")], seed) - _mean("S0", "umean", token[("S0", "umean")], seed)
        values.append(d3 - d0)
    n = len(values)
    mean = float(sum(values) / n)
    if n < 2:
        raise RuntimeError("stage 1 needs at least two seeds")
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    if sd == 0.0:
        t_stat = math.inf if mean > 0.0 else 0.0
        p = 0.0 if mean > 0.0 else 1.0
        lo = hi = mean
    else:
        t_stat = mean / (sd / math.sqrt(n))
        p = float(student_t.sf(t_stat, n - 1))
        crit = float(student_t.ppf(0.975, n - 1))
        half = crit * sd / math.sqrt(n)
        lo = mean - half
        hi = mean + half
    decision = "stop_efficacy" if (p < 0.001 and lo > 1.0) else "continue"
    payload = {
        "n": n,
        "mean": mean,
        "sd": sd,
        "t": t_stat,
        "p_one_sided": p,
        "ci95": [lo, hi],
        "decision": decision,
    }
    (OUT / "STAGE1_DECISION.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(decision, flush=True)

if __name__ == "__main__":
    main()
