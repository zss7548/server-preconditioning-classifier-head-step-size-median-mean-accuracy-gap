from math import sqrt

GAMMAS = (0.50, 0.70, 1.00, 1.40)
WINDOW = tuple(range(410, 501, 10))
TOLERANCE_PP = 0.5
TIE_PP = 1e-6
METHODS = ("L", "H")
AGGS = ("umean", "cwmed")
ETA = {"umean": 0.00125, "cwmed": 0.0025}

def gkey(gamma):
    return f"{float(gamma):.2f}"

def window_mean(rows, field):
    by_round = {int(row["round"]): row for row in rows}
    vals = []
    for rnd in WINDOW:
        row = by_round.get(int(rnd))
        if row is None or row.get(field) is None:
            raise RuntimeError(f"missing {field} at round {rnd}")
        value = float(row[field])
        if value != value or value in (float("inf"), float("-inf")):
            raise RuntimeError(f"non-finite {field} at round {rnd}")
        vals.append(value)
    return sum(vals) / float(len(vals))

def select_cell(candidates):
    valid = []
    invalid = []
    for gamma in GAMMAS:
        per_seed = candidates.get(gamma, {})
        scores = [per_seed.get(7001), per_seed.get(7002)]
        if any(score is None for score in scores):
            invalid.append(gkey(gamma))
            continue
        valid.append((float(gamma), 0.5 * (float(scores[0]) + float(scores[1])), float(scores[0]), float(scores[1])))
    valid_keys = {gkey(gamma) for gamma, _mean, _a, _b in valid}
    if "1.00" not in valid_keys or len(valid) < 2:
        return {
            "status": "blocked",
            "selected_gamma": None,
            "boundary": False,
            "valid": [gkey(gamma) for gamma, _m, _a, _b in valid],
            "invalid": invalid,
            "scores": [
                {"gamma": gkey(gamma), "mean_pct": mean, "s7001": a, "s7002": b}
                for gamma, mean, a, b in valid
            ],
        }
    best = max(item[1] for item in valid)
    tied = [item for item in valid if abs(item[1] - best) <= TIE_PP]
    tied.sort(key=lambda item: (abs(item[0] - 1.0), item[0]))
    chosen = tied[0][0]
    return {
        "status": "selected",
        "selected_gamma": gkey(chosen),
        "boundary": gkey(chosen) in ("0.50", "1.40"),
        "valid": [gkey(gamma) for gamma, _m, _a, _b in valid],
        "invalid": invalid,
        "tied": [gkey(item[0]) for item in tied],
        "scores": [
            {"gamma": gkey(gamma), "mean_pct": mean, "s7001": a, "s7002": b}
            for gamma, mean, a, b in valid
        ],
    }

def confirm_jobs(selection, seeds):
    jobs = []
    seen = set()
    for method in METHODS:
        for agg in AGGS:
            cell = selection[(method, agg)]
            gammas = []
            if cell["status"] != "selected":
                gammas.append(1.0)
            else:
                gammas.append(float(cell["selected_gamma"]))
                if cell["selected_gamma"] != "1.00":
                    gammas.append(1.0)
            for seed in seeds:
                for gamma in gammas:
                    key = (method, agg, int(seed), gkey(gamma))
                    if key in seen:
                        raise RuntimeError(f"duplicate confirm job {key}")
                    seen.add(key)
                    jobs.append({
                        "method": method,
                        "agg": agg,
                        "full_seed": int(seed),
                        "gamma": gkey(gamma),
                        "step": ETA[agg],
                    })
    if len(jobs) > 64:
        raise RuntimeError(f"confirm plan has {len(jobs)} jobs, above 64")
    return jobs

def mean_sd_se_ci(values, tcrit):
    n = len(values)
    if n < 2:
        raise RuntimeError("a paired interval needs at least two seeds")
    mean = sum(values) / float(n)
    var = sum((v - mean) ** 2 for v in values) / float(n - 1)
    sd = sqrt(var)
    se = sd / sqrt(n)
    half = float(tcrit) * se
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci_low": mean - half,
        "ci_high": mean + half,
    }

def compensation_call(stats):
    e_star = stats["E*"]
    gm = stats["Gm"]
    gu = stats["Gu"]
    e0 = stats["E0"]
    beta = stats["B"]
    compensated = e_star["ci_high"] < TOLERANCE_PP and gm["ci_low"] > -TOLERANCE_PP and gu["ci_low"] > -TOLERANCE_PP
    if compensated:
        attributed = e0["ci_low"] > TOLERANCE_PP and beta["ci_low"] > 0.0
        return {
            "label": "compensated_within_0.5pp",
            "attribute_to_head_tuning": bool(attributed),
        }
    if e_star["ci_low"] > TOLERANCE_PP:
        return {"label": "H_still_above_0.5pp", "attribute_to_head_tuning": False}
    return {"label": "unresolved_within_0.5pp", "attribute_to_head_tuning": False}

def effects_from_window(table):
    seeds = sorted({seed for _method, _agg, seed in table})
    rows = []
    for seed in seeds:
        d_h = table[("H", "cwmed", seed)] - table[("H", "umean", seed)]
        d_l = table[("L", "cwmed", seed)] - table[("L", "umean", seed)]
        rows.append({
            "seed": int(seed),
            "D_H": d_h,
            "D_L": d_l,
            "E": d_h - d_l,
            "Gm": table[("L", "cwmed", seed)] - table[("H", "cwmed", seed)],
            "Gu": table[("L", "umean", seed)] - table[("H", "umean", seed)],
        })
    return rows
