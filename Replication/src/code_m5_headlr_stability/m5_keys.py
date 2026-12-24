from decimal import Decimal

NEW_GAMMAS = ("0.0625", "0.125", "0.25", "0.35")
OLD_GAMMAS = ("0.50", "0.70", "1.00", "1.40")
ALL_GAMMAS = NEW_GAMMAS + OLD_GAMMAS
METHODS = ("L", "H")
AGGS = ("umean", "cwmed")
SEEDS = (7001, 7002)
ETA = {"umean": Decimal("0.00125"), "cwmed": Decimal("0.0025")}
PRIMARY = tuple(range(410, 501, 10))
WINDOWS = {
    "primary": PRIMARY,
    "w310": tuple(range(310, 501, 10)),
    "w110": tuple(range(110, 501, 10)),
}
PROBE_SPANS = {
    "primary": (401, 500),
    "w310": (301, 500),
    "w110": (101, 500),
}
TIE_PP = 1e-6
SCREEN_PP = 0.5
FLAT_PP = 0.25
TAIL_COUNT = {"primary": 2, "w310": 4, "w110": 8}

def gamma_decimal(key):
    if key not in ALL_GAMMAS:
        raise RuntimeError(f"gamma {key!r} is outside the eight-string whitelist")
    return Decimal(key)

def gamma_float(key):
    return float(gamma_decimal(key))

def eta_float(agg):
    if agg not in ETA:
        raise RuntimeError(agg)
    return float(ETA[agg])

def dev_run_id(method, agg, gamma, seed):
    if method not in METHODS or agg not in AGGS or gamma not in ALL_GAMMAS:
        raise RuntimeError(f"bad run key {method} {agg} {gamma} {seed}")
    return f"dev_{method}_{agg}_g{gamma}_s{int(seed)}"

def edges(gammas):
    ordered = tuple(sorted(gammas, key=gamma_decimal))
    if not ordered:
        return ()
    return (ordered[0], ordered[-1])
