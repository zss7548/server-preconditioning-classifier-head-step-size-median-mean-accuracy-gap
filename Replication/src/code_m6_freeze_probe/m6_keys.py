from decimal import Decimal

TINY = ("0.015625", "0.03125")
ANCHORS = ("0.0625", "1.00")
POSITIVE = (
    "0.015625", "0.03125", "0.0625", "0.125", "0.25",
    "0.35", "0.50", "0.70", "1.00", "1.40",
)
ZERO = "0"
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
PROBE_MAIN = (401, 500)
SNAPSHOTS = (0, 100, 300, 500)
TIE_PP = 1e-6
FLAT_PP = 0.25
CLOSE_PP = 0.25
BENEFIT_PP = 0.5
LAMBDAS = (Decimal("0.0001"), Decimal("0.001"), Decimal("0.01"))
PRIMARY_LAMBDA = Decimal("0.001")

def gamma_decimal(key):
    if key not in POSITIVE and key != ZERO:
        raise RuntimeError(f"gamma {key!r} is outside the whitelist")
    return Decimal(key)

def gamma_float(key):
    return float(gamma_decimal(key))

def eta_float(agg):
    if agg not in ETA:
        raise RuntimeError(agg)
    return float(ETA[agg])

def dev_run_id(method, agg, gamma, seed, freeze):
    seed = int(seed)
    if freeze == "sf":
        if method != "L" or gamma != ZERO:
            raise RuntimeError("SF is the L implementation at gamma 0")
        return f"dev_SF_{agg}_g0_s{seed}"
    if freeze == "ff":
        if method != "L" or gamma != ZERO:
            raise RuntimeError("FF is the L implementation at gamma 0")
        return f"dev_FF_{agg}_g0_s{seed}"
    if freeze != "normal" or method not in METHODS or gamma not in POSITIVE:
        raise RuntimeError(f"bad normal key {method} {agg} {gamma} {freeze}")
    return f"dev_{method}_{agg}_g{gamma}_s{seed}"

def replay_run_id(agg, gamma, seed):
    if gamma not in ANCHORS:
        raise RuntimeError(gamma)
    return f"replay_L_{agg}_g{gamma}_s{int(seed)}"
