from decimal import Decimal

T0 = "2026-12-16T18:51:00+08:00"
DEADLINE = "2026-12-17T07:51:00+08:00"
STOP_DISPATCH = "2026-12-17T07:31:00+08:00"
SEED_BLOCKS = tuple(tuple(range(start, start + 8)) for start in range(10701, 12001, 100))
METHODS = {
    "L1": {"server": "L", "gamma": "1.00", "freeze": "normal", "rho": "1"},
    "Lt": {"server": "L", "gamma": "0.015625", "freeze": "normal", "rho": "1"},
    "H1": {"server": "H", "gamma": "1.00", "freeze": "normal", "rho": "1"},
    "Ht": {"server": "H", "gamma": "0.015625", "freeze": "normal", "rho": "1"},
    "SF": {"server": "L", "gamma": "0", "freeze": "sf", "rho": "1"},
    "FF": {"server": "L", "gamma": "0", "freeze": "ff", "rho": "0"},
    "R25": {"server": "L", "gamma": "0", "freeze": "sf", "rho": "0.25"},
    "R50": {"server": "L", "gamma": "0", "freeze": "sf", "rho": "0.50"},
    "R200": {"server": "L", "gamma": "0", "freeze": "sf", "rho": "2.00"},
}
GAMMAS = ("0", "0.015625", "1.00")
RHOS = ("0", "0.25", "0.50", "1", "2.00")
HIST = {"umean": "0.00125", "cwmed": "0.0025"}
SWAP = {"umean": "0.0025", "cwmed": "0.00125"}
RN_ETA = {"umean": "0.005", "cwmed": "0.005"}
AGGS = ("umean", "cwmed")
PRIMARY = tuple(range(410, 501, 10))
LONG = tuple(range(910, 1001, 10))
WINDOWS = {
    "primary": PRIMARY,
    "w310": tuple(range(310, 501, 10)),
    "w110": tuple(range(110, 501, 10)),
    "long": LONG,
}
HOLM_ALPHA = 0.05
PRIMARY_LAMBDA = "0.001"
SENS_LAMBDA = ("0.0001", "0.01")

def dec_text(text):
    value = Decimal(str(text))
    rendered = format(value, "f")
    if rendered != str(text):
        raise RuntimeError(f"decimal text is not canonical: {text}")
    return value

def method_of(key):
    if key not in METHODS:
        raise RuntimeError(key)
    return dict(METHODS[key])
