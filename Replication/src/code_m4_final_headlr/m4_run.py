import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
OUT = PROJECT / "out" / "m4_final_headlr"
PREVIEW = PROJECT / "out" / "preview"
PY = Path(sys.executable)
TZ = timezone(timedelta(hours=8))
MEMA_HEADROOM = 0.85
THROUGHPUT_GAIN = 1.10

from m4_stats import AGGS, ETA, GAMMAS, METHODS, WINDOW, confirm_jobs, gkey, select_cell

TRACKED = (
    "m4_run.py", "m4_stats.py", "headlr_lib.py", "summarize_m4.py", "PROTOCOL_M4.md",
    "mechA_lib.py", "pv_lib.py", "train.py", "model.py", "server.py",
    "aggregators.py", "phaseE_lib.py", "gate_lib.py", "derive.py", "data.py",
    "canon/aggregate.py",
)
HISTORICAL = (
    ("L", "umean", 0.00125, 7001, PROJECT / "out" / "mechA" / "tune" / "L_umean_0.00125_s7001"),
    ("L", "umean", 0.00125, 7002, PROJECT / "out" / "mechA" / "tune" / "L_umean_0.00125_s7002"),
    ("L", "cwmed", 0.0025, 7001, PROJECT / "out" / "mechA" / "tune" / "L_cwmed_0.0025_s7001"),
    ("L", "cwmed", 0.0025, 7002, PROJECT / "out" / "mechA" / "tune" / "L_cwmed_0.0025_s7002"),
    ("H", "umean", 0.00125, 7001, PROJECT / "out" / "cls" / "tune" / "H_fc2_umean_0.00125_s7001"),
    ("H", "umean", 0.00125, 7002, PROJECT / "out" / "cls" / "tune" / "H_fc2_umean_0.00125_s7002"),
    ("H", "cwmed", 0.0025, 7001, PROJECT / "out" / "cls" / "tune" / "H_fc2_cwmed_0.0025_s7001"),
    ("H", "cwmed", 0.0025, 7002, PROJECT / "out" / "cls" / "tune" / "H_fc2_cwmed_0.0025_s7002"),
)

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def dev_run_id(method, agg, gamma, seed):
    return f"dev_{method}_{agg}_g{gkey(gamma)}_s{int(seed)}"

def confirm_run_id(method, agg, gamma, seed):
    return f"confirm_{method}_{agg}_g{gkey(gamma)}_s{int(seed)}"

def historical_key(method, agg, seed):
    return f"{method}_{agg}_s{int(seed)}"

def build_dev_jobs(reusable):
    jobs = []
    for method in METHODS:
        for agg in AGGS:
            for gamma in GAMMAS:
                for seed in (7001, 7002):
                    run_id = dev_run_id(method, agg, gamma, seed)
                    reused = gkey(gamma) == "1.00" and historical_key(method, agg, seed) in reusable
                    jobs.append({
                        "run_id": run_id,
                        "method": method,
                        "agg": agg,
                        "gamma": gkey(gamma),
                        "step": ETA[agg],
                        "local_lr": 0.01,
                        "full_seed": int(seed),
                        "end": 500,
                        "phase": "dev",
                        "record_diag": True,
                        "model": "smallcnn",
                        "reused_historical": bool(reused),
                        "historical_path": None if not reused else reusable[historical_key(method, agg, seed)]["path"],
                        "dest": str(OUT / "dev" / run_id),
                    })
    if len(jobs) != 32:
        raise RuntimeError(f"dev plan has {len(jobs)} jobs")
    return jobs

def assert_resolved(job):
    expected = {
        "model": "smallcnn",
        "local_lr": 0.01,
        "end": 500,
        "step": ETA[job["agg"]],
        "beta1": 0.0,
        "beta2": 0.999,
        "eps": 0.001,
        "epochs": 1,
        "batch_size": 32,
        "momentum": 0.0,
        "weight_decay": 0.0,
    }
    if job["method"] not in METHODS or job["agg"] not in AGGS:
        raise RuntimeError(f"resolved config rejected {job['run_id']}")
    if abs(float(job["step"]) - expected["step"]) > 0.0:
        raise RuntimeError(f"eta conflict for {job['run_id']}")
    if float(job["local_lr"]) != 0.01 or int(job["end"]) != 500:
        raise RuntimeError(f"local protocol conflict for {job['run_id']}")
    if gkey(job["gamma"]) not in {gkey(g) for g in GAMMAS}:
        raise RuntimeError(f"gamma conflict for {job['run_id']}")
    return expected

def load_pack(full_seed, include_test):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not include_test:
        os.environ["HEAD_FORBID_TEST"] = "1"
    else:
        os.environ.pop("HEAD_FORBID_TEST", None)
    sys.path.insert(0, str(CODE))
    import numpy as np
    import pv_lib as pv

    base = pv.load_base(include_test=include_test)
    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy").astype(np.int64)
    clients = load_clients(int(full_seed), base, val_idx)
    pack = pv.preview_pack(base, val_idx, clients)
    if include_test and not pack.test_loaded:
        raise RuntimeError("confirm pack did not load the test split")
    if not include_test and pack.test_loaded:
        raise RuntimeError("dev pack loaded the test split")
    return pack

def load_clients(full_seed, base, val_idx):
    import numpy as np
    import pv_lib as pv

    names = [
        OUT / "splits" / f"partition_{int(full_seed)}.npz",
        PROJECT / "out" / "cls" / "splits" / f"partition_{int(full_seed)}.npz",
        PREVIEW / "splits" / f"partition_{int(full_seed)}.npz",
        PROJECT / "out" / "mechA" / "splits" / f"partition_{int(full_seed)}.npz",
    ]
    path = next((item for item in names if item.exists()), None)
    if path is None:
        pool = np.ones(50000, dtype=bool)
        pool[val_idx] = False
        y_pool = base["y_numpy"][np.flatnonzero(pool).astype(np.int64)]
        clients, _moved = pv.build_partition(y_pool, int(full_seed))
        dest = OUT / "splits"
        dest.mkdir(parents=True, exist_ok=True)
        payload = {f"c{i}": clients[i] for i in range(100)}
        payload["counts"] = np.asarray([int(a.shape[0]) for a in clients], dtype=np.int64)
        np.savez_compressed(dest / f"partition_{int(full_seed)}.npz", **payload)
        return clients
    blob = np.load(path)
    return [blob[f"c{i}"] for i in range(100)]

def _used_seeds():
    used = set()
    for path in (PROJECT / "out").rglob("*"):
        if not path.is_file() or path.suffix != ".json":
            continue
        if path.name not in {"spec.json", "RUN_PLAN.json"} and "RUN_PLAN" not in path.name:
            continue
        if OUT in path.parents:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rows = payload["jobs"] if isinstance(payload, dict) and "jobs" in payload else [payload]
        for row in rows:
            if isinstance(row, dict) and "full_seed" in row:
                used.add(int(row["full_seed"]))
    return used

def choose_confirm_seeds(used):
    chosen = []
    seed = 9601
    while len(chosen) < 8:
        if seed not in used:
            chosen.append(seed)
        seed += 1
        if seed > 20000:
            raise RuntimeError("could not find 8 unused confirm seeds")
    return chosen

def _historical_reuse():
    import pandas as pd

    reusable = {}
    notes = []
    for method, agg, step, seed, path in HISTORICAL:
        reason = None
        if not (path / "DONE").exists() or not (path / "metrics.parquet").exists() or not (path / "spec.json").exists():
            reason = "missing DONE, metrics, or spec"
        else:
            spec = json.loads((path / "spec.json").read_text(encoding="utf-8"))
            server_ok = spec.get("server") == ("H_fc2" if method == "H" else "L")
            if not server_ok or spec.get("agg") != agg or int(spec.get("full_seed", -1)) != seed or int(spec.get("end", -1)) != 500:
                reason = "spec does not match the locked L/H gamma=1 config"
            elif not (path / "clients.parquet").exists():
                reason = "no clients.parquet, so the client stream and logged learning rate cannot be checked"
            else:
                frame = pd.read_parquet(path / "metrics.parquet")
                rounds = set(int(v) for v in frame["round"].tolist())
                if not set(range(501)).issubset(rounds) or any(int(r) not in rounds for r in WINDOW):
                    reason = "raw validation window is incomplete"
                else:
                    clients = pd.read_parquet(path / "clients.parquet")
                    if "local_lr" not in clients.columns or not (clients["local_lr"] == 0.01).all():
                        reason = "client log does not show optimizer learning rate 0.01"
        key = historical_key(method, agg, seed)
        if reason is None:
            reusable[key] = {"path": str(path), "metrics_sha256": sha256(path / "metrics.parquet")}
            notes.append({"key": key, "reuse": True})
        else:
            notes.append({"key": key, "reuse": False, "reason": reason})
    return reusable, notes

def run_cpu_checks():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HEAD_FORBID_TEST"] = "1"
    sys.path.insert(0, str(CODE))
    import torch
    import data as data_mod
    import gate_lib as gate
    import mechA_lib as mech
    import pv_lib as pv
    from headlr_lib import HEAD, _observe, candidate_update
    from model import SmallCNN

    net = SmallCNN()
    n_params = sum(p.numel() for p in net.parameters())
    if n_params != 268746:
        raise RuntimeError(f"SmallCNN has {n_params} parameters")
    named = dict(net.named_parameters())
    if tuple(named["fc2.weight"].shape) != (10, 128) or tuple(named["fc2.bias"].shape) != (10,):
        raise RuntimeError("head shape mismatch")
    slices = gate.param_slices(net)
    rng = torch.Generator().manual_seed(20261208)
    theta = torch.randn(n_params, generator=rng)
    g = torch.randn(n_params, generator=rng) * 0.01
    zeros = torch.zeros_like(g)

    def fresh(scale_g):
        state = pv.initial_state(theta.clone(), {"server": {
            "beta1": 0.0, "beta2": 0.999, "tau": 0.0025, "eps": 0.001, "bias_correction": True,
        }})
        state.t = 3
        state.m = torch.zeros_like(theta)
        state.v = torch.rand(n_params, generator=rng) * 1e-4 + 1e-8
        state.eps = pv.EPS
        state.beta1 = 0.0
        state.beta2 = 0.999
        return state, scale_g.clone()

    for method, original in (("L", mech.layer_rms_step), ("H", mech.hybrid_rms_step)):
        state_a, g_a = fresh(g)
        state_b, g_b = fresh(g)
        state_b.t = int(state_a.t)
        state_b.m = state_a.m.detach().clone()
        state_b.v = state_a.v.detach().clone()
        state_b.theta = state_a.theta.detach().clone()
        g_b = g_a.detach().clone()
        if method == "L":
            eff_old, _ = original(state_a, g_a, 0.0025, slices)
        else:
            eff_old, _ = original(state_a, g_a, 0.0025, slices, HEAD)
        m_hat, v_hat = mech.adam_beta1_zero(state_b, g_b)
        eff_new = candidate_update(m_hat, v_hat, 0.0025, state_b.eps, slices, method, 1.0)
        if not torch.equal(eff_old, eff_new):
            raise RuntimeError(f"gamma=1 {method} candidate left the original path")
        if not torch.equal(state_a.theta, state_b.theta + eff_new):
            raise RuntimeError(f"gamma=1 {method} theta path mismatch")

    state_u, g_u = fresh(g)
    m_hat, v_hat = mech.adam_beta1_zero(state_u, g_u)
    base = candidate_update(m_hat, v_hat, 0.0025, pv.EPS, slices, "H", 1.0)
    scaled = candidate_update(m_hat, v_hat, 0.0025, pv.EPS, slices, "H", 0.70)
    for name, start, end in slices:
        if name not in HEAD:
            if not torch.equal(base[start:end], scaled[start:end]):
                raise RuntimeError("gamma changed a non-head slice")
        else:
            expect = (0.70 * base[start:end].to(torch.float64)).to(torch.float32)
            if not torch.equal(scaled[start:end], expect):
                raise RuntimeError("head gamma cast mismatch")
    state_z, g_z = fresh(zeros)
    m_hat, v_hat = mech.adam_beta1_zero(state_z, g_z)
    z_eff = candidate_update(m_hat, v_hat, 0.0025, pv.EPS, slices, "L", 0.50)
    if not torch.isfinite(z_eff).all():
        raise RuntimeError("zero g produced a non-finite update")
    snap_t = state_z.theta.detach().clone()
    cpu_rng = torch.get_rng_state()
    _ = candidate_update(m_hat, v_hat, 0.0025, pv.EPS, slices, "L", 1.40)
    if not torch.equal(snap_t, state_z.theta) or not torch.equal(cpu_rng, torch.get_rng_state()):
        raise RuntimeError("candidate update changed theta or RNG")
    if "centered_norm" in (CODE / "headlr_lib.py").read_text(encoding="utf-8"):
        raise RuntimeError("head update module references F")

    try:
        data_mod._load_batch(CODE / "data" / "cifar-10-batches-py" / "test_batch")
        raise RuntimeError("test batch opened while HEAD_FORBID_TEST=1")
    except RuntimeError as exc:
        if "test" not in str(exc).lower():
            raise

    class Tiny:
        test_loaded = False
        x_probe = torch.zeros(8, 3, 32, 32)
        y_probe = torch.zeros(8, dtype=torch.long)
        x_val = torch.zeros(8, 3, 32, 32)
        y_val = torch.zeros(8, dtype=torch.long)

        @property
        def x_test(self):
            raise RuntimeError("tune touched the test set")

    _observe(net, Tiny(), 10, "dev")
    try:
        _observe(net, Tiny(), 10, "confirm")
        raise RuntimeError("confirm observe did not request the test split")
    except RuntimeError as exc:
        if "test" not in str(exc).lower():
            raise

    from m4_stats import compensation_call, effects_from_window, mean_sd_se_ci, window_mean

    demo = [{"round": rnd, "val_acc": 0.5} for rnd in WINDOW]
    if abs(window_mean(demo, "val_acc") - 0.5) > 0.0:
        raise RuntimeError("window mean failed")
    try:
        window_mean([{"round": 410, "val_acc": 0.5}], "val_acc")
        raise RuntimeError("missing window point was accepted")
    except RuntimeError:
        pass
    cell = select_cell({
        0.50: {7001: 10.0, 7002: 10.0},
        0.70: {7001: 12.0, 7002: 12.0},
        1.00: {7001: 12.0 + 0.5e-6, 7002: 12.0},
        1.40: {7001: None, 7002: 9.0},
    })
    if cell["selected_gamma"] != "1.00" or "1.40" not in cell["invalid"]:
        raise RuntimeError(f"selection tie rule failed: {cell}")
    blocked = select_cell({1.00: {7001: 1.0, 7002: None}, 0.70: {7001: 2.0, 7002: 2.0}})
    if blocked["status"] != "blocked":
        raise RuntimeError("invalid gamma=1 was not blocked")
    edge = select_cell({g: {7001: 1.0 if g != 0.50 else 3.0, 7002: 1.0 if g != 0.50 else 3.0} for g in GAMMAS})
    if edge["selected_gamma"] != "0.50" or not edge["boundary"]:
        raise RuntimeError("boundary selection was not locked")
    star = {("L", "umean"): {"status": "selected", "selected_gamma": "1.00"},
            ("L", "cwmed"): {"status": "selected", "selected_gamma": "0.70"},
            ("H", "umean"): {"status": "selected", "selected_gamma": "0.70"},
            ("H", "cwmed"): {"status": "blocked", "selected_gamma": None}}
    plan = confirm_jobs(star, list(range(9601, 9609)))
    if len(plan) != 8 + 16 + 16 + 8 or len(plan) != len({(j["method"], j["agg"], j["full_seed"], j["gamma"]) for j in plan}):
        raise RuntimeError(f"dedup failed: {len(plan)}")
    table = {}
    for seed, base in ((1, 0.0), (2, 1.0)):
        table[("L", "umean", seed)] = 50.0 + base
        table[("L", "cwmed", seed)] = 52.0 + base
        table[("H", "umean", seed)] = 51.0 + base
        table[("H", "cwmed", seed)] = 54.0 + base
    effects = effects_from_window(table)
    if any(abs(row["E"] - 1.0) > 0.0 or abs(row["Gm"] + 2.0) > 0.0 for row in effects):
        raise RuntimeError(f"effect algebra failed: {effects}")
    flat = mean_sd_se_ci([1.0, 1.0], 2.364624)
    if abs(flat["mean"] - 1.0) > 0.0 or abs(flat["sd"]) > 0.0:
        raise RuntimeError("zero-sd interval failed")
    call = compensation_call({
        "E*": {"ci_low": -0.1, "ci_high": 0.4},
        "Gm": {"ci_low": -0.4, "ci_high": 0.1},
        "Gu": {"ci_low": -0.4, "ci_high": 0.2},
        "E0": {"ci_low": 0.6, "ci_high": 1.2},
        "B": {"ci_low": 0.1, "ci_high": 0.4},
    })
    if call["label"] != "compensated_within_0.5pp" or not call["attribute_to_head_tuning"]:
        raise RuntimeError(call)
    ahead = compensation_call({
        "E*": {"ci_low": 0.51, "ci_high": 1.0},
        "Gm": {"ci_low": -1.0, "ci_high": 1.0},
        "Gu": {"ci_low": -1.0, "ci_high": 1.0},
        "E0": {"ci_low": 0.0, "ci_high": 1.0},
        "B": {"ci_low": -1.0, "ci_high": 1.0},
    })
    if ahead["label"] != "H_still_above_0.5pp":
        raise RuntimeError(ahead)
    unclear = compensation_call({
        "E*": {"ci_low": -0.2, "ci_high": 0.8},
        "Gm": {"ci_low": -0.1, "ci_high": 0.1},
        "Gu": {"ci_low": -0.1, "ci_high": 0.1},
        "E0": {"ci_low": 0.0, "ci_high": 1.0},
        "B": {"ci_low": -0.2, "ci_high": 0.2},
    })
    if unclear["label"] != "unresolved_within_0.5pp":
        raise RuntimeError(unclear)

    OUT.mkdir(parents=True, exist_ok=True)
    reusable, notes = _historical_reuse()
    used = _used_seeds()
    seeds = choose_confirm_seeds(used)
    (OUT / "splits").mkdir(parents=True, exist_ok=True)
    import numpy as np
    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy")
    if len(val_idx) != 5000:
        raise RuntimeError("validation index is not 5000 images")
    partition_hashes = {}
    for seed in (7001, 7002, *seeds):
        pack = load_pack(seed, include_test=False)
        if pack.test_loaded:
            raise RuntimeError("seed lock loaded the test split")
        joined = np.concatenate(pack.clients)
        if int(joined.shape[0]) != 45000:
            raise RuntimeError(f"seed {seed} pool is not 45000")
        partition_hashes[str(seed)] = hashlib.sha256(joined.tobytes()).hexdigest()
    files = {name: sha256(CODE / name) for name in TRACKED}
    manifest = {
        "written_at": now(),
        "files": files,
    }
    _write_frozen(OUT / "CODE_MANIFEST.json", manifest)
    data_manifest = {
        "written_at": now(),
        "val_idx_sha256": sha256(PREVIEW / "splits" / "val_idx.npy"),
        "config_sha256": sha256(CODE / "config.yaml"),
        "partition_sha256": partition_hashes,
        "test_policy": "dev and smoke set HEAD_FORBID_TEST=1 and include_test=False; confirm loads the official test split",
    }
    _write_frozen(OUT / "DATA_MANIFEST.json", data_manifest)
    jobs = build_dev_jobs(reusable)
    for job in jobs:
        assert_resolved(job)
    _write_frozen(OUT / "RUN_PLAN.json", {
        "written_at": now(),
        "phase": "dev",
        "window": list(WINDOW),
        "jobs": jobs,
    })
    _write_frozen(OUT / "SEED_LOCK.json", {
        "written_at": now(),
        "preferred": list(range(9601, 9609)),
        "historically_used_count": len(used),
        "confirm_seeds": seeds,
        "rule": "smallest 8 integers at or above 9601 that are absent from historical spec.json and RUN_PLAN.json",
    })
    _write_frozen(OUT / "FIXED_CONFIGS.json", {
        "gammas": [gkey(g) for g in GAMMAS],
        "eta": ETA,
        "local_lr": 0.01,
        "rounds": 500,
        "window": list(WINDOW),
        "tolerance_pp": 0.5,
        "tie_pp": 1e-6,
        "methods": list(METHODS),
        "aggregators": list(AGGS),
    })
    _write_frozen(OUT / "SELECTION_RULES.json", {
        "score": "mean of the two dev seeds on validation rounds 410:10:500, in percent",
        "tie": "abs(diff) <= 1e-6 pp, then gamma closest to 1, then smaller gamma",
        "boundary_locks": ["0.50", "1.40"],
        "blocked_if": "gamma=1 is invalid or fewer than two valid gammas",
    })
    if not (OUT / "EXPOSURE_LOG.md").exists():
        (OUT / "EXPOSURE_LOG.md").write_text(
            "# M4 exposure\n\n"
            f"- Frozen at `{now()}`.\n"
            "- Dev seeds 7001 and 7002 are historical. The official test split and the original validation split were already used in earlier stages.\n"
            "- The 0.5 pp tolerance is the decision rule for this comparison, not a general publication threshold.\n"
            "- Non-head eta stays at the previously locked umean 0.00125 and cwmed 0.0025. This is not a joint search over server step size.\n",
            encoding="utf-8",
        )
    errata = OUT / "ERRATA.md"
    if not errata.exists():
        lines = ["# ERRATA", "", "历史 gamma=1 开发运行的复用核对：", ""]
        for note in notes:
            if note["reuse"]:
                lines.append(f"- `{note['key']}` 合格，本轮不重训。")
            else:
                lines.append(f"- `{note['key']}` 不复用：{note['reason']}。")
        errata.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "INVENTORY.json").write_text(json.dumps({
        "written_at": now(),
        "python": sys.version,
        "reuse": notes,
        "confirm_seeds": seeds,
        "output": str(OUT),
    }, indent=2) + "\n", encoding="utf-8")
    (OUT / "CPU_CHECKS.json").write_text(json.dumps({"status": "PASS", "dev_jobs": 32}, indent=2) + "\n", encoding="utf-8")
    print("CPU_CHECKS_OK", flush=True)

def _write_frozen(path, payload):
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        left = {key: value for key, value in old.items() if key != "written_at"}
        right = {key: value for key, value in payload.items() if key != "written_at"}
        if left != right:
            raise RuntimeError(f"refusing to change frozen file {path.name}")
        return
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def _check_identity():
    if Path(__file__).resolve() != CODE / "m4_run.py":
        raise SystemExit("worker is not the frozen m4_run.py")
    frozen = json.loads((OUT / "CODE_MANIFEST.json").read_text(encoding="utf-8"))
    for name in TRACKED:
        if frozen["files"][name] != sha256(CODE / name):
            raise SystemExit(f"hash mismatch {name}")

def _append_jsonl(path, rows):
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

def _trim_jsonl(path, max_round):
    if not path.exists():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row["round"]) <= int(max_round):
            kept.append(line)
    residue = path.with_suffix(path.suffix + ".residue")
    if not residue.exists():
        shutil.copy2(path, residue)
    path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")

def _load_resume(dest):
    import torch

    ckpt = dest / "ckpt.pt"
    if not ckpt.exists():
        return None
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    for name in ("metrics.jsonl", "clients.jsonl", "update_diag.jsonl"):
        _trim_jsonl(dest / name, int(blob["round"]))
    return blob

def _verify_done(dest, job):
    import pandas as pd

    metrics = pd.read_parquet(dest / "metrics.parquet")
    clients = pd.read_parquet(dest / "clients.parquet")
    rounds = [int(v) for v in metrics["round"].tolist()]
    if rounds != list(range(0, int(job["end"]) + 1)):
        raise RuntimeError("metrics rounds are not 0..500")
    eval_rounds = set(range(0, int(job["end"]) + 1, 10))
    for rnd in eval_rounds:
        row = metrics.loc[metrics["round"] == rnd].iloc[0]
        if pd.isna(row["val_acc"]) or pd.isna(row["val_loss"]):
            raise RuntimeError(f"missing validation at {rnd}")
        if job["phase"] == "confirm" and (pd.isna(row["test_acc"]) or pd.isna(row["test_loss"])):
            raise RuntimeError(f"missing test at {rnd}")
    if job["phase"] == "dev" and any("test" in col.lower() for col in metrics.columns):
        raise RuntimeError("dev metrics contain a test column")
    if len(clients) != int(job["end"]) * 10:
        raise RuntimeError(f"expected {int(job['end']) * 10} client rows")
    if not (clients["local_lr"] == 0.01).all():
        raise RuntimeError("logged local learning rate is not 0.01")
    if metrics[["probe_loss", "val_loss", "val_acc"]].notna().any().any():
        numeric = metrics[["probe_loss"]].to_numpy()
        if not pd.isna(numeric).any() and not __import__("numpy").isfinite(numeric).all():
            raise RuntimeError("probe is not finite")
    diag = pd.read_parquet(dest / "update_diag.parquet")
    if job.get("record_diag") and len(diag) != int(job["end"]) // 10:
        raise RuntimeError("update diag is not one row per 10 rounds")
    for field in WINDOW:
        if int(field) not in set(rounds):
            raise RuntimeError("primary window point missing")

def worker(qpath):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(CODE))
    import pandas as pd
    import torch
    from headlr_lib import HeadLRFault, run_headlr
    from train import configure_runtime, get_device

    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    _check_identity()
    assert_resolved(job)
    dest = Path(job["dest"])
    if (dest / "DONE").exists() or (dest / "STOP").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "spec.json").write_text(json.dumps({**job, "start_time": now()}, indent=2) + "\n", encoding="utf-8")
    (dest / "resolved_config.json").write_text(json.dumps(assert_resolved(job), indent=2) + "\n", encoding="utf-8")
    (dest / "launch_hashes.json").write_text(json.dumps({
        "code_manifest": sha256(OUT / "CODE_MANIFEST.json"),
        "data_manifest": sha256(OUT / "DATA_MANIFEST.json"),
        "worker_file": str(Path(__file__).resolve()),
    }, indent=2) + "\n", encoding="utf-8")
    resume = _load_resume(dest)
    cursors = {"metrics": 0, "clients": 0, "diag": 0}

    def on_round(rnd, state, rows, clients, diags):
        _append_jsonl(dest / "metrics.jsonl", rows[cursors["metrics"]:])
        _append_jsonl(dest / "clients.jsonl", clients[cursors["clients"]:])
        _append_jsonl(dest / "update_diag.jsonl", diags[cursors["diag"]:])
        cursors["metrics"] = len(rows)
        cursors["clients"] = len(clients)
        cursors["diag"] = len(diags)
        if rnd % 50 == 0 or rnd == int(job["end"]):
            torch.save({
                "round": int(rnd),
                "t": int(state.t),
                "theta": state.theta.detach().cpu(),
                "m": state.m.detach().cpu(),
                "v": state.v.detach().cpu(),
            }, dest / "ckpt.pt")

    try:
        configure_runtime()
        pack = load_pack(job["full_seed"], include_test=(job["phase"] == "confirm"))
        t0 = time.time()
        rows, clients, diags = run_headlr(job, pack, get_device(), resume=resume, on_round=on_round)
        pd.DataFrame([json.loads(line) for line in (dest / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]).to_parquet(dest / "metrics.parquet", index=False)
        pd.DataFrame([json.loads(line) for line in (dest / "clients.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]).to_parquet(dest / "clients.parquet", index=False)
        diag_lines = (dest / "update_diag.jsonl").read_text(encoding="utf-8").splitlines() if (dest / "update_diag.jsonl").exists() else []
        pd.DataFrame([json.loads(line) for line in diag_lines if line.strip()]).to_parquet(dest / "update_diag.parquet", index=False)
        (dest / "timing.json").write_text(json.dumps({"seconds": time.time() - t0, "resumed_from": None if resume is None else int(resume["round"])}) + "\n", encoding="utf-8")
        _verify_done(dest, job)
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except HeadLRFault as exc:
        (dest / "STOP").write_text(f"{exc.stage} at round {exc.round_idx}: {exc.detail}\n", encoding="utf-8")
        print(f"STOP {job['run_id']}", flush=True)
        raise SystemExit(3)
    except Exception:
        traceback.print_exc()
        (dest / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise SystemExit(1)

def run_smoke():
    _check_identity()
    marker = OUT / "SMOKE_OK.json"
    manifest_sha = sha256(OUT / "CODE_MANIFEST.json")
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved.get("code_manifest_sha256") == manifest_sha:
            print("SMOKE_ALREADY_OK", flush=True)
            return
        raise RuntimeError("smoke marker does not match the frozen manifest")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HEAD_FORBID_TEST"] = "1"
    sys.path.insert(0, str(CODE))
    import pandas as pd
    from headlr_lib import run_headlr
    from mechA_lib import run_mecha
    from train import configure_runtime, get_device

    configure_runtime()
    device = get_device()
    pack = load_pack(7001, include_test=False)
    comparisons = []
    for method, old_server in (("L", "L"), ("H", "H_fc2")):
        old_spec = {
            "run_id": f"smoke_old_{old_server}",
            "phase": "smoke",
            "server": old_server,
            "agg": "cwmed",
            "step": 0.0025,
            "full_seed": 7001,
            "end": 2,
            "record_diag": False,
            "model": "smallcnn",
            "local_lr": 0.01,
        }
        old_rows, *_rest = run_mecha(old_spec, pack, device, record_diag=False)
        new_spec = {
            "run_id": f"smoke_new_{method}_g1.00",
            "phase": "smoke",
            "method": method,
            "agg": "cwmed",
            "gamma": 1.0,
            "step": 0.0025,
            "local_lr": 0.01,
            "full_seed": 7001,
            "end": 2,
            "record_diag": False,
            "model": "smallcnn",
        }
        new_rows, _clients, _diags = run_headlr(new_spec, pack, device)
        old_probe = [float(row["probe_loss"]) for row in old_rows]
        new_probe = [float(row["probe_loss"]) for row in new_rows]
        if old_probe != new_probe:
            raise RuntimeError(f"smoke {method} gamma=1 probe mismatch: {old_probe} vs {new_probe}")
        comparisons.append({"method": method, "probe_equal": True, "rounds": 2})
    extra = [
        ("L", 0.70, True, "smoke_L070_on"),
        ("L", 0.70, False, "smoke_L070_off"),
        ("H", 1.40, True, "smoke_H140"),
    ]
    probes = {}
    for method, gamma, diag, name in extra:
        spec = {
            "run_id": name,
            "phase": "smoke",
            "method": method,
            "agg": "cwmed",
            "gamma": float(gamma),
            "step": 0.0025,
            "local_lr": 0.01,
            "full_seed": 7001,
            "end": 2,
            "record_diag": diag,
            "model": "smallcnn",
        }
        rows, _c, diags = run_headlr(spec, pack, device)
        probes[name] = [float(row["probe_loss"]) for row in rows]
        if diag and not diags:
            raise RuntimeError(f"{name} did not record diag")
    if probes["smoke_L070_on"] != probes["smoke_L070_off"]:
        raise RuntimeError("diag switch changed probe_loss")
    marker.write_text(json.dumps({
        "code_manifest_sha256": manifest_sha,
        "comparisons": comparisons,
        "diag_on_off_identical": True,
        "smoke_rounds": 16,
        "note": "L_1 and H_1 matched the on-machine legacy run_mecha entry for two rounds at probe_loss. No historical 500-round log was used as the smoke target.",
    }, indent=2) + "\n", encoding="utf-8")
    print("SMOKE_OK rounds=16", flush=True)
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _gpu_used():
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    used, total = [int(part.strip()) for part in proc.stdout.splitlines()[0].split(",")]
    return used, total

def _launch(job):
    qpath = OUT / "queue" / f"{job['run_id']}.json"
    qpath.parent.mkdir(parents=True, exist_ok=True)
    qpath.write_text(json.dumps(job) + "\n", encoding="utf-8")
    log_path = OUT / "logs" / f"{job['run_id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [str(PY), "-u", str(Path(__file__).resolve()), "worker", str(qpath)],
        cwd=str(CODE), stdout=handle, stderr=subprocess.STDOUT,
    )
    return proc, handle, time.time()

def _run_jobs(jobs, choose_width):
    pending = [job for job in jobs if not ((Path(job["dest"]) / "DONE").exists() or (Path(job["dest"]) / "STOP").exists())]
    done = []
    measurements = []
    chosen = 1
    peak = 0
    if choose_width:
        for width in (1, 2, 3):
            if len(pending) < width:
                break
            batch = [pending.pop(0) for _ in range(width)]
            seconds, batch_done, batch_peak, stopped = _run_width(batch, width)
            done.extend(batch_done)
            peak = max(peak, batch_peak)
            rounds = sum(int(job["end"]) for job in batch)
            rate = rounds / seconds if seconds > 0 else 0.0
            measurements.append({
                "width": width, "wall_seconds": seconds, "rounds": rounds,
                "rounds_per_wall_second": rate, "peak_mib": batch_peak,
            })
            mem_ok = batch_peak <= MEMA_HEADROOM * _gpu_used()[1]
            if width == 1:
                chosen = 1
            elif mem_ok and rate >= measurements[chosen - 1]["rounds_per_wall_second"] * THROUGHPUT_GAIN:
                chosen = width
            if stopped:
                _write_throughput(measurements, chosen, peak, aborted=True)
                return done, True
        _write_throughput(measurements, chosen, peak, aborted=False)
        remaining = len(pending)
        if measurements:
            rate = measurements[chosen - 1]["rounds_per_wall_second"]
            eta_min = (remaining * 500 / rate / 60.0) if rate else None
            message = (
                f"吞吐测量后采纳并发 {chosen}。合计吞吐 {rate:.2f} 轮/墙钟秒，"
                f"测量峰值显存 {peak} MiB。剩余 {remaining} 条正式任务预计约 {eta_min:.1f} 分钟。\n"
            )
            (OUT / "ETA.md").write_text(message, encoding="utf-8")
            print(message.strip(), flush=True)
    else:
        chosen_path = OUT / "THROUGHPUT.json"
        chosen = int(json.loads(chosen_path.read_text(encoding="utf-8"))["chosen_width"]) if chosen_path.exists() else 3
    if pending:
        _seconds, done, _peak, stopped = _drain(pending, chosen, done)
        if stopped:
            return done, True
    return done, False

def _write_throughput(measurements, chosen, peak, aborted):
    (OUT / "THROUGHPUT.json").write_text(json.dumps({
        "written_at": now(),
        "measurements": measurements,
        "chosen_width": chosen,
        "peak_mib": peak,
        "aborted": aborted,
        "rule": "raise width only when peak memory stays within 85% and rounds per wall second rise by at least 10%",
    }, indent=2) + "\n", encoding="utf-8")

def _run_width(batch, width):
    return _drain(batch, width, [])

def _drain(batch, width, done):
    pending = list(batch)
    active = []
    peak = 0
    stopped = False
    t0 = time.time()
    while pending or active:
        while pending and len(active) < width and not stopped:
            job = pending.pop(0)
            dest = Path(job["dest"])
            if (dest / "DONE").exists() or (dest / "STOP").exists():
                done.append({"run_id": job["run_id"], "rc": 0 if (dest / "DONE").exists() else 3, "seconds": 0.0})
                continue
            proc, handle, started = _launch(job)
            active.append((job, proc, handle, started))
            print(f"start {job['run_id']}", flush=True)
        if not active:
            break
        time.sleep(5)
        used, _total = _gpu_used()
        peak = max(peak, used)
        still = []
        for job, proc, handle, started in active:
            rc = proc.poll()
            if rc is None:
                still.append((job, proc, handle, started))
                continue
            handle.close()
            seconds = time.time() - started
            print(f"exit {job['run_id']} rc={rc} seconds={seconds:.1f}", flush=True)
            if rc == 0:
                done.append({"run_id": job["run_id"], "rc": 0, "seconds": seconds})
            elif rc == 3:
                done.append({"run_id": job["run_id"], "rc": 3, "seconds": seconds})
            else:
                action = _retry_or_stop(job)
                if action == "resume" or action == "restart":
                    pending.append(job)
                else:
                    stopped = True
                    pending.clear()
                    done.append({"run_id": job["run_id"], "rc": rc, "seconds": seconds, "aborted": True})
                    print(f"ABORT_QUEUE {job['run_id']}", flush=True)
        active = still
    return time.time() - t0, done, peak, stopped

def _retry_or_stop(job):
    dest = Path(job["dest"])
    if (dest / "STOP").exists():
        return "stop"
    if (dest / "ckpt.pt").exists():
        failed = dest / "FAILED"
        if failed.exists():
            shutil.copy2(failed, dest / "residue_resume_FAILED.txt")
            failed.unlink()
        return "resume"
    counter = dest / "scratch_restarts.json"
    count = 0
    if counter.exists():
        count = int(json.loads(counter.read_text(encoding="utf-8"))["count"])
    count += 1
    counter.write_text(json.dumps({"count": count}) + "\n", encoding="utf-8")
    if count > 2:
        return "stop"
    for name in ("metrics.jsonl", "clients.jsonl", "update_diag.jsonl", "FAILED"):
        path = dest / name
        if path.exists():
            shutil.copy2(path, dest / f"residue_{count}_{name}")
            path.unlink()
    return "restart"

def _write_pending_paper():
    dest = OUT / "paper_draft"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "draft.md").write_text(
        "# 论文初稿（M4 结果待填）\n\n"
        "研究问题：在原 CIFAR-10 SmallCNN 的完整训练里，真实逐张量分母 L 只调整分类头步幅，能否补偿分类头逐坐标分母 H 对坐标中位数的选择性缓解。\n\n"
        "方法：L 的每个参数张量用一个 RMS 分母；H 只在 fc2.weight 和 fc2.bias 上用逐坐标分母，其余与 L 相同。两边的分类头更新再乘同一个固定 gamma。gamma=1 走原来的更新。非头部服务器步长不重新搜索。\n\n"
        "M4 主结果：pending。训练结束前不填数值。\n\n"
        "相关工作只在核对原文后写入。当前不列 DOI。待核对：FedAdam 原文，以及坐标中位数聚合的原文。\n",
        encoding="utf-8",
    )
    (dest / "figure_list.csv").write_text("figure_id,status,data\nF1,pending,confirm per-seed effects\n", encoding="utf-8")
    (dest / "source_check.md").write_text(
        "# 来源核对\n\n| 主张 | 状态 |\n|---|---|\n| FedAdam 的定义 | 待核对原文，不写 DOI |\n| 坐标中位数 | 待核对原文，不写 DOI |\n| 本轮 0.5 pp 规则 | 来自 M4 执行说明，不是外部预注册 |\n",
        encoding="utf-8",
    )

def start():
    run_cpu_checks()
    _write_pending_paper()
    run_smoke()
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    fresh = [job for job in plan["jobs"] if not job.get("reused_historical")]
    done, aborted = _run_jobs(fresh, choose_width=True)
    (OUT / "POOL_DEV.json").write_text(json.dumps({"jobs": done, "aborted": aborted}, indent=2) + "\n", encoding="utf-8")
    if aborted:
        (OUT / "FAULT_REPORT.md").write_text("开发队列在两次从头重启后仍失败，确认队列没有启动。\n", encoding="utf-8")
        return
    from summarize_m4 import select_and_confirm_plan
    confirm = select_and_confirm_plan()
    if confirm is None:
        return
    done_c, aborted_c = _run_jobs(confirm, choose_width=False)
    (OUT / "POOL_CONFIRM.json").write_text(json.dumps({"jobs": done_c, "aborted": aborted_c}, indent=2) + "\n", encoding="utf-8")
    if aborted_c:
        (OUT / "FAULT_REPORT.md").write_text("确认队列在两次从头重启后仍失败。正式容差规则只使用完整配对。\n", encoding="utf-8")
    from summarize_m4 import summarize
    summarize()

def status():
    if not (OUT / "RUN_PLAN.json").exists():
        print(json.dumps({"dev": "NO_PLAN"}))
        return
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    counts = {"DONE": 0, "STOP": 0, "FAILED": 0, "PENDING": 0, "REUSED": 0}
    for job in plan["jobs"]:
        if job.get("reused_historical"):
            counts["REUSED"] += 1
            continue
        dest = Path(job["dest"])
        if (dest / "DONE").exists():
            counts["DONE"] += 1
        elif (dest / "STOP").exists():
            counts["STOP"] += 1
        elif (dest / "FAILED").exists():
            counts["FAILED"] += 1
        else:
            counts["PENDING"] += 1
    print(json.dumps(counts), flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "checks":
        run_cpu_checks()
    elif cmd == "smoke":
        run_cpu_checks()
        run_smoke()
    elif cmd == "worker":
        worker(sys.argv[2])
    elif cmd == "start":
        start()
    elif cmd == "status":
        status()
    else:
        raise SystemExit(f"unknown command: {cmd}")
