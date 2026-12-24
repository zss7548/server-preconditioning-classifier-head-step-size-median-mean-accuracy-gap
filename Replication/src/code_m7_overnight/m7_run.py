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
OUT = PROJECT / "out" / "m7_overnight"
M4 = PROJECT / "out" / "m4_final_headlr"
M6 = PROJECT / "out" / "m6_freeze_probe"
PREVIEW = PROJECT / "out" / "preview"
PY = Path(sys.executable)
TZ = timezone(timedelta(hours=8))
CORE = {"A1", "A2", "B"}
TRACKED = (
    "m7_train.py", "m7_keys.py", "pv_lib.py", "phaseE_lib.py", "mechA_lib.py",
    "model.py", "server.py", "aggregators.py", "train.py", "data.py", "derive.py",
    "gate_lib.py", "canon/aggregate.py",
)

from m7_keys import (
    AGGS, DEADLINE, GAMMAS, HIST, METHODS, RHOS, RN_ETA, SEED_BLOCKS, STOP_DISPATCH, SWAP, T0, dec_text, method_of,
)

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def stamp(text):
    return datetime.fromisoformat(text)

def log(message):
    line = f"{now()} {message}"
    print(line, flush=True)
    path = OUT / "logs" / "supervisor.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def _rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def _client_key(rows):
    return [(int(row["round"]), int(row["client_id"]), int(row["n_i"]), int(row["K_i"])) for row in rows]

def choose_seeds():
    used = set()
    for path in (PROJECT / "out").rglob("spec.json"):
        if "m7_overnight" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for block in SEED_BLOCKS:
            for seed in block:
                if f'"full_seed": {seed}' in text:
                    used.add(seed)
    for block in SEED_BLOCKS:
        if any(seed in used for seed in block):
            continue
        return list(block), sorted(used)
    raise RuntimeError("no unused seed block")

def ensure_partitions(seeds):
    os.environ["HEAD_FORBID_TEST"] = "1"
    os.environ.pop("M7_CONFIRM_TEST", None)
    import numpy as np
    import pv_lib as pv

    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy").astype(np.int64)
    base = pv.load_base(include_test=False)
    pool = np.ones(50000, dtype=bool)
    pool[val_idx] = False
    pool_idx = np.flatnonzero(pool).astype(np.int64)
    y_pool = base["y_numpy"][pool_idx]
    out = {}
    for seed in seeds:
        dest = OUT / "splits" / f"partition_{seed}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            clients, _moved = pv.build_partition(y_pool, seed)
            np.savez(dest, **{f"c{i}": clients[i] for i in range(100)})
        out[str(seed)] = {"path": str(dest), "sha256": sha256_file(dest)}
    return {
        "val_idx_sha256": sha256_file(PREVIEW / "splits" / "val_idx.npy"),
        "partitions": out,
    }

def load_pack(seed, include_test):
    import numpy as np
    import pv_lib as pv

    if include_test:
        if os.environ.get("M7_CONFIRM_TEST") != "1":
            raise RuntimeError("refusing to load the test split without the M7 lock")
        os.environ.pop("HEAD_FORBID_TEST", None)
    else:
        os.environ["HEAD_FORBID_TEST"] = "1"
    base = pv.load_base(include_test=include_test)
    val_idx = np.load(PREVIEW / "splits" / "val_idx.npy").astype(np.int64)
    if int(seed) in (7001, 7002):
        part = PREVIEW / "splits" / f"partition_{int(seed)}.npz"
    else:
        part = OUT / "splits" / f"partition_{int(seed)}.npz"
    blob = np.load(part)
    clients = [blob[f"c{i}"] for i in range(100)]
    pack = pv.preview_pack(base, val_idx, clients)
    if include_test and not pack.test_loaded:
        raise RuntimeError("test split missing")
    if not include_test and pack.test_loaded:
        raise RuntimeError("test split loaded")
    return pack

def cpu_checks():
    os.environ["HEAD_FORBID_TEST"] = "1"
    import torch
    from aggregators import coordinate_median
    from m7_probe import objective_and_grad
    from m7_train import HEADS, apply_step, candidate_update
    from model import SmallCNN, flatten_params
    import gate_lib as gate
    import mechA_lib as mech
    import pv_lib as pv
    from server import initial_state

    for key in list(GAMMAS) + list(RHOS):
        dec_text(key)
    net = SmallCNN()
    if sum(p.numel() for p in net.parameters()) != 268746:
        raise RuntimeError("parameter count")
    slices = gate.param_slices(net)
    head = HEADS["smallcnn"]
    theta = flatten_params(net).detach().clone()
    cfg = pv.make_cfg(0.0025, 4)
    state = initial_state(theta.clone(), cfg)
    state.v = torch.rand_like(theta) * 0.01
    state.t = 3
    g = torch.randn(theta.shape)
    t0 = int(state.t)
    m_hat, v_hat = mech.adam_beta1_zero(state, g.clone())
    if int(state.t) != t0 + 1:
        raise RuntimeError("moment")
    base = candidate_update(m_hat, v_hat, 0.0025, state.eps, slices, "L", "1.00", 4, head)
    scaled = candidate_update(m_hat, v_hat, 0.0025, state.eps, slices, "L", "0.015625", 4, head)
    for name, start, end in slices:
        if name not in head and not torch.equal(base[start:end], scaled[start:end]):
            raise RuntimeError("non-head scaled")
    parts = [(cid, 10, torch.tensor([float(9 - cid)])) for cid in range(10)]
    if float(coordinate_median(parts)[0]) != 4.5:
        raise RuntimeError("median")
    left = initial_state(theta.clone(), cfg)
    right = initial_state(theta.clone(), cfg)
    left.v = torch.rand_like(theta) * 0.01
    right.v = left.v.clone()
    right.t = left.t
    init = left.theta.detach().clone()
    eff_l, _ = apply_step(left, g.clone(), 0.0025, slices, "L", "0", 4, "sf", init, head)
    eff_h, _ = apply_step(right, g.clone(), 0.0025, slices, "H", "0", 4, "sf", init.clone(), head)
    if not torch.equal(eff_l, eff_h):
        raise RuntimeError("gamma 0 L and H differ")
    import numpy as np
    features = np.random.default_rng(1).normal(size=(20, 4))
    labels = np.random.default_rng(2).integers(0, 10, size=20)
    vec = np.random.default_rng(3).normal(size=10 * 4 + 10) * 0.01
    _value, grad, _ce = objective_and_grad(vec, features, labels, 0.001, 10)
    step = 1e-6
    for index in range(0, len(vec), 13):
        plus, minus = vec.copy(), vec.copy()
        plus[index] += step
        minus[index] -= step
        left_v, _, _ = objective_and_grad(plus, features, labels, 0.001, 10)
        right_v, _, _ = objective_and_grad(minus, features, labels, 0.001, 10)
        if abs((left_v - right_v) / (2 * step) - grad[index]) > 1e-4:
            raise RuntimeError("probe gradient")
    return {"ok": True}

def _job(group, block, method, agg, panel, seed, slot, model="smallcnn", end=500, depends=None, start_round=0):
    spec = method_of(method)
    eta_table = {"historical": HIST, "swapped": SWAP, "rn": RN_ETA}[panel]
    eta = eta_table[agg]
    local = "0.2" if model == "rn8gn" else "0.01"
    prefix = group.lower()
    run_id = f"{prefix}_{method}_{agg}_e{eta}_s{seed}"
    snaps = [0, 500]
    if group in ("A1", "B", "E1", "E2"):
        snaps = [0, 100, 300, 500]
    if end == 1000:
        snaps = [1000]
    return {
        "run_id": run_id, "group": group, "block": block, "phase": "confirm",
        "model": model, "method_key": method, "server": spec["server"], "gamma": spec["gamma"],
        "freeze_mode": spec["freeze"], "rho": spec["rho"], "agg": agg, "eta": eta,
        "eta_panel": panel, "local_lr": local, "full_seed": int(seed), "seed_slot": slot,
        "end": int(end), "start_round": int(start_round), "record_diag": True,
        "snap_rounds": snaps, "depends": depends,
        "resume_from": None if not depends else str(Path(depends) / "checkpoints" / "round_0500.pt"),
        "dest": str(OUT / "confirm" / run_id),
    }

def build_jobs(seeds):
    slots = [f"s{i + 1}" for i in range(8)]
    jobs = []
    def add(group, methods, panel, model="smallcnn", end=500, parent=None, seed_slice=slice(0, 8)):
        chosen = list(zip(seeds, slots))[seed_slice]
        block = group
        if group in ("F", "G", "H"):
            for seed, slot in chosen:
                for method in methods:
                    for agg in AGGS:
                        depends = None
                        if parent:
                            depends = str(OUT / "confirm" / f"{parent.lower()}_{method}_{agg}_e{HIST[agg]}_s{seed}")
                        item = _job(group, f"{group}-{slot}", method, agg, panel, seed, slot, model, end, depends, 500 if end == 1000 else 0)
                        jobs.append(item)
            return
        for seed, slot in chosen:
            for method in methods:
                for agg in AGGS:
                    depends = None
                    if parent:
                        depends = str(OUT / "confirm" / f"{parent.lower()}_{method}_{agg}_e{HIST[agg]}_s{seed}")
                    jobs.append(_job(group, block, method, agg, panel, seed, slot, model, end, depends, 500 if end == 1000 else 0))
    add("A1", ("L1", "SF", "FF", "Lt"), "historical")
    add("A2", ("H1", "Ht"), "historical")
    add("B", ("L1", "SF", "FF"), "swapped")
    add("C", ("R25", "R50", "R200"), "historical")
    add("D", ("SF", "FF"), "historical", end=1000, parent="A1")
    add("E1", ("L1", "SF", "FF"), "rn", model="rn8gn", seed_slice=slice(0, 4))
    add("E2", ("L1", "SF", "FF"), "rn", model="rn8gn", seed_slice=slice(4, 8))
    add("F", ("Lt", "Ht", "H1"), "swapped")
    add("G", ("L1", "Lt"), "historical", end=1000, parent="A1")
    add("H", ("R25", "R50", "R200"), "swapped")
    return jobs

def legal_job(job):
    spec = method_of(job["method_key"])
    if job["gamma"] != spec["gamma"] or job["rho"] != spec["rho"] or job["freeze_mode"] != spec["freeze"]:
        raise RuntimeError(f"method identity mismatch {job['run_id']}")
    dec_text(job["eta"])
    dec_text(job["local_lr"])
    if job["phase"] == "confirm" and os.environ.get("M7_CONFIRM_TEST") != "1":
        raise RuntimeError("confirm worker missing the test lock")
    if job["phase"] == "smoke" and (int(job["full_seed"]) != 7001 or int(job["end"]) != 20 or job.get("eval_test")):
        raise RuntimeError("smoke is outside the allowlist")
    return True

def _append(path, rows):
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

def _stream(rows):
    digest = hashlib.sha256()
    for rnd, cid, n_i, k_i in _client_key(rows):
        digest.update(f"{rnd},{cid},{n_i},{k_i}\n".encode("ascii"))
    return digest.hexdigest()

def _check_stream(job, rows):
    if int(job.get("start_round", 0)) != 0 or job["phase"] != "confirm":
        return
    dest = OUT / "streams" / f"{int(job['full_seed'])}.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = _stream(rows)
    if dest.exists():
        if dest.read_text(encoding="utf-8").strip() != digest:
            raise RuntimeError("STREAM client sequence does not match this seed")
        return
    try:
        fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if dest.read_text(encoding="utf-8").strip() != digest:
            raise RuntimeError("STREAM client sequence does not match this seed")
        return
    os.write(fd, (digest + "\n").encode("ascii"))
    os.close(fd)

def worker(qpath):
    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    want_test = job["phase"] == "confirm" or bool(job.get("eval_test"))
    if want_test:
        os.environ["M7_CONFIRM_TEST"] = "1"
        os.environ.pop("HEAD_FORBID_TEST", None)
    else:
        os.environ["HEAD_FORBID_TEST"] = "1"
        os.environ.pop("M7_CONFIRM_TEST", None)
    sys.path.insert(0, str(CODE))
    from m7_train import M7Fault, run_m7
    from train import configure_runtime, get_device
    import pandas as pd

    legal_job(job)
    frozen = json.loads((OUT / "CODE_MANIFEST.json").read_text(encoding="utf-8"))
    for name, digest in frozen["files"].items():
        if sha256_file(CODE / name) != digest:
            raise SystemExit(f"hash mismatch {name}")
    dest = Path(job["dest"])
    if (dest / "DONE").exists() or (dest / "STOP").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.jsonl", "clients.jsonl", "update_diag.jsonl", "freeze_trace.jsonl"):
        path = dest / name
        if path.exists():
            residue = dest / f"residue_{name}"
            if not residue.exists():
                shutil.copy2(path, residue)
            path.unlink()
    (dest / "spec.json").write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
    cursors = {"metrics": 0, "clients": 0, "diag": 0, "trace": 0}

    def on_round(_rnd, _state, rows, clients, diags, traces):
        _append(dest / "metrics.jsonl", rows[cursors["metrics"]:])
        _append(dest / "clients.jsonl", clients[cursors["clients"]:])
        _append(dest / "update_diag.jsonl", diags[cursors["diag"]:])
        _append(dest / "freeze_trace.jsonl", traces[cursors["trace"]:])
        cursors.update(metrics=len(rows), clients=len(clients), diag=len(diags), trace=len(traces))

    try:
        configure_runtime()
        pack = load_pack(int(job["full_seed"]), want_test)
        t0 = time.time()
        resume = job.get("resume_from")
        rows, clients, diags, traces = run_m7(job, pack, get_device(), on_round=on_round, resume_path=resume)
        _check_stream(job, _rows(dest / "clients.jsonl"))
        pd.DataFrame(rows).to_parquet(dest / "metrics.parquet", index=False)
        pd.DataFrame(clients).to_parquet(dest / "clients.parquet", index=False)
        pd.DataFrame(diags).to_parquet(dest / "update_diag.parquet", index=False)
        pd.DataFrame(traces).to_parquet(dest / "freeze_trace.parquet", index=False)
        (dest / "timing.json").write_text(json.dumps({"seconds": time.time() - t0}) + "\n", encoding="utf-8")
        _verify(dest, job)
        (dest / "DONE").write_text("ok\n", encoding="utf-8")
        print(f"DONE {job['run_id']}", flush=True)
    except M7Fault as exc:
        (dest / "STOP").write_text(f"round={exc.round_idx} stage={exc.stage} detail={exc.detail}\n", encoding="utf-8")
        print(f"STOP {job['run_id']}", flush=True)
        raise SystemExit(3)
    except Exception:
        (dest / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()
        raise SystemExit(1)

def _verify(dest, job):
    import pandas as pd

    metrics = pd.read_parquet(dest / "metrics.parquet")
    start = int(job.get("start_round") or 0)
    end = int(job["end"])
    expected = list(range(start, end + 1)) if start == 0 else list(range(start + 1, end + 1))
    if [int(v) for v in metrics["round"].tolist()] != expected:
        raise RuntimeError("metric rounds are incomplete")
    if job["phase"] == "confirm":
        clients = pd.read_parquet(dest / "clients.parquet")
        if len(clients) != (end - start) * 10:
            raise RuntimeError("client count")
        points = [rnd for rnd in range(10, end + 1, 10) if rnd > start]
        have = set(int(v) for v in metrics.loc[metrics["test_acc"].notna(), "round"].tolist())
        if not set(points).issubset(have):
            raise RuntimeError("missing test evaluation")
        if job["freeze_mode"] in ("sf", "ff"):
            trace = _rows(dest / "freeze_trace.jsonl")
            if any(not row["head_equal_init"] for row in trace):
                raise RuntimeError("frozen head moved")
        if job["freeze_mode"] == "ff" or job["rho"] == "0":
            trace = _rows(dest / "freeze_trace.jsonl")
            if any(float(row["max_client_head_disp"]) != 0.0 for row in trace):
                raise RuntimeError("FF head displacement")

def _gpu():
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return 0, 0
    used, total = [int(part.strip()) for part in proc.stdout.splitlines()[0].split(",")]
    return used, total

def _launch(job):
    qpath = OUT / "queue" / f"{job['run_id']}.json"
    qpath.parent.mkdir(parents=True, exist_ok=True)
    qpath.write_text(json.dumps(job) + "\n", encoding="utf-8")
    log_path = OUT / "logs" / f"{job['run_id']}.log"
    handle = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen([str(PY), "-u", str(CODE / "m7_run.py"), "worker", str(qpath)], cwd=str(CODE), stdout=handle, stderr=subprocess.STDOUT)
    return {"proc": proc, "handle": handle, "job": job, "t0": time.time()}

def _parent_state(job):
    if not job.get("depends"):
        return "none"
    dest = Path(job["depends"])
    if (dest / "STOP").exists():
        return "dead"
    if (dest / "DONE").exists() and (dest / "checkpoints" / "round_0500.pt").exists():
        return "ready"
    return "wait"

def _compare_history(new_id, old_metrics, old_clients):
    new = {int(row["round"]): row for row in _rows(OUT / "smoke" / new_id / "metrics.jsonl")}
    old = {int(row["round"]): row for row in _rows(old_metrics)}
    bad = []
    for rnd in (10, 20):
        if abs(float(new[rnd]["val_acc"]) - float(old[rnd]["val_acc"])) > 1e-6:
            bad.append(f"acc {rnd}")
        if abs(float(new[rnd]["val_loss"]) - float(old[rnd]["val_loss"])) > 1e-5:
            bad.append(f"loss {rnd}")
    new_key = _client_key(_rows(OUT / "smoke" / new_id / "clients.jsonl"))
    old_key = [item for item in _client_key(_rows(old_clients)) if item[0] <= 20]
    return bad, new_key == old_key

def local_step_check():
    os.environ["HEAD_FORBID_TEST"] = "1"
    import torch
    from derive import derive
    from m7_train import HEADS
    from phaseE_lib import create_vary_model, install_vary_all
    from train import configure_runtime, get_device
    import numpy as np

    configure_runtime()
    device = get_device()
    pack = load_pack(7001, False)
    install_vary_all(7001)
    model = create_vary_model(device, 7001)
    head = HEADS["smallcnn"]
    idx = pack.clients[0]
    order = np.random.default_rng(derive("local_order", 1, 0, 7001)).permutation(len(idx))
    batches = [idx[order[i:i + 32]] for i in (0, 32)]
    base = {name: param.detach().clone() for name, param in model.named_parameters()}

    def step(start, batch, freeze):
        for name, param in model.named_parameters():
            param.data.copy_(start[name])
            param.requires_grad_(True)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0)
        xs = pack.x_pool[torch.from_numpy(np.ascontiguousarray(batch))].to(device)
        ys = pack.y_pool[torch.from_numpy(np.ascontiguousarray(batch))].to(device)
        opt.zero_grad(set_to_none=False)
        loss = torch.nn.functional.cross_entropy(model(xs), ys)
        loss.backward()
        if freeze:
            for name, param in model.named_parameters():
                if name in head and param.grad is not None:
                    param.grad = None
        opt.step()
        return {name: param.detach().clone() for name, param in model.named_parameters()}

    def backbone(state):
        return torch.cat([state[name].detach().flatten() for name, _param in model.named_parameters() if name not in head])

    sf1 = step(base, batches[0], False)
    ff1 = step(base, batches[0], True)
    if not torch.equal(backbone(sf1), backbone(ff1)):
        raise RuntimeError("first local step backbone differs between SF and FF")
    sf2 = step(sf1, batches[1], False)
    ff2 = step(ff1, batches[1], True)
    dsf = backbone(sf2) - backbone(sf1)
    dff = backbone(ff2) - backbone(ff1)
    cosine = float(torch.nn.functional.cosine_similarity(dsf, dff, dim=0).item())
    return {"step1_equal": True, "step2_cosine": cosine, "step2_norm_sf": float(dsf.norm().item()), "step2_norm_ff": float(dff.norm().item())}

def _run_batch(jobs):
    active = []
    pending = list(jobs)
    failed = []
    while pending or active:
        while pending and len(active) < 3:
            active.append(_launch(pending.pop(0)))
            log(f"start {active[-1]['job']['run_id']}")
        if not active:
            break
        time.sleep(2)
        still = []
        for item in active:
            rc = item["proc"].poll()
            if rc is None:
                still.append(item)
                continue
            item["handle"].close()
            log(f"exit {item['job']['run_id']} rc={rc}")
            if rc != 0:
                failed.append(item["job"]["run_id"])
        active = still
    return failed

def precheck(seeds):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    checks = cpu_checks()
    _dump(OUT / "CPU_CHECKS.json", {"written_at": now(), **checks})
    step = local_step_check()
    _dump(OUT / "LOCAL_STEP.json", {"written_at": now(), **step})
    log(f"LOCAL_STEP cosine {step['step2_cosine']}")
    smoke = []
    mapping = {
        "L1": (M4 / "dev" / "dev_L_cwmed_g1.00_s7001", "1.00", "normal", "1", "L"),
        "Lt": (M6 / "dev" / "dev_L_cwmed_g0.015625_s7001", "0.015625", "normal", "1", "L"),
        "SF": (M6 / "dev" / "dev_SF_cwmed_g0_s7001", "0", "sf", "1", "L"),
        "FF": (M6 / "dev" / "dev_FF_cwmed_g0_s7001", "0", "ff", "0", "L"),
        "Ht": (M6 / "dev" / "dev_H_cwmed_g0.015625_s7001", "0.015625", "normal", "1", "H"),
        "H1": (M4 / "dev" / "dev_H_cwmed_g1.00_s7001", "1.00", "normal", "1", "H"),
    }
    for method, (root, gamma, freeze, rho, server) in mapping.items():
        run_id = f"smoke_{method}_cwmed_s7001"
        smoke.append({
            "run_id": run_id, "group": "smoke", "block": "smoke", "phase": "smoke",
            "model": "smallcnn", "method_key": method, "server": server, "gamma": gamma,
            "freeze_mode": freeze, "rho": rho, "agg": "cwmed", "eta": "0.0025",
            "eta_panel": "historical", "local_lr": "0.01", "full_seed": 7001, "seed_slot": "dev",
            "end": 20, "start_round": 0, "record_diag": True, "snap_rounds": [0, 20],
            "depends": None, "resume_from": None, "dest": str(OUT / "smoke" / run_id),
            "history": str(root),
        })
    write_freeze(seeds, smoke_only=True)
    failed = _run_batch([job for job in smoke if not (Path(job["dest"]) / "DONE").exists()])
    notes = []
    ok = not failed
    for job in smoke:
        root = Path(job["history"])
        if not (Path(job["dest"]) / "DONE").exists():
            ok = False
            notes.append(f"{job['run_id']} did not finish")
            continue
        bad, clients_ok = _compare_history(job["run_id"], root / "metrics.jsonl", root / "clients.jsonl")
        if bad or not clients_ok:
            ok = False
        notes.append(f"{job['run_id']} bad={bad or 'none'} clients={clients_ok} history={root.name}")
    branch = _test_branch()
    resume = _resume_check()
    (OUT / "SMOKE_REPORT.md").write_text(
        "# M7 smoke\n\n" + "\n".join(f"- {line}" for line in notes) + f"\n\n测试分支 {branch}。断点 {resume}。H1 对照的是 M4 的同配置，因为 M5 没有单独的 gamma 1.00 运行。\n",
        encoding="utf-8",
    )
    if not ok or not branch["ok"]:
        raise RuntimeError("precheck failed")
    _dump(OUT / "SMOKE_OK.json", {"written_at": now(), "resume_ok": resume["ok"]})
    log("PRECHECK_OK")
    return resume["ok"]

def _test_branch():
    jobs = []
    for name, flag in (("off", False), ("on", True)):
        jobs.append({
            "run_id": f"check_test_{name}", "phase": "check", "model": "smallcnn", "method_key": "L1",
            "server": "L", "gamma": "1.00", "freeze_mode": "normal", "rho": "1", "agg": "cwmed",
            "eta": "0.0025", "eta_panel": "historical", "local_lr": "0.01", "full_seed": 7001,
            "end": 2, "start_round": 0, "record_diag": True, "snap_rounds": [2], "eval_test": flag,
            "depends": None, "resume_from": None, "dest": str(OUT / "checks" / f"test_{name}"),
        })
    failed = _run_batch([job for job in jobs if not (Path(job["dest"]) / "DONE").exists()])
    if failed:
        return {"ok": False, "failed": failed}
    import torch
    left = torch.load(OUT / "checks" / "test_off" / "checkpoints" / "round_0002.pt", map_location="cpu", weights_only=False)
    right = torch.load(OUT / "checks" / "test_on" / "checkpoints" / "round_0002.pt", map_location="cpu", weights_only=False)
    same = torch.equal(left["theta"], right["theta"]) and int(left["t"]) == int(right["t"])
    return {"ok": bool(same)}

def _resume_check():
    full = {
        "run_id": "check_resume_full", "phase": "check", "model": "smallcnn", "method_key": "L1",
        "server": "L", "gamma": "1.00", "freeze_mode": "normal", "rho": "1", "agg": "cwmed",
        "eta": "0.0025", "eta_panel": "historical", "local_lr": "0.01", "full_seed": 7001,
        "end": 4, "start_round": 0, "record_diag": True, "snap_rounds": [0, 2, 4],
        "depends": None, "resume_from": None, "dest": str(OUT / "checks" / "resume_full"),
    }
    _run_batch([full] if not (Path(full["dest"]) / "DONE").exists() else [])
    part = dict(full)
    part.update({
        "run_id": "check_resume_part", "end": 4, "start_round": 2,
        "snap_rounds": [4], "resume_from": str(OUT / "checks" / "resume_full" / "checkpoints" / "round_0002.pt"),
        "dest": str(OUT / "checks" / "resume_part"),
    })
    _run_batch([part] if not (Path(part["dest"]) / "DONE").exists() else [])
    import torch
    left = torch.load(OUT / "checks" / "resume_full" / "checkpoints" / "round_0004.pt", map_location="cpu", weights_only=False)
    right = torch.load(OUT / "checks" / "resume_part" / "checkpoints" / "round_0004.pt", map_location="cpu", weights_only=False)
    same = torch.equal(left["theta"], right["theta"]) and torch.equal(left["v"], right["v"]) and int(left["t"]) == int(right["t"])
    return {"ok": bool(same)}

def write_freeze(seeds, smoke_only=False):
    files = {name: sha256_file(CODE / name) for name in TRACKED}
    payload = {"written_at": now(), "files": files}
    path = OUT / "CODE_MANIFEST.json"
    if path.exists() and not smoke_only:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["files"] != files and any((OUT / "confirm").glob("*/DONE")):
            raise RuntimeError("frozen code changed after a confirm run")
    _dump(path, payload)
    if smoke_only:
        return
    data = ensure_partitions(seeds)
    _dump(OUT / "DATA_MANIFEST.json", {"written_at": now(), **data, "test_split": "loaded only when M7_CONFIRM_TEST=1"})
    jobs = build_jobs(seeds)
    _dump(OUT / "RUN_PLAN.json", {"written_at": now(), "seeds": seeds, "slots": [f"s{i + 1}" for i in range(8)], "jobs": jobs})
    _dump(OUT / "FIXED_CONFIGS.json", {"methods": METHODS, "historical": HIST, "swapped": SWAP, "rn": RN_ETA, "primary": list(range(410, 501, 10))})
    _dump(OUT / "FREEZE_LOCK.json", {"t0": T0, "deadline": DEADLINE, "stop_dispatch": STOP_DISPATCH, "primary": ["I(SF,L1)", "I(SF,FF)"], "alpha": 0.05})
    if not (OUT / "EXPOSURE_LOG.md").exists():
        (OUT / "EXPOSURE_LOG.md").write_text(
            f"# 暴露\n\n{now()} 测试集在 M4 确认里已经用过。M7 的训练种子是新的。调度不读取测试排名。\n",
            encoding="utf-8",
        )
    shutil.copy2(CODE / "PROTOCOL.md", OUT / "PROTOCOL.md")

def _status(state):
    used, total = _gpu()
    free = shutil.disk_usage(OUT).free
    text = "\n".join([
        "# M7 状态", "",
        f"- 更新时间：{now()}",
        f"- T0：{T0}",
        f"- 截止：{DEADLINE}",
        f"- PID：{os.getpid()}",
        f"- 完成 {state['done']}，停止 {state['stop']}，失败 {state['fail']}，在跑 {len(state['active'])}",
        f"- 在跑：{', '.join(item['job']['run_id'] for item in state['active']) or '无'}",
        f"- 跳过：{', '.join(sorted(state['skipped'])) or '无'}",
        f"- 吞吐秒/任务：{state['seconds']:.1f}" if state.get("seconds") else "- 吞吐：尚未形成",
        f"- 显存：{used} / {total} MiB",
        f"- 磁盘剩余：{free / (1024 ** 3):.1f} GiB",
        f"- 探针积压：{len(state['probes'])}",
        "",
    ])
    path = OUT / "STATUS.md"
    tmp = OUT / "STATUS.md.tmp"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    (OUT / "ETA.md").write_text(text, encoding="utf-8")
    _dump(OUT / "queue.json", {
        "updated_at": now(),
        "pending": [job["run_id"] for job in state["pending"]],
        "active": [item["job"]["run_id"] for item in state["active"]],
        "skipped": sorted(state["skipped"]),
    })
    (OUT / "heartbeat.txt").write_text(now() + "\n", encoding="utf-8")

def _job_seconds(state):
    samples = state["times"]
    if not samples:
        return 520.0
    ordered = sorted(samples)
    return ordered[max(0, int(len(ordered) * 0.8) - 1)] * 1.1

def _block_count(pending, block):
    return sum(1 for job in pending if job["block"] == block)

def _next_job(state):
    if datetime.now(TZ) >= stamp(STOP_DISPATCH):
        return None
    if shutil.disk_usage(OUT).free < 8 * (1024 ** 3):
        state["note"] = "disk"
        return None
    left = (stamp(STOP_DISPATCH) - datetime.now(TZ)).total_seconds()
    width = 3
    for job in list(state["pending"]):
        if job["block"] in state["skipped"] or job["group"] in state["skipped"]:
            continue
        parent = _parent_state(job)
        if parent == "dead":
            state["pending"].remove(job)
            state["fail"] += 1
            continue
        if parent == "wait":
            return None
        if job["block"] not in CORE:
            need = _block_count(state["pending"], job["block"]) * _job_seconds(state) / width
            if need > left:
                state["skipped"].add(job["block"])
                _remember_skip(job["block"], "预计赶不上完整组")
                continue
        state["pending"].remove(job)
        return job
    return None

def _remember_skip(block, reason):
    path = OUT / "SKIPPED.json"
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if any(row["group"] == block for row in rows):
        return
    rows.append({"group": block, "reason": reason})
    _dump(path, rows)

def _probe_candidates():
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    found = []
    for job in plan["jobs"]:
        if job["model"] != "smallcnn":
            continue
        rounds = []
        if job["group"] == "A1" and job["method_key"] in ("SF", "FF"):
            rounds = [100, 300, 500]
        elif job["group"] == "D" and job["method_key"] in ("SF", "FF"):
            rounds = [1000]
        elif job["group"] == "A1" and job["method_key"] in ("L1", "Lt"):
            rounds = [500]
        elif job["group"] == "B" and job["method_key"] in ("SF", "FF"):
            rounds = [500]
        for rnd in rounds:
            path = Path(job["dest"]) / "checkpoints" / f"round_{rnd:04d}.pt"
            if path.exists():
                found.append((str(path), "0.001"))
        if job["group"] == "A1" and job["method_key"] in ("SF", "FF"):
            path = Path(job["dest"]) / "checkpoints" / "round_0500.pt"
            if path.exists():
                found.append((str(path), "0.0001"))
                found.append((str(path), "0.01"))
    done = set()
    dest = OUT / "probe_results.jsonl"
    if dest.exists():
        for line in dest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row.get("snapshot", ""), str(row["lambda"])))
    pending = []
    for path, lam in found:
        if (path, lam) not in done:
            pending.append({"path": path, "lambda": lam})
    pending.sort(key=lambda item: (0 if item["lambda"] == "0.001" else 1, item["path"]))
    return pending

def _probe_worker(qpath):
    os.environ["M7_CONFIRM_TEST"] = "1"
    os.environ.pop("HEAD_FORBID_TEST", None)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(CODE))
    from decimal import Decimal
    from m7_probe import run_snapshot
    from train import configure_runtime, get_device
    import torch

    job = json.loads(Path(qpath).read_text(encoding="utf-8"))
    configure_runtime()
    blob = torch.load(job["path"], map_location="cpu", weights_only=False)
    pack = load_pack(int(blob["full_seed"]), True)
    rows = run_snapshot(job["path"], pack, [Decimal(job["lambda"])], get_device())
    dest = OUT / "probe_results.jsonl"
    with dest.open("a", encoding="utf-8") as handle:
        for row in rows:
            row["snapshot"] = job["path"]
            row["group"] = blob.get("method_key")
            handle.write(json.dumps(row) + "\n")
    print(f"PROBE_DONE {blob['run_id']} {job['lambda']}", flush=True)

def _launch_probe(item):
    qpath = OUT / "queue" / f"probe_{hashlib.sha256(item['path'].encode()).hexdigest()[:8]}_{item['lambda']}.json"
    qpath.write_text(json.dumps(item) + "\n", encoding="utf-8")
    log_path = OUT / "logs" / "probes.log"
    handle = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen([str(PY), "-u", str(CODE / "m7_run.py"), "probe-one", str(qpath)], cwd=str(CODE), stdout=handle, stderr=subprocess.STDOUT)
    return {"proc": proc, "handle": handle, "item": item}

def _refresh(deliver):
    try:
        from m7_analyze import analyze
        analyze(deliver=deliver)
    except Exception:
        log("ANALYZE_FAILED")
        (OUT / "ANALYZE_FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")

def supervise():
    _lock()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    _dump(OUT / "SCHEDULER.json", {"pid": os.getpid(), "started_at": now(), "t0": T0})
    seeds, used = choose_seeds()
    log(f"SEEDS {seeds} used_blocks {used}")
    data = ensure_partitions(seeds)
    _dump(OUT / "INVENTORY.json", {"written_at": now(), "seeds": seeds, "used": used, **data})
    if not (OUT / "SMOKE_OK.json").exists():
        resume_ok = precheck(seeds)
        if not resume_ok:
            _remember_skip("D", "短程断点未能与一次跑完逐位相同")
            _remember_skip("G", "短程断点未能与一次跑完逐位相同")
    write_freeze(seeds)
    plan = json.loads((OUT / "RUN_PLAN.json").read_text(encoding="utf-8"))
    state = {
        "pending": [job for job in plan["jobs"] if not (Path(job["dest"]) / "DONE").exists() and not (Path(job["dest"]) / "STOP").exists()],
        "active": [], "done": sum((Path(job["dest"]) / "DONE").exists() for job in plan["jobs"]),
        "stop": sum((Path(job["dest"]) / "STOP").exists() for job in plan["jobs"]),
        "fail": 0, "skipped": set(), "times": [], "probes": [], "probe": None, "note": "",
    }
    if (OUT / "SKIPPED.json").exists():
        state["skipped"].update(row["group"] for row in json.loads((OUT / "SKIPPED.json").read_text(encoding="utf-8")))
    last_status = 0.0
    oom_retries = {}
    headlines = []
    while True:
        if time.time() - last_status > 300 or last_status == 0:
            state["seconds"] = _job_seconds(state)
            state["probes"] = _probe_candidates()
            _status(state)
            last_status = time.time()
        while len(state["active"]) < 3:
            job = _next_job(state)
            if job is None:
                break
            state["active"].append(_launch(job))
        used, total = _gpu()
        if state["probe"] is None and datetime.now(TZ) < stamp(DEADLINE):
            idle = len(state["active"]) < 3 and _peek_blocked(state)
            if idle or not state["active"]:
                probes = _probe_candidates()
                state["probes"] = probes
                if probes and (not state["active"] or used < 0.55 * max(total, 1)):
                    state["probe"] = _launch_probe(probes[0])
                    log(f"probe {probes[0]['lambda']}")
        if state["probe"] is not None and state["probe"]["proc"].poll() is not None:
            state["probe"]["handle"].close()
            log(f"probe exit rc={state['probe']['proc'].returncode}")
            state["probe"] = None
        if not state["active"] and _next_job_dry(state) and state["probe"] is None:
            if datetime.now(TZ) >= stamp(STOP_DISPATCH) or not _probe_candidates():
                if datetime.now(TZ) >= stamp(DEADLINE) or not _probe_candidates():
                    break
        time.sleep(5)
        still = []
        for item in state["active"]:
            rc = item["proc"].poll()
            if rc is None:
                still.append(item)
                continue
            item["handle"].close()
            job = item["job"]
            dest = Path(job["dest"])
            log(f"exit {job['run_id']} rc={rc} seconds={time.time() - item['t0']:.1f}")
            if rc == 0 and (dest / "DONE").exists():
                state["done"] += 1
                state["times"].append(time.time() - item["t0"])
            elif rc == 3 or (dest / "STOP").exists():
                state["stop"] += 1
            else:
                text = (dest / "FAILED").read_text(encoding="utf-8") if (dest / "FAILED").exists() else ""
                headline = text.strip().splitlines()[-1] if text.strip() else "fail"
                if "out of memory" in text.lower() and oom_retries.get(job["run_id"], 0) < 1:
                    oom_retries[job["run_id"]] = 1
                    state["pending"].insert(0, job)
                    log(f"OOM retry {job['run_id']}")
                else:
                    state["fail"] += 1
                    if headline in headlines:
                        state["skipped"].add(job["block"])
                        _remember_skip(job["block"], "两个同源失败")
                    headlines.append(headline)
        state["active"] = still
        if shutil.disk_usage(OUT).free < 8 * (1024 ** 3):
            for job in list(state["pending"]):
                if job["block"] not in CORE:
                    state["skipped"].add(job["block"])
    state["seconds"] = _job_seconds(state)
    _status(state)
    _refresh(deliver=True)
    log("SUPERVISOR_DONE")

def _peek_blocked(state):
    return _next_job_dry(state)

def _next_job_dry(state):
    if datetime.now(TZ) >= stamp(STOP_DISPATCH):
        return False
    for job in state["pending"]:
        if job["block"] in state["skipped"] or job["group"] in state["skipped"]:
            continue
        parent = _parent_state(job)
        if parent == "wait":
            return True
        if parent == "dead":
            continue
        return False
    return True

def _lock():
    import msvcrt
    OUT.mkdir(parents=True, exist_ok=True)
    handle = open(OUT / "supervisor.lock", "a+b")
    if handle.seek(0, 2) < 1:
        handle.write(b" ")
        handle.flush()
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise SystemExit("supervisor already running")
    handle.seek(0)
    handle.write(str(os.getpid()).encode() + b"\n")
    handle.flush()
    globals()["_LOCK_HANDLE"] = handle

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "supervise"
    if cmd == "worker":
        worker(sys.argv[2])
    elif cmd == "probe-one":
        _probe_worker(sys.argv[2])
    elif cmd == "precheck":
        seeds, _used = choose_seeds()
        ensure_partitions(seeds)
        precheck(seeds)
    elif cmd == "supervise":
        supervise()
    elif cmd == "analyze":
        from m7_analyze import analyze
        analyze(deliver=True)
    else:
        raise SystemExit(cmd)
