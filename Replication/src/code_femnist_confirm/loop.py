import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from agg import aggregate
from data_fm import TestGuard
from derive import derive
from model import HEAD, TinyCNN, check_model, param_slices
from server_step import FiniteFault, State, _stats, assign_theta, flatten, server_step

WINDOW = list(range(410, 501, 10))
HEAD_SNAP_ROUNDS = (100, 300, 500)

def eval_plan(phase, rnd, end):
    val = int(rnd) % 10 == 0
    if phase != "confirm":
        return {"val": val, "test": False, "heldout": False}
    return {"val": val, "test": int(rnd) in WINDOW, "heldout": int(rnd) == int(end)}

def _diag_due(spec, rnd):
    if spec.get("diag_rounds") is not None:
        return int(rnd) in {int(x) for x in spec["diag_rounds"]}
    return int(rnd) == 10 or (int(rnd) >= 50 and int(rnd) % 50 == 0)

def configure_runtime():
    import os
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

def _batch(images, labels, index, device):
    xb = torch.from_numpy(np.ascontiguousarray(images[index])).to(device)
    xb = xb.unsqueeze(1).to(dtype=torch.float32).div_(255)
    yb = torch.from_numpy(np.ascontiguousarray(labels[index])).to(device=device, dtype=torch.long)
    return xb, yb

def evaluate(model, bundle, split, index, user, device, batch=1024):
    if (not bundle["include_test"]) and split in ("test", "heldout"):
        raise TestGuard("dev touched the test set")
    images = bundle["images"]
    labels = bundle["labels"]
    was_training = model.training
    try:
        model.eval()
        n_users = int(user.max()) + 1
        correct_u = np.zeros(n_users, dtype=np.float64)
        count_u = np.bincount(user, minlength=n_users).astype(np.float64)
        correct = 0
        loss_parts = []
        seen = 0
        with torch.inference_mode():
            for start in range(0, int(index.shape[0]), batch):
                sel = index[start:start + batch]
                xb, yb = _batch(images, labels, sel, device)
                logits = model(xb)
                if not torch.isfinite(logits).all():
                    raise FiniteFault("EVAL", _stats("logits", logits), {"split": split})
                loss = F.cross_entropy(logits, yb, reduction="none")
                if not torch.isfinite(loss).all():
                    raise FiniteFault("EVAL", _stats("loss", loss), {"split": split})
                loss_parts.append(loss.detach().to(dtype=torch.float64).cpu())
                hit = (logits.argmax(dim=1) == yb).to(dtype=torch.float64).cpu().numpy()
                correct += int(hit.sum())
                seen += int(hit.shape[0])
                correct_u += np.bincount(user[start:start + batch], weights=hit, minlength=n_users)
        if seen != int(index.shape[0]):
            raise RuntimeError("evaluation did not cover the split")
        present = count_u > 0
        ordered = torch.sort(torch.cat(loss_parts)).values
        out = {
            "sample_acc": correct / seen,
            "user_acc": float((correct_u[present] / count_u[present]).mean()),
            "loss": float(ordered.sum() / seen),
            "n": seen,
            "n_users": int(present.sum()),
        }
        if not all(np.isfinite(out[key]) for key in ("sample_acc", "user_acc", "loss")):
            raise FiniteFault("EVAL", {"name": "metrics", "split": split, "values": {k: out[k] for k in ("sample_acc", "user_acc", "loss")}}, {"split": split})
        return out
    finally:
        model.train(was_training)

def _project(name, flat, shape):
    flat = flat.detach().to(dtype=torch.float64)
    if name == "fc2.weight":
        image = flat.view(shape)
        q = image - image.mean(dim=0, keepdim=True)
        return q.reshape(-1), (image - q).reshape(-1)
    if name == "fc2.bias":
        q = flat - flat.mean()
        return q, flat - q
    raise RuntimeError(name)

def _diag(state, g, eff, slices, rnd, eta, mode):
    from server_step import _coord_names
    v_hat = state.v / (1.0 - (float(state.beta2) ** int(state.t)))
    chosen = _coord_names(mode, slices)
    total = float(torch.sum(eff.detach().to(dtype=torch.float64) ** 2))
    head_energy = 0.0
    rows = []
    actual = eff.detach()
    for name, start, end, shape in slices:
        piece = actual[start:end]
        energy = float(torch.sum(piece.detach().to(dtype=torch.float64) ** 2))
        if name in HEAD:
            head_energy += energy
        piece_v = v_hat[start:end].detach().to(device="cpu", dtype=torch.float64)
        root = torch.sqrt(piece_v)
        levels = torch.tensor([0.1, 0.5, 0.9], dtype=root.dtype, device=root.device)
        qs = torch.quantile(root, levels)
        if name in chosen:
            denom = root + float(state.eps)
        else:
            reduced = piece_v.mean()
            denom = torch.sqrt(reduced) + float(state.eps)
        row = {
            "round": int(rnd),
            "layer": name,
            "is_head": name in HEAD,
            "numel": int(end - start),
            "norm_g": float(torch.linalg.vector_norm(g[start:end].detach().to(dtype=torch.float64))),
            "norm_u": float(torch.linalg.vector_norm(piece.detach().to(dtype=torch.float64))),
            "energy": None if total == 0.0 else energy / total,
            "sqrt_v_q10": float(qs[0]),
            "sqrt_v_q50": float(qs[1]),
            "sqrt_v_q90": float(qs[2]),
            "frac_sqrt_v_below_eps": float((root < float(state.eps)).to(dtype=torch.float64).mean()),
            "denom_min": float(denom.min()),
            "denom_max": float(denom.max()),
            "legacy_dim1_offset": "invalid",
            "offset_sqfrac_dim0": None,
        }
        if name in HEAD:
            q, n = _project(name, piece, shape)
            denom_e = float(torch.sum(piece.detach().to(dtype=torch.float64) ** 2))
            row["offset_sqfrac_dim0"] = None if denom_e == 0.0 else float(torch.sum(n ** 2) / denom_e)
            row["norm_centered_dim0"] = float(torch.linalg.vector_norm(q))
        rows.append(row)
    share = None if total == 0.0 else head_energy / total
    for row in rows:
        row["energy_head"] = share
        row["energy_nonhead"] = None if share is None else 1.0 - share
        row["eta"] = float(eta)
    return rows

def _locate(kind, name, tensor, step_idx):
    detail = _stats(name, tensor)
    detail["local_step"] = int(step_idx)
    raise FiniteFault(kind, detail, {name: tensor.detach().to(device="cpu").clone()})

def _local(model, theta, bundle, writer, idx, lr, seed, rnd, device):
    assign_theta(model, theta)
    opt = torch.optim.SGD(model.parameters(), lr=float(lr), momentum=0.0, weight_decay=0.0)
    if idx.size == 0:
        return torch.zeros_like(theta), 0
    order = np.random.default_rng(derive("fm_local", int(seed), int(rnd), writer)).permutation(idx.shape[0])
    ordered = idx[order]
    model.train()
    steps = 0
    for start in range(0, int(ordered.shape[0]), 32):
        batch = ordered[start:start + 32]
        xb, yb = _batch(bundle["images"], bundle["labels"], batch, device)
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        if not torch.isfinite(logits).all():
            _locate("LOCAL_LOGITS", "logits", logits, steps)
        loss = F.cross_entropy(logits, yb)
        if not torch.isfinite(loss):
            _locate("LOCAL_LOSS", "loss", loss, steps)
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                _locate("LOCAL_GRAD", name + ".grad", param.grad, steps)
        opt.step()
        for name, param in model.named_parameters():
            if not torch.isfinite(param).all():
                _locate("LOCAL_PARAM", name, param, steps)
        steps += 1
    delta = flatten(model) - theta
    if not torch.isfinite(delta).all():
        _locate("DELTA", "delta", delta, steps)
    return delta, steps

def _append(path, row):
    if path is None:
        return
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()

def _norm(tensor):
    return float(torch.linalg.vector_norm(tensor.detach().to(dtype=torch.float64)))

def _quantile_norms(values):
    series = torch.tensor(values, dtype=torch.float64)
    levels = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    qs = torch.quantile(series, levels)
    return {"delta_q0": float(qs[0]), "delta_q50": float(qs[1]), "delta_max": float(qs[2])}

def _zero_diag(parts, g, eff, theta_before, theta_after, slices, rnd):
    disp = (theta_after - theta_before).detach()
    g = g.detach()
    eff = eff.detach()
    rows = []
    for name, start, end, _shape in slices:
        gp = g[start:end]
        ep = eff[start:end]
        dp = disp[start:end]
        counts = torch.zeros(end - start, dtype=torch.int16, device=gp.device)
        fracs = []
        for _writer, _count, delta in parts:
            piece = delta.detach()[start:end]
            nonzero = piece != 0
            counts += nonzero.to(dtype=torch.int16)
            fracs.append(float((~nonzero).to(dtype=torch.float64).mean()))
        hist = torch.bincount(counts.to(dtype=torch.int64), minlength=11)
        g_zero = gp == 0
        series = torch.tensor(fracs, dtype=torch.float64)
        quant = torch.quantile(series, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64))
        rows.append({
            "round": int(rnd),
            "layer": name,
            "group": "head" if name in HEAD else "nonhead",
            "block": "bias" if name.endswith("bias") else "weight",
            "numel": int(end - start),
            "g_zero_frac": float(g_zero.to(dtype=torch.float64).mean()),
            "eff_zero_frac": float((ep == 0).to(dtype=torch.float64).mean()),
            "disp_zero_frac": float((dp == 0).to(dtype=torch.float64).mean()),
            "client_zero_frac_min": float(quant[0]),
            "client_zero_frac_q25": float(quant[1]),
            "client_zero_frac_q50": float(quant[2]),
            "client_zero_frac_q75": float(quant[3]),
            "client_zero_frac_max": float(quant[4]),
            "nonzero_clients_mean": float(counts.to(dtype=torch.float64).mean()),
            "nonzero_clients_hist": [int(x) for x in hist.detach().cpu().tolist()],
            "g_zero_but_client_nonzero_frac": float((g_zero & (counts > 0)).to(dtype=torch.float64).mean()),
        })
    return rows

def _save_head(dest, state, g, eff, slices, rnd, eta):
    v_hat = state.v / (1.0 - (float(state.beta2) ** int(state.t)))
    path = dest / "head_snap.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else {}
    entry = {"eta": float(eta), "eps": float(state.eps), "t": int(state.t)}
    for name, start, end, shape in slices:
        if name not in HEAD:
            continue
        entry[name] = {
            "g": g[start:end].detach().to(device="cpu").clone(),
            "vhat": v_hat[start:end].detach().to(device="cpu").clone(),
            "eff": eff[start:end].detach().to(device="cpu").clone(),
            "shape": tuple(shape),
        }
    payload[int(rnd)] = entry
    torch.save(payload, path)

def run_job(spec, bundle, device):
    torch.manual_seed(int(derive("fm_init", int(spec["full_seed"]))))
    model = TinyCNN().to(device)
    total, head = check_model(model)
    slices = param_slices(model)
    theta0 = flatten(model).clone()
    state = State(theta0)
    assign_theta(model, state.theta)
    rows = []
    clients = []
    diags = []
    train_s = 0.0
    eval_s = 0.0
    max_delta = 0.0
    coverage = {}
    end = int(spec["end"])
    confirm = spec["phase"] == "confirm"
    if confirm and not bundle.get("include_test"):
        raise RuntimeError("confirmation was started without the test bundle")
    if (not confirm) and bundle.get("include_test"):
        raise RuntimeError("development bundle includes the test set")
    writers = bundle["writers_sorted"]
    dest = Path(spec["dest"]) if spec.get("dest") else None
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)

    def ev(split, index, user, rnd):
        try:
            return evaluate(model, bundle, split, index, user, device)
        except FiniteFault as exc:
            exc.detail["round"] = int(rnd)
            exc.detail["split"] = split
            _raise_saved(dest, spec, state, exc)

    try:
        t_eval = time.perf_counter()
        val0 = ev("val", bundle["val_index"], bundle["val_user"], 0)
        eval_s += time.perf_counter() - t_eval
        rows.append(_row(0, val0, confirm))
        _append(None if dest is None else dest / "metrics.jsonl", rows[-1])
        for rnd in range(1, end + 1):
            t_train = time.perf_counter()
            picked = np.random.default_rng(derive("fm_clients", int(spec["full_seed"]), int(rnd))).choice(len(writers), size=10, replace=False)
            chosen = [writers[int(i)] for i in picked]
            parts = []
            norms = []
            theta = state.theta.detach().clone()
            before = theta.clone()
            for writer in chosen:
                try:
                    delta, steps = _local(model, theta, bundle, writer, bundle["train"][writer], spec["local_lr"], spec["full_seed"], rnd, device)
                except FiniteFault as exc:
                    exc.detail["round"] = int(rnd)
                    exc.detail["writer"] = str(writer)
                    _raise_saved(dest, spec, state, exc)
                if not torch.equal(theta, before):
                    raise RuntimeError("local training changed the server vector")
                if not torch.isfinite(delta).all():
                    fault = FiniteFault("DELTA", _stats("delta", delta), {"delta": delta.detach().to(device="cpu").clone()})
                    fault.detail["round"] = int(rnd)
                    fault.detail["writer"] = str(writer)
                    _raise_saved(dest, spec, state, fault)
                n_i = int(bundle["train"][writer].shape[0])
                parts.append((writer, n_i, delta))
                norm = _norm(delta)
                norms.append(norm)
                max_delta = max(max_delta, norm)
                coverage[writer] = coverage.get(writer, 0) + 1
                clients.append({
                    "round": int(rnd),
                    "client_id": str(writer),
                    "n_i": n_i,
                    "K_i": int(steps),
                    "local_lr": float(spec["local_lr"]),
                    "cum_lr": float(spec["local_lr"]) * int(steps),
                    "norm_delta": norm,
                    "phase": spec["phase"],
                    "full_seed": int(spec["full_seed"]),
                    "agg": spec["agg"],
                    "server": spec["server"],
                    "run_id": spec["run_id"],
                    "model": spec.get("model", "tinycnn"),
                })
                _append(None if dest is None else dest / "clients.jsonl", clients[-1])
            try:
                g = aggregate(spec["agg"], parts)
            except Exception:
                raise
            if not torch.isfinite(g).all():
                fault = FiniteFault("AGG_G", _stats("g", g), {"g": g.detach().to(device="cpu").clone()})
                fault.detail["round"] = int(rnd)
                _raise_saved(dest, spec, state, fault)
            try:
                eff, summary = server_step(state, g, spec["step"], slices, spec["server"])
            except FiniteFault as exc:
                exc.detail["round"] = int(rnd)
                _raise_saved(dest, spec, state, exc)
            assign_theta(model, state.theta)
            train_s += time.perf_counter() - t_train
            probe = {
                "round": int(rnd),
                "norm_g": _norm(g),
                **_quantile_norms(norms),
                **summary,
            }
            _append(None if dest is None else dest / "state.jsonl", probe)
            plan = eval_plan(spec["phase"], rnd, end)
            t_eval = time.perf_counter()
            val = ev("val", bundle["val_index"], bundle["val_user"], rnd) if plan["val"] else None
            test = ev("test", bundle["test_index"], bundle["test_user"], rnd) if plan["test"] else None
            held = ev("heldout", bundle["held_index"], bundle["held_user"], rnd) if plan["heldout"] else None
            if val is not None or test is not None or held is not None:
                eval_s += time.perf_counter() - t_eval
            rows.append(_row(rnd, val, confirm, test, held))
            _append(None if dest is None else dest / "metrics.jsonl", rows[-1])
            if spec["server"] != "SGD" and _diag_due(spec, rnd) and (confirm or spec.get("record_diag")):
                before_rng = torch.random.get_rng_state()
                diags.extend(_diag(state, g, eff, slices, rnd, spec["step"], spec["server"]))
                zero_rows = _zero_diag(parts, g, eff, before, state.theta, slices, rnd)
                if not torch.equal(before_rng, torch.random.get_rng_state()):
                    raise RuntimeError("diagnostic consumed torch RNG")
                if dest is not None:
                    for row in diags[-len(slices):]:
                        _append(dest / "diag.jsonl", row)
                    for row in zero_rows:
                        _append(dest / "zero_diag.jsonl", row)
            if confirm and dest is not None and rnd in HEAD_SNAP_ROUNDS:
                _save_head(dest, state, g, eff, slices, rnd, spec["step"])
            progress = spec.get("progress_path")
            if progress and rnd % 10 == 0:
                Path(progress).write_text("{\"round\": %d, \"time\": %.6f}\n" % (int(rnd), time.time()), encoding="utf-8")
            if rnd % 50 == 0:
                print(f"{spec['run_id']} round {rnd}", flush=True)
    except FiniteFault:
        raise
    counts = np.array(list(coverage.values()), dtype=np.int64) if coverage else np.asarray([0])
    timing = {
        "train_seconds": train_s,
        "eval_seconds": eval_s,
        "max_delta": max_delta,
        "unique_writers": len(coverage),
        "participation_mean": float(counts.mean()) if coverage else 0.0,
        "participation_max": int(counts.max()) if coverage else 0,
        "parameters": total,
        "head_parameters": head,
        "expected_draws_per_writer": end * 10 / 3236,
    }
    if confirm:
        _check_confirm_rows(rows, bundle, end)
    return rows, clients, diags, timing

def _check_confirm_rows(rows, bundle, end):
    by_round = {int(row["round"]): row for row in rows}
    if set(by_round) != set(range(0, int(end) + 1)):
        raise RuntimeError("rounds are incomplete")
    val_n = int(bundle["val_index"].shape[0])
    val_users = int(len(np.unique(bundle["val_user"])))
    test_n = int(bundle["test_index"].shape[0])
    test_users = int(len(np.unique(bundle["test_user"])))
    held_n = int(bundle["held_index"].shape[0])
    held_users = int(len(np.unique(bundle["held_user"])))
    for rnd, row in by_round.items():
        if rnd % 10 == 0:
            if row["val_n"] != val_n or row["val_n_users"] != val_users:
                raise RuntimeError(f"validation coverage mismatch at round {rnd}")
        if rnd in WINDOW:
            if row["test_n"] != test_n or row["test_n_users"] != test_users or row["test_sample_acc"] is None:
                raise RuntimeError(f"test coverage mismatch at round {rnd}")
        elif row["test_sample_acc"] is not None:
            raise RuntimeError(f"unplanned test value at round {rnd}")
        if rnd == int(end):
            if row["held_n"] != held_n or row["held_n_users"] != held_users or row["heldout_sample_acc"] is None:
                raise RuntimeError("held-out coverage mismatch")
        elif row["heldout_sample_acc"] is not None:
            raise RuntimeError(f"unplanned held-out value at round {rnd}")

def _raise_saved(dest, spec, state, exc):
    if dest is not None:
        _write_event(dest, spec, state, exc)
    raise exc

def _write_event(dest, spec, state, exc):
    dest.mkdir(parents=True, exist_ok=True)
    detail = dict(exc.detail)
    detail.update({
        "run_id": spec["run_id"],
        "phase": spec["phase"],
        "server": spec["server"],
        "agg": spec["agg"],
        "local_lr": float(spec["local_lr"]),
        "eta": float(spec["step"]),
        "full_seed": int(spec["full_seed"]),
        "stage": exc.stage,
        "t": int(state.t),
    })
    manifest = dest.parent.parent / "CODE_MANIFEST.json"
    if not manifest.exists():
        manifest = dest.parents[1] / "CODE_MANIFEST.json" if len(dest.parents) > 1 else manifest
    code_manifest = Path(spec.get("code_manifest") or "")
    if code_manifest.exists():
        detail["code_manifest"] = json.loads(code_manifest.read_text(encoding="utf-8"))["files"]
    payload = {"saved_at_stage": exc.stage, **detail}
    event_path = dest / "event.json"
    event_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    snap = {
        "theta": state.theta.detach().to(device="cpu").clone(),
        "m": state.m.detach().to(device="cpu").clone(),
        "v": state.v.detach().to(device="cpu").clone(),
        "t": int(state.t),
        "torch_rng": torch.random.get_rng_state(),
    }
    for key, value in exc.snapshot.items():
        snap[key] = value.detach().to(device="cpu").clone() if torch.is_tensor(value) else value
    torch.save(snap, dest / "event_state.pt")
    event_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def _metric(result, key):
    return None if result is None else result[key]

def _row(rnd, val, confirm, test=None, held=None):
    row = {
        "round": int(rnd),
        "val_sample_acc": _metric(val, "sample_acc"),
        "val_user_acc": _metric(val, "user_acc"),
        "val_loss": _metric(val, "loss"),
        "val_n": _metric(val, "n"),
        "val_n_users": _metric(val, "n_users"),
    }
    if confirm:
        row.update({
            "test_sample_acc": _metric(test, "sample_acc"),
            "test_user_acc": _metric(test, "user_acc"),
            "test_loss": _metric(test, "loss"),
            "test_n": _metric(test, "n"),
            "test_n_users": _metric(test, "n_users"),
            "test_planned": int(rnd) in WINDOW,
            "heldout_sample_acc": _metric(held, "sample_acc"),
            "heldout_user_acc": _metric(held, "user_acc"),
            "heldout_loss": _metric(held, "loss"),
            "held_n": _metric(held, "n"),
            "held_n_users": _metric(held, "n_users"),
        })
    return row
