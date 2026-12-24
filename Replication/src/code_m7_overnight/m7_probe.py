import os

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

def _ce_and_grad(logits, labels):
    n_row = logits.shape[0]
    shift = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - shift)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = float(-np.log(np.maximum(probs[np.arange(n_row), labels], 1e-300)).mean())
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n_row), labels] = 1.0
    dlogits = (probs - one_hot) / float(n_row)
    return loss, dlogits, probs

def objective_and_grad(vec, features, labels, lam, n_class):
    n_row, width = features.shape
    weights = vec[: n_class * width].reshape(n_class, width)
    bias = vec[n_class * width :]
    loss, dlogits, _probs = _ce_and_grad(features @ weights.T + bias, labels)
    penalty = 0.5 * float(lam) * float(np.square(weights).sum())
    grad_w = dlogits.T @ features + float(lam) * weights
    grad_b = dlogits.sum(axis=0)
    grad = np.concatenate([grad_w.reshape(-1), grad_b])
    return loss + penalty, grad, loss

def metrics_from_logits(logits, labels):
    loss, _grad, _probs = _ce_and_grad(logits, labels)
    acc = float((logits.argmax(axis=1) == labels).mean())
    return loss, acc

def fit_probe(features, labels, lam, max_total=1000):
    from scipy.optimize import minimize

    n_class = int(labels.max()) + 1
    width = features.shape[1]
    vec = np.zeros(n_class * width + n_class, dtype=np.float64)
    total = 0
    success = False
    message = ""
    while total < max_total and not success:
        budget = 300 if total == 0 else max_total - total
        result = minimize(
            lambda current: objective_and_grad(current, features, labels, lam, n_class)[:2],
            vec, method="L-BFGS-B", jac=True,
            options={"maxiter": int(budget), "gtol": 1e-7, "ftol": 1e-12},
        )
        vec = np.asarray(result.x, dtype=np.float64)
        gained = int(result.nit)
        total += gained
        success = bool(result.success)
        message = str(result.message)
        if not success and (gained <= 0 or total >= max_total):
            break
    value, grad, train_ce = objective_and_grad(vec, features, labels, lam, n_class)
    weights = vec[: n_class * width].reshape(n_class, width)
    bias = vec[n_class * width :]
    return {
        "success": success, "iterations": total, "grad_inf": float(np.max(np.abs(grad))),
        "objective": float(value), "train_ce": float(train_ce), "message": message,
        "weights": weights, "bias": bias,
    }

def fit_bias(logits, labels, lam=0.001):
    from scipy.optimize import minimize

    def unpack(free):
        bias = np.zeros(10, dtype=np.float64)
        bias[:9] = free
        bias[9] = -float(np.sum(free))
        return bias

    def fun(free):
        bias = unpack(free)
        loss, dlogits, _probs = _ce_and_grad(logits + bias, labels)
        penalty = 0.5 * float(lam) * float(np.square(bias).sum())
        db = dlogits.sum(axis=0) + float(lam) * bias
        grad = db[:9] - db[9]
        return loss + penalty, grad

    result = minimize(fun, np.zeros(9), method="L-BFGS-B", jac=True, options={"maxiter": 200, "gtol": 1e-10})
    bias = unpack(np.asarray(result.x, dtype=np.float64))
    value, grad = fun(np.asarray(result.x, dtype=np.float64))
    return {
        "success": bool(result.success), "iterations": int(result.nit),
        "grad_inf": float(np.max(np.abs(grad))), "objective": float(value),
        "bias": bias, "message": str(result.message),
    }

def class_stats(logits, labels):
    pred = logits.argmax(axis=1)
    confusion = np.zeros((10, 10), dtype=np.int64)
    for truth, guess in zip(labels, pred):
        confusion[int(truth), int(guess)] += 1
    recall = []
    for cls in range(10):
        total = int(confusion[cls].sum())
        recall.append(float(confusion[cls, cls] / total) if total else None)
    other = logits.copy()
    other[np.arange(len(labels)), labels] = -1e9
    margin = logits[np.arange(len(labels)), labels] - other.max(axis=1)
    return {
        "pred_share": [float((pred == cls).mean()) for cls in range(10)],
        "recall": recall,
        "confusion": confusion.reshape(-1).tolist(),
        "margin_mean": float(margin.mean()),
        "margin_nonpositive": float((margin <= 0).mean()),
    }

def extract_features(model, images, head_module, batch_size=500):
    import torch
    from train import make_loader

    model.eval()
    captured = []
    logits_chunks = []

    def hook(_module, inputs):
        captured.append(inputs[0].detach())

    handle = head_module.register_forward_pre_hook(hook)
    device = next(model.parameters()).device
    with torch.no_grad():
        for xb, _yb in make_loader(images, torch.zeros(images.shape[0], dtype=torch.long), batch_size):
            logits_chunks.append(model(xb.to(device)).detach().cpu())
    handle.remove()
    features = torch.cat(captured, dim=0).cpu()
    offset = 0
    batch_err = 0.0
    with torch.no_grad():
        for logits in logits_chunks:
            width = int(logits.shape[0])
            piece = features[offset:offset + width].to(device)
            manual = head_module(piece).detach().cpu()
            batch_err = max(batch_err, float((manual - logits).abs().max().item()))
            offset += width
    if batch_err != 0.0 or offset != int(features.shape[0]):
        raise RuntimeError(f"head features do not reproduce logits, max abs {batch_err}")
    return features.numpy().astype(np.float64), torch.cat(logits_chunks, dim=0).numpy().astype(np.float64)

def _standardize(train_x, others):
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0, ddof=0)
    near = int(np.sum(std < 1e-6))
    scale = np.maximum(std, 1e-6)
    return (train_x - mean) / scale, [(item - mean) / scale for item in others], near

def run_snapshot(snapshot, pack, lambdas, device):
    import torch
    from model import SmallCNN
    from train import evaluate

    torch.set_num_threads(4)
    blob = torch.load(snapshot, map_location="cpu", weights_only=False)
    model = SmallCNN().to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    head = model.fc2
    y_train = pack.y_pool.numpy().astype(np.int64)
    y_val = pack.y_val.numpy().astype(np.int64)
    y_test = pack.y_test.numpy().astype(np.int64)
    native_val = evaluate(model, pack.x_val, pack.y_val, 500)
    native_test = evaluate(model, pack.x_test, pack.y_test, 500)
    train_x, train_logits = extract_features(model, pack.x_pool, head)
    val_x, val_logits = extract_features(model, pack.x_val, head)
    test_x, test_logits = extract_features(model, pack.x_test, head)
    if train_x.shape != (45000, 128) or val_x.shape != (5000, 128) or test_x.shape != (10000, 128):
        raise RuntimeError(f"unexpected feature shape {train_x.shape} {val_x.shape} {test_x.shape}")
    train_s, (val_s, test_s), near = _standardize(train_x, [val_x, test_x])
    rows = []
    bias_fit = fit_bias(train_logits, y_train)
    bias_val = metrics_from_logits(val_logits + bias_fit["bias"], y_val)
    bias_test = metrics_from_logits(test_logits + bias_fit["bias"], y_test)
    native_stats = class_stats(test_logits, y_test)
    for lam in lambdas:
        fitted = fit_probe(train_s, y_train, float(lam))
        val_loss, val_acc = metrics_from_logits(val_s @ fitted["weights"].T + fitted["bias"], y_val)
        test_loss, test_acc = metrics_from_logits(test_s @ fitted["weights"].T + fitted["bias"], y_test)
        rows.append({
            "round": int(blob["round"]),
            "run_id": blob["run_id"],
            "lambda": format(lam, "f") if not isinstance(lam, str) else lam,
            "success": fitted["success"],
            "iterations": fitted["iterations"],
            "grad_inf": fitted["grad_inf"],
            "objective": fitted["objective"],
            "train_ce": fitted["train_ce"],
            "val_ce": val_loss,
            "val_acc": val_acc,
            "test_ce": test_loss,
            "test_acc": test_acc,
            "native_val_acc": native_val[1],
            "native_val_loss": native_val[0],
            "native_test_acc": native_test[1],
            "native_test_loss": native_test[0],
            "bias_success": bias_fit["success"],
            "bias_val_acc": bias_val[1],
            "bias_test_acc": bias_test[1],
            "bias_val_ce": bias_val[0],
            "bias_test_ce": bias_test[0],
            "margin_mean": native_stats["margin_mean"],
            "margin_nonpositive": native_stats["margin_nonpositive"],
            "pred_share": native_stats["pred_share"],
            "recall": native_stats["recall"],
            "near_constant_dims": near,
            "n_train": 45000,
            "n_val": 5000,
            "n_test": 10000,
            "snapshot_sha256": blob["sha256"],
            "message": fitted["message"],
        })
    return rows

