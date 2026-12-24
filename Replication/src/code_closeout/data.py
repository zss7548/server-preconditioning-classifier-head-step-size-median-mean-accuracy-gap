import hashlib
import json
import os
import pickle
import shutil
import urllib.request
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
import yaml

from derive import derive

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "exp1"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)

def assert_spec(cfg):
    checks = [
        cfg["seed"] == 2026,
        cfg["data"]["dataset"] == "cifar10",
        cfg["data"]["root"] == "./data",
        cfg["data"]["client_pool"] == [0, 48000],
        cfg["data"]["eval_probe"] == [48000, 50000],
        cfg["data"]["test_size"] == 10000,
        cfg["data"]["normalize_mean"] == [0.4914, 0.4822, 0.4465],
        cfg["data"]["normalize_std"] == [0.2470, 0.2435, 0.2616],
        cfg["split"]["n_clients"] == 100,
        cfg["split"]["alpha"] == 0.1,
        cfg["split"]["min_samples_per_client"] == 10,
        cfg["model"]["conv"] == [3, 16, 32],
        cfg["model"]["fc"] == [128, 10],
        cfg["local"]["epochs"] == 1,
        cfg["local"]["batch_size"] == 32,
        cfg["server"]["algo"] == "fedadam",
        cfg["server"]["clients_per_round"] == 10,
        cfg["server"]["beta1"] == 0.9,
        cfg["server"]["beta2"] == 0.999,
        cfg["server"]["tau"] == 0.01,
        cfg["server"]["eps"] == 0.001,
        cfg["server"]["bias_correction"] is True,
        cfg["server"]["rounds"] == 600,
        cfg["eval"]["probe_batch"] == 500,
        cfg["eval"]["probe_every"] == 1,
        cfg["eval"]["test_batch"] == 500,
        cfg["eval"]["test_every"] == 5,
        cfg["trace"]["full_rounds"] == [1, 100],
        cfg["trace"]["sparse_step"] == 10,
        cfg["fork"]["at_round"] == 300,
        cfg["fork"]["horizon"] == 100,
    ]
    if not all(checks):
        raise RuntimeError("config.yaml drifted from the locked spec")

def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def ensure_cifar(root: Path) -> Path:
    dest = root / "cifar-10-batches-py"
    needed = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    if all((dest / name).exists() for name in needed):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    local = ROOT.parents[1] / "database" / "cifar-10-python"
    if all((local / name).exists() for name in needed):
        for name in needed + ["batches.meta"]:
            src = local / name
            if src.exists():
                shutil.copy2(src, dest / name)
        return dest
    tar_path = root / "cifar-10-python.tar.gz"
    if not tar_path.exists() or _md5(tar_path) != CIFAR_MD5:
        print(f"downloading CIFAR-10 to {tar_path}", flush=True)
        urllib.request.urlretrieve(CIFAR_URL, tar_path)
        if _md5(tar_path) != CIFAR_MD5:
            raise RuntimeError("CIFAR-10 tarball md5 mismatch")
    import tarfile

    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(root)
    if not all((dest / name).exists() for name in needed):
        raise RuntimeError(f"CIFAR-10 extract missing files under {dest}")
    return dest

def _load_batch(path: Path):
    path = Path(path)
    if path.name == "test_batch" and os.environ.get("HEAD_FORBID_TEST") == "1":
        raise RuntimeError("tune touched the test set")
    with open(path, "rb") as f:
        obj = pickle.load(f, encoding="bytes")
    data = np.asarray(obj[b"data"])
    labels = np.asarray(obj[b"labels"], dtype=np.int64)
    if data.shape != (10000, 3072) or labels.shape != (10000,):
        raise RuntimeError(f"bad CIFAR batch {path}: {data.shape} {labels.shape}")
    images = data.reshape(-1, 3, 32, 32)
    return images, labels

def load_cifar(cfg, include_test=True):
    root = ROOT / cfg["data"]["root"]
    dest = ensure_cifar(root)
    xs, ys = [], []
    for i in range(1, 6):
        x, y = _load_batch(dest / f"data_batch_{i}")
        xs.append(x)
        ys.append(y)
    x_train = np.concatenate(xs, axis=0)
    y_train = np.concatenate(ys, axis=0)
    if not include_test:
        if x_train.shape[0] != 50000:
            raise RuntimeError("CIFAR-10 train size is not 50000")
        if y_train.min() < 0 or y_train.max() > 9:
            raise RuntimeError("CIFAR-10 labels are not in 0..9")
        return x_train, y_train, None, None
    x_test, y_test = _load_batch(dest / "test_batch")
    if x_train.shape[0] != 50000 or x_test.shape[0] != 10000:
        raise RuntimeError("CIFAR-10 size is not the official 50000/10000")
    if y_train.min() < 0 or y_train.max() > 9 or y_test.min() < 0 or y_test.max() > 9:
        raise RuntimeError("CIFAR-10 labels are not in 0..9")
    return x_train, y_train, x_test, y_test

def normalize_uint8(images_uint8, mean, std) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(images_uint8)).float().div(255.0)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    out = (t - mean_t) / std_t
    if not torch.isfinite(out).all():
        raise RuntimeError("non-finite normalized images")
    return out.contiguous()

def largest_remainder(raw, n: int) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 1:
        raise RuntimeError("largest_remainder expects a 1d vector")
    floors = np.floor(raw).astype(np.int64)
    if np.any(floors < 0):
        raise RuntimeError("negative floor in largest_remainder")
    leftover = int(n) - int(floors.sum())
    if leftover < 0 or leftover >= raw.shape[0]:
        raise RuntimeError(
            f"largest_remainder leftover {leftover} outside [0, {raw.shape[0]}); refuse to guess"
        )
    frac = raw - floors.astype(np.float64)
    client = np.arange(raw.shape[0])
    order = np.lexsort((client, -frac))
    floors[order[:leftover]] += 1
    if int(floors.sum()) != int(n):
        raise RuntimeError("largest_remainder sum mismatch")
    return floors

def _self_test_largest_remainder():
    tie = largest_remainder(np.array([1.5, 1.5]), 3)
    if tie.tolist() != [2, 1]:
        raise RuntimeError(f"tie-break self-test failed: {tie.tolist()}")
    raw = np.array([0.34, 0.33, 0.33]) * 10
    got = largest_remainder(raw, 10)
    if int(got.sum()) != 10 or got.tolist() != [4, 3, 3]:
        raise RuntimeError(f"remainder self-test failed: {got.tolist()} raw={raw.tolist()}")

def split_hash(clients) -> str:
    payload = json.dumps(
        [sorted(int(i) for i in idx) for idx in clients],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def build_split(y_pool, cfg):
    n_clients = int(cfg["split"]["n_clients"])
    alpha = float(cfg["split"]["alpha"])
    min_samples = int(cfg["split"]["min_samples_per_client"])
    y_pool = np.asarray(y_pool)
    clients = [[] for _ in range(n_clients)]
    rng = np.random.default_rng(derive("dirichlet"))
    for k in range(10):
        idx_k = np.flatnonzero(y_pool == k)
        perm = np.random.default_rng(derive("class_perm", k)).permutation(len(idx_k))
        idx_k = idx_k[perm]
        p = rng.dirichlet(np.full(n_clients, alpha))
        counts = largest_remainder(p * len(idx_k), len(idx_k))
        if int(counts.sum()) != len(idx_k):
            raise RuntimeError(f"class {k} counts do not sum to {len(idx_k)}")
        start = 0
        for cid, c in enumerate(counts.tolist()):
            if c:
                clients[cid].extend(idx_k[start : start + c].tolist())
            start += c
        print(
            f"class {k}: n={len(idx_k)} client_min={int(counts.min())} client_max={int(counts.max())}",
            flush=True,
        )
    pre_min = min(len(c) for c in clients)
    moved = _repair_min_samples(clients, min_samples)
    arrays = [np.asarray(c, dtype=np.int64) for c in clients]
    counts = [int(a.shape[0]) for a in arrays]
    if min(counts) < min_samples or sum(counts) != len(y_pool):
        raise RuntimeError(f"A4 failed: min={min(counts)} sum={sum(counts)}")
    n_empty = []
    for idx in arrays:
        n_empty.append(int(10 - np.unique(y_pool[idx]).size))
    print(
        f"repair pre_min={pre_min} moved={moved} post_min={min(counts)} sum={sum(counts)}",
        flush=True,
    )
    if moved:
        print(
            f"WARN: moved {moved} samples to satisfy min_samples_per_client={min_samples}",
            flush=True,
        )
    return {
        "clients": arrays,
        "counts": counts,
        "hash": split_hash(arrays),
        "n_empty_class_per_client": n_empty,
        "moved": moved,
        "pre_min": int(pre_min),
    }

def _repair_min_samples(clients, min_samples: int) -> int:
    moved = 0
    n_clients = len(clients)
    while True:
        sizes = [len(c) for c in clients]
        if min(sizes) >= min_samples:
            return moved
        recv = min(range(n_clients), key=lambda i: (sizes[i], i))
        donor = max(range(n_clients), key=lambda i: (sizes[i], -i))
        if donor == recv or sizes[donor] <= sizes[recv]:
            raise RuntimeError("min-sample repair stalled")
        clients[recv].append(clients[donor].pop())
        moved += 1
        if moved > sum(sizes):
            raise RuntimeError("min-sample repair did not terminate")

def save_split(split):
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "counts": split["counts"],
        "hash": split["hash"],
        "n_empty_class_per_client": split["n_empty_class_per_client"],
    }
    path = OUT / "split.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path

def load_split_json():
    with open(OUT / "split.json", encoding="utf-8") as f:
        return json.load(f)

def print_count_histogram(counts):
    arr = np.asarray(counts, dtype=np.int64)
    print("per-client counts:", flush=True)
    print(" ".join(str(int(c)) for c in arr), flush=True)
    print(f"min={int(arr.min())} max={int(arr.max())} mean={float(arr.mean()):.2f} sum={int(arr.sum())}", flush=True)
    hist, edges = np.histogram(arr, bins=10)
    for h, left, right in zip(hist, edges[:-1], edges[1:]):
        print(f"  [{left:.1f}, {right:.1f}) {int(h)}", flush=True)

class Pack:
    def __init__(self, x_pool, y_pool, x_probe, y_probe, x_test, y_test, clients):
        self.x_pool = x_pool
        self.y_pool = y_pool
        self.x_probe = x_probe
        self.y_probe = y_probe
        self.x_test = x_test
        self.y_test = y_test
        self.clients = clients

def prepare_pack(cfg):
    x_train, y_train, x_test, y_test = load_cifar(cfg)
    lo, hi = cfg["data"]["client_pool"]
    plo, phi = cfg["data"]["eval_probe"]
    if hi - lo != 48000 or plo != hi or phi - plo != 2000:
        raise RuntimeError("client pool and eval probe do not partition the train set")
    if x_test.shape[0] != cfg["data"]["test_size"]:
        raise RuntimeError("test_size does not match the official test set")
    mean = cfg["data"]["normalize_mean"]
    std = cfg["data"]["normalize_std"]
    x_all = normalize_uint8(x_train, mean, std)
    x_te = normalize_uint8(x_test, mean, std)
    y_all = torch.from_numpy(y_train.astype(np.int64))
    y_te = torch.from_numpy(y_test.astype(np.int64))
    y_pool = y_train[lo:hi]
    split = build_split(y_pool, cfg)
    recorded = load_split_json()
    if recorded["hash"] != split["hash"] or recorded["counts"] != split["counts"]:
        raise RuntimeError("rebuilt split does not match out/exp1/split.json; run data.py")
    if recorded["n_empty_class_per_client"] != split["n_empty_class_per_client"]:
        raise RuntimeError("n_empty_class_per_client does not match split.json")
    counts = split["counts"]
    if min(counts) < 10 or sum(counts) != 48000:
        raise RuntimeError("A4 failed while preparing the pack")
    probe_n = phi - plo
    if probe_n % cfg["eval"]["probe_batch"] != 0 or x_te.shape[0] % cfg["eval"]["test_batch"] != 0:
        raise RuntimeError("eval batch does not tile the probe/test set")
    pack = Pack(
        x_pool=x_all[lo:hi],
        y_pool=y_all[lo:hi],
        x_probe=x_all[plo:phi],
        y_probe=y_all[plo:phi],
        x_test=x_te,
        y_test=y_te,
        clients=split["clients"],
    )
    return pack, split

def main():
    _self_test_largest_remainder()
    cfg = load_config()
    assert_spec(cfg)
    x_train, y_train, _, _ = load_cifar(cfg)
    lo, hi = cfg["data"]["client_pool"]
    split = build_split(y_train[lo:hi], cfg)
    path = save_split(split)
    again = split_hash(split["clients"])
    if again != split["hash"]:
        raise RuntimeError("split hash is not stable")
    print_count_histogram(split["counts"])
    print(f"A4 PASS min={min(split['counts'])} sum={sum(split['counts'])}", flush=True)
    print(f"wrote {path}", flush=True)
    print(f"hash={split['hash']}", flush=True)
    print(f"moved={split['moved']} pre_min={split['pre_min']}", flush=True)
    empty = np.asarray(split["n_empty_class_per_client"])
    print(
        f"clients_with_empty_class={int((empty > 0).sum())} mean_empty_classes={float(empty.mean()):.2f}",
        flush=True,
    )

if __name__ == "__main__":
    main()
