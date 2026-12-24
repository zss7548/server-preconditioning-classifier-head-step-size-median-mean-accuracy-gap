import json
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
DATA = PROJECT / "data" / "femnist"
C0 = PROJECT / "out" / "C0"
OUT = PROJECT / "out" / "femnist_confirm"

class TestGuard(RuntimeError):
    pass

def _as_index(values):
    return np.asarray(values, dtype=np.int64)

def load_splits():
    return json.loads((C0 / "indices" / "splits.json").read_text(encoding="utf-8"))

def load_heldout_writers():
    return json.loads((C0 / "indices" / "heldout_writers.json").read_text(encoding="utf-8"))

def open_arrays():
    images = np.load(DATA / "images.npy", mmap_mode="r")
    labels = np.load(DATA / "labels.npy", mmap_mode="r")
    writers = np.load(DATA / "writers.npy", mmap_mode="r")
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise RuntimeError(f"images are not N,28,28: {images.shape}")
    if labels.shape[0] != images.shape[0] or writers.shape[0] != images.shape[0]:
        raise RuntimeError("array lengths differ")
    return images, labels, writers

def audit(images, labels, writers, splits, held_writers, held_idx):
    if int(labels.min()) < 0 or int(labels.max()) > 61:
        raise RuntimeError("labels are outside 0-61")
    train_w = set(splits)
    held_w = set(held_writers)
    if train_w & held_w:
        raise RuntimeError("a training writer is also held out")
    train_ids, val_ids, test_ids = set(), set(), set()
    empty = {"train": 0, "val": 0, "test": 0}
    for writer, parts in splits.items():
        groups = {}
        for name in ("train", "val", "test"):
            arr = _as_index(parts[name])
            groups[name] = arr
            if arr.size == 0:
                empty[name] += 1
            if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= writers.shape[0]):
                raise RuntimeError(f"index out of range for {writer}")
            if arr.size and not np.all(writers[arr] == writer):
                raise RuntimeError(f"writer mismatch in {writer} {name}")
        if set(groups["train"]) & set(groups["val"]) or set(groups["train"]) & set(groups["test"]) or set(groups["val"]) & set(groups["test"]):
            raise RuntimeError(f"split indexes overlap for {writer}")
        train_ids.update(int(v) for v in groups["train"])
        val_ids.update(int(v) for v in groups["val"])
        test_ids.update(int(v) for v in groups["test"])
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("the same sample index appears in two splits")
    held_ids = set(int(v) for v in _as_index(held_idx))
    if held_ids & (train_ids | val_ids | test_ids):
        raise RuntimeError("a held-out index is also in a training-user split")
    if held_idx.size and not set(np.unique(writers[held_idx])).issubset(held_w):
        raise RuntimeError("held-out indexes point at a writer outside heldout_writers")
    assigned = train_ids | val_ids | test_ids | held_ids
    missing = images.shape[0] - len(assigned)
    flat = np.ascontiguousarray(images).reshape(images.shape[0], -1)
    blocks = flat.view(np.uint64).reshape(flat.shape[0], -1)
    h1 = blocks[:, 0].copy()
    h2 = blocks[:, 0].copy()
    c1 = np.uint64(0x9E3779B185EBCA87)
    c2 = np.uint64(0xC2B2AE3D27D4EB4F)
    for col in range(1, blocks.shape[1]):
        h1 = (h1 ^ blocks[:, col]) * c1
        h2 = (h2 + blocks[:, col]) * c2
    owner = np.empty(images.shape[0], dtype=np.int8)
    owner[:] = -1
    owner[list(train_ids)] = 0
    owner[list(val_ids)] = 1
    owner[list(test_ids)] = 2
    owner[list(held_ids)] = 3
    seen = {}
    dup_same = 0
    dup_cross = 0
    for idx, key in enumerate(zip(h1.tolist(), h2.tolist())):
        prev = seen.get(key)
        if prev is None:
            seen[key] = idx
            continue
        if owner[prev] == owner[idx]:
            dup_same += 1
        else:
            dup_cross += 1
    return {
        "writers_train": len(train_w),
        "writers_heldout": len(held_w),
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "n_test": len(test_ids),
        "n_heldout": len(held_ids),
        "unassigned_images": int(missing),
        "empty_splits": empty,
        "duplicate_pixels_same_split": int(dup_same),
        "duplicate_pixels_across_splits": int(dup_cross),
        "index_leak": False,
    }

def _stack(splits, writers_sorted, name):
    indexes = []
    users = []
    for user, writer in enumerate(writers_sorted):
        arr = _as_index(splits[writer][name])
        if arr.size == 0:
            continue
        indexes.append(arr)
        users.append(np.full(arr.shape[0], user, dtype=np.int32))
    if not indexes:
        raise RuntimeError(f"no {name} indexes")
    return np.concatenate(indexes), np.concatenate(users)

def make_bundle(include_test):
    images, labels, writers = open_arrays()
    splits = load_splits()
    writers_sorted = sorted(splits)
    if len(writers_sorted) != 3236:
        raise RuntimeError(f"expected 3236 training writers, got {len(writers_sorted)}")
    train = {writer: _as_index(splits[writer]["train"]) for writer in writers_sorted}
    val_index, val_user = _stack(splits, writers_sorted, "val")
    bundle = {
        "images": images,
        "labels": labels,
        "writers": writers,
        "writers_sorted": writers_sorted,
        "train": train,
        "val_index": val_index,
        "val_user": val_user,
        "include_test": bool(include_test),
    }
    if not include_test:
        bundle["test_index"] = None
        bundle["test_user"] = None
        bundle["held_index"] = None
        bundle["held_user"] = None
        return bundle
    test_index, test_user = _stack(splits, writers_sorted, "test")
    held_idx = np.load(C0 / "indices" / "heldout_images.npy", mmap_mode="r")
    held_idx = np.asarray(held_idx, dtype=np.int64)
    held_names = writers[held_idx]
    order = np.argsort(held_names, kind="mergesort")
    held_idx = held_idx[order]
    held_names = held_names[order]
    change = np.flatnonzero(held_names[1:] != held_names[:-1]) + 1
    starts = np.concatenate([np.asarray([0]), change])
    user = np.empty(held_idx.shape[0], dtype=np.int32)
    for uid, (a, b) in enumerate(zip(starts, np.concatenate([change, np.asarray([held_idx.shape[0]])]))):
        user[a:b] = uid
    bundle["test_index"] = test_index
    bundle["test_user"] = test_user
    bundle["held_index"] = held_idx
    bundle["held_user"] = user
    return bundle

def take_images(bundle, split, index):
    if (not bundle["include_test"]) and split in ("test", "heldout"):
        raise TestGuard("dev touched the test set")
    if split == "test" and bundle["test_index"] is None:
        raise TestGuard("dev touched the test set")
    if split == "heldout" and bundle["held_index"] is None:
        raise TestGuard("dev touched the test set")
    return bundle["images"][index], bundle["labels"][index]
