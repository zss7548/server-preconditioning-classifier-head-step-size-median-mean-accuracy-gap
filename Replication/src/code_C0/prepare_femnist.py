import hashlib
import json
import math
import os
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
DATA = PROJECT / "data" / "femnist"
OUT = PROJECT / "out" / "C0"
TZ = timezone(timedelta(hours=8))

def _sha_bytes(payload):
    return hashlib.sha256(payload).hexdigest()

def _sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _stop(text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "QUESTIONS_C0.md").write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    print(text, flush=True)
    raise SystemExit(2)

def _parts(n):
    raw = [0.8 * n, 0.1 * n, 0.1 * n]
    counts = [int(math.floor(value)) for value in raw]
    left = n - sum(counts)
    order = sorted(range(3), key=lambda i: (raw[i] - counts[i], -i), reverse=True)
    for i in range(left):
        counts[order[i]] += 1
    train, val, test = counts
    if val < 1 and train > 1:
        train -= 1
        val += 1
    if test < 1 and train > 1:
        train -= 1
        test += 1
    if min(train, val, test) < 1:
        _stop(f"书写者样本数 {n} 无法分成各至少 1 张，且本说明没有给出进一步规则。")
    return train, val, test

def _from_huggingface():
    from datasets import load_dataset

    try:
        dataset = load_dataset("flwrlabs/femnist")
    except Exception:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        dataset = load_dataset("flwrlabs/femnist")
    parts = dataset if "train" in getattr(dataset, "keys", lambda: [])() else {"all": dataset}
    images = []
    labels = []
    writers = []
    for _split, frame in parts.items():
        names = set(frame.column_names)
        writer_key = next((key for key in ("writer_id", "user_id", "writer") if key in names), None)
        if writer_key is None:
            raise RuntimeError(f"没有书写者编号列：{sorted(names)}")
        image_key = "image" if "image" in names else "img"
        label_key = "label" if "label" in names else "character"
        for index, row in enumerate(frame):
            if index % 100000 == 0:
                print(f"rows {index}", flush=True)
            image = np.asarray(row[image_key], dtype=np.uint8)
            if image.ndim == 3:
                image = image[..., 0]
            if image.shape != (28, 28):
                raise RuntimeError(f"图像形状 {image.shape}")
            images.append(image)
            labels.append(int(row[label_key]))
            writers.append(str(row[writer_key]))
    return np.stack(images), np.asarray(labels, dtype=np.int64), np.asarray(writers)

def _from_leaf():
    raise RuntimeError("LEAF 官方按书写者划分的原始数据没有在本地找到，也没有可用的官方下载入口写进本脚本。")

def _quantile(values, q):
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))

def main():
    import sys
    sys.path.insert(0, str(CODE))
    sys.path.insert(0, str(PROJECT))
    sys.path.append(str(CODE / "vendor"))
    from derive import derive
    globals()["derive"] = derive
    errors = []
    source = None
    try:
        images, labels, writers = _from_huggingface()
        source = "huggingface:flwrlabs/femnist endpoint=" + os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    except Exception:
        errors.append("Hugging Face flwrlabs/femnist\n" + traceback.format_exc())
        try:
            images, labels, writers = _from_leaf()
            source = "leaf"
        except Exception:
            errors.append("LEAF\n" + traceback.format_exc())
            _stop("两种 FEMNIST 来源都失败。没有改用 EMNIST。\n\n" + "\n".join(errors))
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        _stop(f"图像不是 28×28，形状 {images.shape}。")
    if int(labels.max()) > 61 or int(labels.min()) < 0 or len(set(labels.tolist())) > 62:
        _stop(f"标签超出 62 类：min {labels.min()} max {labels.max()}。")
    DATA.mkdir(parents=True, exist_ok=True)
    np.save(DATA / "images.npy", images)
    np.save(DATA / "labels.npy", labels)
    np.save(DATA / "writers.npy", writers)
    by_writer = {}
    for index, writer in enumerate(writers.tolist()):
        by_writer.setdefault(writer, []).append(index)
    kept = {writer: np.asarray(idxs, dtype=np.int64) for writer, idxs in by_writer.items() if len(idxs) >= 20}
    dropped = len(by_writer) - len(kept)
    names = sorted(kept)
    order = np.random.default_rng(derive("femnist_heldout", 20261202)).permutation(len(names))
    held_n = int(math.floor(len(names) * 0.1 + 0.5))
    held = [names[int(i)] for i in order[:held_n]]
    train_writers = [names[int(i)] for i in order[held_n:]]
    splits = {}
    train_counts = []
    for writer in train_writers:
        idxs = kept[writer]
        perm = np.random.default_rng(derive("femnist_split", writer)).permutation(idxs.shape[0])
        shuffled = idxs[perm]
        n_train, n_val, n_test = _parts(int(shuffled.shape[0]))
        splits[writer] = {
            "train": shuffled[:n_train].tolist(),
            "val": shuffled[n_train:n_train + n_val].tolist(),
            "test": shuffled[n_train + n_val:].tolist(),
        }
        train_counts.append(n_train)
    held_index = np.concatenate([kept[writer] for writer in held])
    OUT.mkdir(parents=True, exist_ok=True)
    index_dir = OUT / "indices"
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "heldout_writers.json").write_text(json.dumps(held, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (index_dir / "splits.json").write_text(json.dumps(splits) + "\n", encoding="utf-8")
    np.save(index_dir / "heldout_images.npy", held_index)
    sha_lines = []
    for path in sorted(index_dir.iterdir()):
        if path.is_file():
            sha_lines.append(f"{_sha_file(path)}  {path.name}")
    (OUT / "index_sha256.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    counts = np.asarray(train_counts, dtype=np.float64)
    steps = np.ceil(counts / 32.0)
    entropies = []
    for writer, parts in splits.items():
        y = labels[np.asarray(parts["train"], dtype=np.int64)]
        _values, freq = np.unique(y, return_counts=True)
        p = freq.astype(np.float64) / float(freq.sum())
        entropies.append(float(-(p * np.log2(p)).sum()))
    same_user_images = sum(len(parts["test"]) for parts in splits.values())
    record = {
        "source": source,
        "downloaded_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "dropped_writers_lt_20": dropped,
        "files": {name: _sha_file(DATA / name) for name in ("images.npy", "labels.npy", "writers.npy")},
    }
    (OUT / "source.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# C0 FEMNIST",
        "",
        f"来源 {source}。下载时间 {record['downloaded_at']}。",
        f"去掉样本数少于 20 的书写者 {dropped} 个。",
        f"书写者总数（去掉之后）{len(names)}，留出 {len(held)}，参与训练 {len(train_writers)}。",
        "",
        "参与训练的客户端，训练样本数：",
        f"- 最小 {_quantile(counts, 0)}，10% {_quantile(counts, 0.1)}，中位 {_quantile(counts, 0.5)}，90% {_quantile(counts, 0.9)}，最大 {_quantile(counts, 1)}。",
        f"- 最大与最小之比 {float(counts.max() / counts.min()):.6f}。",
        "本地步数 ceil(n/32)：",
        f"- 最小 {_quantile(steps, 0)}，10% {_quantile(steps, 0.1)}，中位 {_quantile(steps, 0.5)}，90% {_quantile(steps, 0.9)}，最大 {_quantile(steps, 1)}。",
        f"标签熵中位数 {_quantile(entropies, 0.5):.6f}。",
        f"同用户测试样本数 {same_user_images}。",
        f"同用户测试可用用户数 {len(train_writers)}。",
        f"未见用户测试样本数 {int(held_index.shape[0])}。",
        "",
    ]
    (OUT / "C0_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "QUESTIONS_C0.md").write_text("没有\n", encoding="utf-8")
    print("wrote C0_REPORT.md", flush=True)

if __name__ == "__main__":
    main()
