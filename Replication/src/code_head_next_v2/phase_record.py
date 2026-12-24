import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def script_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def output_entry(path: Path, rows=None):
    rel = str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    return {"path": rel, "sha256": file_sha256(path), "rows": rows}

def assert_phase_dir(path: Path):
    resolved = path.resolve()
    allowed = [
        (ROOT / "out" / "phaseA").resolve(),
        (ROOT / "out" / "phaseB").resolve(),
        (ROOT / "out" / "phaseC").resolve(),
        (ROOT / "out" / "phaseD").resolve(),
        (ROOT / "out" / "phaseE").resolve(),
        (ROOT / "out" / "phaseE3").resolve(),
        (ROOT / "out" / "phaseE3b").resolve(),
        (ROOT / "out" / "phaseE4").resolve(),
        (ROOT / "out" / "phaseE4c").resolve(),
        (ROOT / "out" / "phaseSHK").resolve(),
        (ROOT / "out" / "main_shk").resolve(),
        (ROOT / "out" / "eps_p2").resolve(),
        (ROOT / "out" / "pilot").resolve(),
        (ROOT / "out" / "preview").resolve(),
    ]
    if not any(resolved == root or root in resolved.parents for root in allowed):
        raise SystemExit(f"refusing to write outside the registered out directories: {resolved}")

def append_record(phase: str, record: dict):
    path = ROOT / "out" / phase / "runs.jsonl"
    assert_phase_dir(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    with lock_path.open("a+") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() < 1:
            lock.write(" ")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
        finally:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
