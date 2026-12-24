import hashlib
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
A_OUT = PROJECT / "out" / "mechA"
LOG = PROJECT / "out" / "B" / "auto_start.log"

def log(message):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%dT%H:%M:%S") + " " + message
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)

def a_alive():
    command = (
        "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | "
        "Select-Object -ExpandProperty CommandLine"
    )
    output = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", command],
        text=True,
        errors="replace",
    )
    return "mechA_run.py" in output

def package_ready():
    report = A_OUT / "MECHA_REPORT.md"
    questions = A_OUT / "QUESTIONS.md"
    effects = A_OUT / "csv" / "per_seed_effects.csv"
    archive = A_OUT / "mechA_pkg.zip"
    recorded = A_OUT / "mechA_pkg.sha256"
    if not all(path.exists() for path in (report, questions, effects, archive, recorded)):
        return False
    if questions.read_text(encoding="utf-8").strip() != "没有":
        return False
    if report.read_text(encoding="utf-8").startswith("确认结果不完整"):
        return False
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    return recorded.read_text(encoding="utf-8").split()[0] == digest

def main():
    log("等待 A 结束")
    while a_alive():
        time.sleep(60)
    time.sleep(30)
    if a_alive() or not package_ready():
        log("A 结束后没有达到文档里的完成条件。不启动 B。")
        raise SystemExit(2)
    log("A 已打包且完成条件满足，启动 B")
    proc = subprocess.run([sys.executable, "-u", str(CODE / "b_run.py"), "start"], cwd=str(CODE))
    log(f"B 退出码 {proc.returncode}")
    raise SystemExit(proc.returncode)

if __name__ == "__main__":
    main()
