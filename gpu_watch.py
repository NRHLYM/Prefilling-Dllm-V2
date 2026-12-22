import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/Data/prefilling-dllm/train")
HOLD = ROOT / "gpu_hold.py"
PAUSE = ROOT / "hold.pause"
LOG = ROOT / "logs" / "gpu_watch.log"


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as handle:
        handle.write(time.strftime("%Y-%m-%dT%H:%M:%S%z ") + msg + "\n")


def cmdlines():
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        found.append((int(pid), raw.replace(b"\0", b" ").decode(errors="ignore")))
    return found


def training_alive():
    return any("train_fulltext" in cmd for _, cmd in cmdlines())


def hold_pids():
    return [pid for pid, cmd in cmdlines() if cmd.strip().endswith("gpu_hold.py")]


def idle_gpus():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    idle = []
    for line in out.splitlines():
        index, used = [part.strip() for part in line.split(",")]
        if int(used) < 400:
            idle.append(index)
    return idle


def start_hold(index):
    subprocess.Popen(
        ["python3", str(HOLD)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(index)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def main():
    log("watch start")
    while True:
        if training_alive():
            time.sleep(20)
            continue
        if PAUSE.exists() and time.time() - PAUSE.stat().st_mtime < 180:
            time.sleep(10)
            continue
        idle = idle_gpus()
        if idle:
            log(f"idle gpus {','.join(idle)}")
            for index in idle:
                start_hold(index)
        time.sleep(20)


if __name__ == "__main__":
    main()
