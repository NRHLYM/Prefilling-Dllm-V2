import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path("/Data/prefilling-dllm/train")
PACK_LOG = Path("/Data/prefilling-dllm/data/dolma3_longmino/pack_1b.log")
PACK_META = Path("/Data/prefilling-dllm/data/dolma3_longmino/dream-16k-onedoc-1b/train.meta.json")
PACK_BIN = Path("/Data/prefilling-dllm/data/dolma3_longmino/dream-16k-onedoc-1b/train.bin")
STAGE1_CKPT = ROOT / "outputs/dense-extension-s500-noruler/step-125/trainable_state.pt"
STAGE1_LOG = ROOT / "logs/dense-noruler.log"
CONFIG = ROOT / "configs/v2-noruler-1b.json"
LOG = ROOT / "logs/wait_stage2.log"
PAUSE = ROOT / "hold.pause"


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%dT%H:%M:%S%z ") + msg
    with LOG.open("a") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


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


def stage1_ok():
    if not STAGE1_CKPT.is_file() or not STAGE1_LOG.is_file():
        return False
    text = STAGE1_LOG.read_text(errors="ignore")
    if "TRAIN_EXIT 0" not in text:
        return False
    return not any("train_fulltext" in cmd and "dense-extension-s500-noruler" in cmd for _, cmd in cmdlines())


def stage1_failed():
    if not STAGE1_LOG.is_file():
        return False
    text = STAGE1_LOG.read_text(errors="ignore")
    return "TRAIN_EXIT " in text and "TRAIN_EXIT 0" not in text


def pack_ok():
    if not PACK_LOG.is_file() or not PACK_META.is_file() or not PACK_BIN.is_file():
        return False
    return "PACK_DONE" in PACK_LOG.read_text(errors="ignore")


def stop_keepalive():
    PAUSE.write_text("stage2\n")
    for pid, cmd in cmdlines():
        if cmd.strip().endswith("gpu_hold.py"):
            os.kill(pid, signal.SIGTERM)
            log(f"stopped keepalive pid={pid}")
    time.sleep(3)


def main():
    log("waiting for stage1 step-125 and the 16k pack")
    while True:
        if stage1_failed():
            log("STAGE1_FAILED")
            raise SystemExit(1)
        if stage1_ok() and pack_ok():
            break
        time.sleep(30)
    meta = json.loads(PACK_META.read_text())
    train_packs = int(meta["pack_count"]) - 128
    if train_packs <= 0:
        log(f"PACK_TOO_SMALL pack_count={meta['pack_count']}")
        raise SystemExit(1)
    steps = math.ceil(train_packs / 8)
    config = json.loads(CONFIG.read_text())
    config["max_steps"] = steps
    config["warmup_steps"] = min(50, max(1, steps // 20))
    CONFIG.write_text(json.dumps(config, indent=2) + "\n")
    log(f"launch steps={steps} train_packs={train_packs} warmup={config['warmup_steps']}")
    stop_keepalive()
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "NCCL_IB_DISABLE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    log_path = ROOT / "logs/v2-noruler-1b.log"
    with log_path.open("a") as handle:
        proc = subprocess.Popen(
            [
                "python3",
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=8",
                "-m",
                "prefilling_v2.train_fulltext",
                "--config",
                str(CONFIG),
            ],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    log(f"STAGE2_PID {proc.pid}")
    status = proc.wait()
    log(f"STAGE2_EXIT {status}")
    PAUSE.unlink(missing_ok=True)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
