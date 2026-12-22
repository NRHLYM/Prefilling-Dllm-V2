#!/bin/bash
set -u
cd /Data/prefilling-dllm/train
mkdir -p logs outputs
touch hold.pause
python3 - << 'PY'
import os
import signal
from pathlib import Path

for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        continue
    if cmd.strip().endswith("gpu_hold.py"):
        os.kill(int(pid), signal.SIGTERM)
        print(f"stopped {pid}", flush=True)
PY
sleep 3
if [ -f logs/v2-noruler-1b.log ]; then
  mv logs/v2-noruler-1b.log logs/v2-noruler-1b.fail1.log
fi
export PYTHONPATH=/Data/prefilling-dllm/train
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NCCL_IB_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="/usr/local/cuda-12.8/bin:${PATH}"
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_80"}'
python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m prefilling_v2.train_fulltext \
  --config /Data/prefilling-dllm/train/configs/v2-noruler-1b.json \
  >> logs/v2-noruler-1b.log 2>&1
status=$?
echo "TRAIN_EXIT ${status}" >> logs/v2-noruler-1b.log
rm -f hold.pause
exit "${status}"
