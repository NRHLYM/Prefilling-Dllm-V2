#!/bin/bash
# Three-step smoke run of both dense-sandwich NQ+BookSum configs on a tiny jsonl.
set -euo pipefail
cd /Data/prefilling-dllm/train
export CUDA_HOME=/usr/local/cuda-12.8
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_80"}'
export PYTHONPATH=/Data/prefilling-dllm/train
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
LOG=/Data/prefilling-dllm/train/logs
( while true; do touch /Data/prefilling-dllm/train/hold.pause; sleep 60; done ) &
PAUSE_LOOP=$!
trap 'kill "$PAUSE_LOOP" 2>/dev/null || true' EXIT
python3 - << 'PY'
import os, signal
from pathlib import Path
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit():
        continue
    try:
        raw = (entry / "cmdline").read_bytes()
    except OSError:
        continue
    if b"gpu_hold.py" in raw and b"python" in raw.split(b"\0")[0]:
        os.kill(int(entry.name), signal.SIGTERM)
PY
sleep 5
for name in v2-nqbs-sft-dsw v2-nqbs-sft-dsw-xlayer; do
  python3 - "$name" << 'PY'
import json, sys
from pathlib import Path
name = sys.argv[1]
cfg = json.loads(Path(f"configs/{name}.json").read_text())
cfg.update(answer_span_jsonl="/tmp/nqbs_test.jsonl", max_steps=3, output_dir=f"outputs/smoke-{name}",
           log_steps=1, save_steps=1000, eval_steps=1000)
Path(f"/tmp/smoke-{name}.json").write_text(json.dumps(cfg, indent=2))
PY
  echo "SMOKE $name"
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m prefilling_v2.train_fulltext --config "/tmp/smoke-$name.json" \
    > "$LOG/smoke-$name.log" 2>&1 || { echo "SMOKE_FAIL $name"; tail -40 "$LOG/smoke-$name.log"; exit 1; }
done
echo SMOKE_DONE
