#!/bin/bash
set -euo pipefail
cd /Data/prefilling-dllm/train
export CUDA_HOME=/usr/local/cuda-12.8
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_80"}'
export PYTHONPATH=/Data/prefilling-dllm/train
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

( while true; do touch /Data/prefilling-dllm/train/hold.pause; sleep 60; done ) &
PAUSE_LOOP=$!
trap 'kill "$PAUSE_LOOP" 2>/dev/null || true; rm -f /Data/prefilling-dllm/train/hold.pause' EXIT

python3 - << "PY"
import os, signal
from pathlib import Path
for e in Path("/proc").iterdir():
    if not e.name.isdigit(): continue
    try: raw = (e/"cmdline").read_bytes()
    except OSError: continue
    if b"gpu_hold.py" in raw and b"python" in raw.split(b"\0")[0]:
        os.kill(int(e.name), signal.SIGTERM)
PY
sleep 3

OUT=outputs/v2-nqbs-sft-dsw-lastdense/sink_probe
mkdir -p "$OUT"
for task in ruler_sn ruler_mkmq; do
  for len in 16384 65536; do
    echo "=== SINK PROBE $task $len $(date) ==="
    pids=()
    for r in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$r python scripts/prefilling_v2/probe_dense_teacher_sink.py \
        --mode eval --task "$task" --max_seq_len "$len" --num_samples 40 \
        --rank "$r" --world_size 8 --device cuda:0 \
        > "$OUT/${task}_${len}_r${r}.log" 2>&1 &
      pids+=($!)
    done
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    [ "$fail" = 0 ] || { echo "RANK FAILED"; tail -n 20 "$OUT/${task}_${len}_r0.log"; exit 1; }
    python scripts/prefilling_v2/probe_dense_teacher_sink.py \
      --mode merge --task "$task" --max_seq_len "$len" --world_size 8
  done
done
echo SINK_PROBE_DONE
