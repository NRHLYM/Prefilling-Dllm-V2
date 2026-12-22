#!/bin/bash
set -u
cd /Data/prefilling-dllm/train
for pid in $(ps -eo pid,cmd | awk '/[g]pu_hold.py/ {print $1}'); do
  if tr '\0' '\n' < /proc/$pid/environ | grep -qx 'CUDA_VISIBLE_DEVICES=0'; then
    kill "$pid" || true
  fi
done
sleep 3
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_80"}'
export PYTHONPATH=/Data/prefilling-dllm/train
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python -u /Data/prefilling-dllm/train/layer_output_logit_recall.py
status=$?
echo PROBE_EXIT:$status
mem=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "$mem" -lt 400 ]; then
  CUDA_VISIBLE_DEVICES=0 setsid python -u /Data/prefilling-dllm/train/gpu_hold.py >> /Data/prefilling-dllm/train/logs/gpu_hold_0.log 2>&1 < /dev/null &
  echo HOLDS_RESTORED
fi
exit $status
