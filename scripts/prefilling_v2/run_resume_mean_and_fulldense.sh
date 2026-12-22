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

LOG=/Data/prefilling-dllm/train/logs

echo "[$(date)] Waiting for run_layer_gt_oracle_now.sh to finish..."
while pgrep -f 'run_layer_gt_oracle_now.sh' >/dev/null 2>&1; do
  sleep 30
done
echo "[$(date)] GT oracle finished. Resuming v2-nqbs-sft-dsw-lastdense-mean-softkl from step-1000..."

( while true; do touch /Data/prefilling-dllm/train/hold.pause; sleep 60; done ) &
PAUSE_LOOP=$!
cleanup() {
  kill "$PAUSE_LOOP" 2>/dev/null || true
  rm -f /Data/prefilling-dllm/train/hold.pause
}
trap cleanup EXIT

python -m torch.distributed.run --standalone --nproc_per_node=8   -m prefilling_v2.train_fulltext --config configs/v2-nqbs-sft-dsw-lastdense-mean-softkl-resume.json   >> "$LOG/v2-nqbs-sft-dsw-lastdense-mean-softkl_train.log" 2>&1

echo "[$(date)] Resume training finished. Running evals via run_lastdense_mean_after.sh..."
bash /Data/prefilling-dllm/train/scripts/prefilling_v2/run_lastdense_mean_after.sh >> "$LOG/lastdense_mean_after.log" 2>&1

echo "[$(date)] Starting v2-nqbs-sft-fulldense baseline..."
bash /Data/prefilling-dllm/train/scripts/prefilling_v2/run_fulldense_baseline_after.sh >> "$LOG/fulldense_baseline_after.log" 2>&1
echo "[$(date)] ALL RESUMED QUEUE DONE"
