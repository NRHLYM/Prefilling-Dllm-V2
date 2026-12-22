#!/bin/bash
set -euo pipefail
echo "[$(date)] Waiting for run_lastdense_mean_after.sh and run_layer_gt_oracle_after.sh..."
while pgrep -f 'run_lastdense_mean_after.sh' >/dev/null 2>&1 || pgrep -f 'run_layer_gt_oracle_after.sh' >/dev/null 2>&1; do
  sleep 60
done
echo "[$(date)] Starting v2-nqbs-sft-fulldense baseline..."
exec bash /Data/prefilling-dllm/train/scripts/prefilling_v2/run_fulldense_baseline_after.sh
