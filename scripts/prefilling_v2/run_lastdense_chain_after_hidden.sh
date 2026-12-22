#!/bin/bash
set -euo pipefail
cd /Data/prefilling-dllm/train
while pgrep -f "scripts/prefilling_v2/run_hidden_xlayer_after.sh" >/dev/null 2>&1; do
  echo "waiting for run_hidden_xlayer_after.sh $(date +%H:%M:%S)"
  sleep 60
done
echo "run_hidden_xlayer_after.sh finished at $(date), launching lastdense + chain"
exec bash scripts/prefilling_v2/run_oracle_and_new_xlayer.sh
