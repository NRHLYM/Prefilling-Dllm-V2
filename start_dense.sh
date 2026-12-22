#!/bin/bash
set -u
cd /Data/prefilling-dllm/train
mkdir -p logs outputs
touch hold.pause
kill 144 145 146 147 148 149 150 151 2>/dev/null || true
sleep 3
export PYTHONPATH=/Data/prefilling-dllm/train
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NCCL_IB_DISABLE=1
export TOKENIZERS_PARALLELISM=false
python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m prefilling_v2.train_fulltext \
  --config configs/dense-extension-s500-noruler.json \
  >> logs/dense-noruler.log 2>&1
status=$?
echo "TRAIN_EXIT ${status}" >> logs/dense-noruler.log
rm -f hold.pause
exit "${status}"
