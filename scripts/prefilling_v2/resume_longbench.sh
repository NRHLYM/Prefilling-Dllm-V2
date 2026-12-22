#!/bin/bash
# Finish LongBench after the rouge package was missing.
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
import os
import signal
from pathlib import Path
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit():
        continue
    try:
        raw = (entry / "cmdline").read_bytes()
    except OSError:
        continue
    if b"gpu_hold.py" in raw:
        os.kill(int(entry.name), signal.SIGTERM)
        print("killed hold", entry.name)
PY
sleep 5

wait_ranks() {
  local fail=0
  for pid in "$@"; do
    wait "$pid" || fail=1
  done
  if [ "$fail" != 0 ]; then
    echo "a rank failed" >&2
    exit 1
  fi
}

run_task() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  local task=$4
  local answer=$5
  local out=outputs/${name}/longbench/$task
  if [ -f "$out/metrics.json" ]; then
    echo "SKIP $name $task"
    return 0
  fi
  mkdir -p "$out"
  echo "LONGBENCH $name $task"
  local pids=()
  for rank in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/eval_longbench_fastdllm_route.py \
      --training_config "$cfg" \
      --checkpoint "$ckpt" \
      --task "$task" \
      --output_dir "$out" \
      --data_root data/LongBench/data \
      --prompt_config data/LongBench/config/dataset2prompt.json \
      --rank "$rank" \
      --world_size 8 \
      --device cuda:0 \
      --physical_length 16384 \
      --chunk_size 64 \
      --local_window 256 \
      --topk 32 \
      --answer_tokens "$answer" \
      --block_length 32 \
      --threshold 0.9 \
      --bootstrap confidence \
      > "$out/rank${rank}.log" 2>&1 &
    pids+=($!)
  done
  wait_ranks "${pids[@]}"
  python scripts/prefilling_v2/eval_longbench_fastdllm_route.py \
    --training_config "$cfg" \
    --task "$task" \
    --output_dir "$out" \
    --data_root data/LongBench/data \
    --world_size 8 \
    --physical_length 16384 \
    --chunk_size 64 \
    --local_window 256 \
    --topk 32 \
    --answer_tokens "$answer" \
    --block_length 32 \
    --merge \
    | tee -a "$LOG/${name}_longbench.log"
}

ROUTE_CKPT=outputs/v2-longalign-sft/step-1220
DENSE_CKPT=outputs/v2-longalign-sft-dense3/step-1220
test -f "$ROUTE_CKPT/trainable_state.pt"
test -f "$DENSE_CKPT/trainable_state.pt"
route_rest=(
  gov_report:512
  qmsum:512
  multi_news:512
  samsum:128
  trec:64
  triviaqa:32
  passage_count:32
  passage_retrieval_en:32
  lcc:64
  repobench-p:64
)
dense_all=(
  narrativeqa:128
  qasper:128
  multifieldqa_en:64
  hotpotqa:32
  2wikimqa:32
  musique:32
  gov_report:512
  qmsum:512
  multi_news:512
  samsum:128
  trec:64
  triviaqa:32
  passage_count:32
  passage_retrieval_en:32
  lcc:64
  repobench-p:64
)
for item in "${route_rest[@]}"; do
  run_task v2-longalign-sft configs/v2-longalign-sft.json "$ROUTE_CKPT" "${item%%:*}" "${item##*:}"
done
for item in "${dense_all[@]}"; do
  run_task v2-longalign-sft-dense3 configs/v2-longalign-sft-dense3.json "$DENSE_CKPT" "${item%%:*}" "${item##*:}"
done
echo LONGALIGN_SFT_DONE
