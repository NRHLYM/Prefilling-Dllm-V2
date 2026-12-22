#!/bin/bash
# RULER then LongBench for the stage-1 16k dense extension checkpoint.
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
NAME=dense-extension-s500-noruler
CFG=configs/dense-extension-s500-noruler.json
CKPT=outputs/dense-extension-s500-noruler/step-125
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
test -f "$CKPT/trainable_state.pt"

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

eval_ruler() {
  local out=outputs/${NAME}/ruler
  mkdir -p "$out"
  for task in ruler_sn ruler_mkmq ruler_vt; do
    for length in 16384 32768 65536; do
      if [ -f "$out/len${length}/${task}/metrics.json" ]; then
        echo "SKIP RULER $NAME $task $length"
        continue
      fi
      echo "RULER $NAME $task $length"
      local pids=()
      for rank in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$rank python scripts/from_dense16k/eval_ruler.py \
          --mode eval \
          --training_config "$CFG" \
          --checkpoint "$CKPT" \
          --output_dir "$out" \
          --task "$task" \
          --max_seq_len "$length" \
          --num_samples 100 \
          --rank "$rank" \
          --world_size 8 \
          --device cuda:0 \
          --block_length 32 \
          --threshold 0.9 \
          --bootstrap confidence \
          > "$out/${task}_${length}_r${rank}.log" 2>&1 &
        pids+=($!)
      done
      wait_ranks "${pids[@]}"
      python scripts/from_dense16k/eval_ruler.py \
        --mode merge \
        --output_dir "$out" \
        --task "$task" \
        --max_seq_len "$length" \
        --world_size 8 \
        | tee -a "$LOG/${NAME}_ruler.log"
    done
  done
  python scripts/from_dense16k/eval_ruler.py \
    --mode summary \
    --output_dir "$out" \
    --lengths 16384 32768 65536 \
    --tasks ruler_sn ruler_mkmq ruler_vt \
    | tee -a "$LOG/${NAME}_ruler.log"
}

eval_longbench() {
  local root=outputs/${NAME}/longbench
  local tasks=(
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
  for item in "${tasks[@]}"; do
    local task=${item%%:*}
    local answer=${item##*:}
    local out=$root/$task
    if [ -f "$out/metrics.json" ]; then
      echo "SKIP LONGBENCH $NAME $task"
      continue
    fi
    mkdir -p "$out"
    echo "LONGBENCH $NAME $task"
    local pids=()
    for rank in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/eval_longbench_fastdllm_dense_ckpt.py \
        --training_config "$CFG" \
        --checkpoint "$CKPT" \
        --task "$task" \
        --output_dir "$out" \
        --data_root data/LongBench/data \
        --prompt_config data/LongBench/config/dataset2prompt.json \
        --rank "$rank" \
        --world_size 8 \
        --device cuda:0 \
        --physical_length 16384 \
        --chunk_size 64 \
        --local_window 16384 \
        --answer_tokens "$answer" \
        --block_length 32 \
        --threshold 0.9 \
        --bootstrap confidence \
        > "$out/rank${rank}.log" 2>&1 &
      pids+=($!)
    done
    wait_ranks "${pids[@]}"
    python scripts/prefilling_v2/eval_longbench_fastdllm_dense_ckpt.py \
      --training_config "$CFG" \
      --checkpoint "$CKPT" \
      --task "$task" \
      --output_dir "$out" \
      --data_root data/LongBench/data \
      --prompt_config data/LongBench/config/dataset2prompt.json \
      --world_size 8 \
      --physical_length 16384 \
      --chunk_size 64 \
      --local_window 16384 \
      --answer_tokens "$answer" \
      --block_length 32 \
      --merge \
      --allow_empty_predictions \
      | tee -a "$LOG/${NAME}_longbench.log"
  done
}

eval_ruler
eval_longbench
echo STAGE1_16K_EVAL_DONE
