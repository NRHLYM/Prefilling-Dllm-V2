#!/bin/bash
# Queued post-training evaluation after run_nqbs_sft.sh completes:
#   1. Test A: Per-layer routing recall probe (layers 3,7,11,15,19,23,27) on both models
#   2. Test B: Causal ablation (local_only + random_topk on the 7 sparse layers) on both models
#   3. Test C: Full 16-task LongBench evaluation on both models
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

while pgrep -f 'scripts/prefilling_v2/run_nqbs_sft.sh' >/dev/null 2>&1; do
  echo "waiting for run_nqbs_sft.sh $(date +%H:%M:%S)"
  sleep 60
done
echo "run_nqbs_sft.sh finished at $(date)"

( while true; do touch /Data/prefilling-dllm/train/hold.pause; sleep 60; done ) &
PAUSE_LOOP=$!
cleanup() {
  kill "$PAUSE_LOOP" 2>/dev/null || true
  rm -f /Data/prefilling-dllm/train/hold.pause
}
trap cleanup EXIT

kill_holds() {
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
        print("killed hold", entry.name)
PY
  sleep 5
}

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

STEPS=$(cat "$LOG/nqbs_steps.txt")
A_NAME=v2-nqbs-sft-dsw
A_CFG=configs/v2-nqbs-sft-dsw.json
A_CKPT=outputs/v2-nqbs-sft-dsw/step-${STEPS}
B_NAME=v2-nqbs-sft-dsw-xlayer
B_CFG=configs/v2-nqbs-sft-dsw-xlayer.json
B_CKPT=outputs/v2-nqbs-sft-dsw-xlayer/step-${STEPS}

test -f "$A_CKPT/trainable_state.pt"
test -f "$B_CKPT/trainable_state.pt"

run_probe() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  local out=outputs/${name}/route_probe
  mkdir -p "$out"
  kill_holds
  for task in ruler_sn ruler_mkmq ruler_vt; do
    for length in 16384 32768 65536; do
      if [ -s "$out/len${length}/${task}/probe_summary.json" ]; then
        echo "SKIP PROBE $name $task $length"
        continue
      fi
      echo "PROBE $name $task $length $(date)"
      local pids=()
      for rank in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/probe_and_ablate_dsw_route.py           --action probe --mode eval           --training_config "$cfg"           --checkpoint "$ckpt"           --output_dir "$out"           --task "$task"           --max_seq_len "$length"           --num_samples 100           --rank "$rank"           --world_size 8           --device cuda:0           > "$out/${task}_${length}_r${rank}.log" 2>&1 &
        pids+=($!)
      done
      wait_ranks "${pids[@]}"
      python scripts/prefilling_v2/probe_and_ablate_dsw_route.py         --action probe --mode merge         --output_dir "$out"         --task "$task"         --max_seq_len "$length"         --world_size 8         | tee -a "$LOG/${name}_route_probe.log"
    done
  done
}

run_ablation() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  local abl=$4
  local out=outputs/${name}/ruler_${abl}
  mkdir -p "$out"
  kill_holds
  for task in ruler_sn ruler_mkmq ruler_vt; do
    for length in 16384 32768 65536; do
      if [ -s "$out/len${length}/${task}/metrics.json" ]; then
        echo "SKIP ABLATE $name $abl $task $length"
        continue
      fi
      echo "ABLATE $name $abl $task $length $(date)"
      local pids=()
      for rank in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/probe_and_ablate_dsw_route.py           --action ablate --ablation "$abl" --seed 7 --           --mode eval           --training_config "$cfg"           --checkpoint "$ckpt"           --output_dir "$out"           --task "$task"           --max_seq_len "$length"           --num_samples 100           --rank "$rank"           --world_size 8           --device cuda:0           --block_length 32           --threshold 0.9           --bootstrap confidence           > "$out/${task}_${length}_r${rank}.log" 2>&1 &
        pids+=($!)
      done
      wait_ranks "${pids[@]}"
      python scripts/from_dense16k/eval_ruler.py         --mode merge         --output_dir "$out"         --task "$task"         --max_seq_len "$length"         --world_size 8         | tee -a "$LOG/${name}_ruler_${abl}.log"
    done
  done
  python scripts/from_dense16k/eval_ruler.py     --mode summary     --output_dir "$out"     --lengths 16384 32768 65536     --tasks ruler_sn ruler_mkmq ruler_vt     | tee -a "$LOG/${name}_ruler_${abl}.log"
}

run_longbench_task() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  local task=$4
  local answer=$5
  local out=outputs/${name}/longbench/$task
  if [ -f "$out/metrics.json" ]; then
    echo "SKIP LONGBENCH $name $task"
    return 0
  fi
  mkdir -p "$out"
  echo "LONGBENCH $name $task $(date)"
  local pids=()
  for rank in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/eval_longbench_fastdllm_route.py       --training_config "$cfg"       --checkpoint "$ckpt"       --task "$task"       --output_dir "$out"       --data_root data/LongBench/data       --prompt_config data/LongBench/config/dataset2prompt.json       --rank "$rank"       --world_size 8       --device cuda:0       --physical_length 16384       --chunk_size 64       --local_window 256       --topk 32       --answer_tokens "$answer"       --block_length 32       --threshold 0.9       --bootstrap confidence       > "$out/rank${rank}.log" 2>&1 &
    pids+=($!)
  done
  wait_ranks "${pids[@]}"
  python scripts/prefilling_v2/eval_longbench_fastdllm_route.py     --training_config "$cfg"     --task "$task"     --output_dir "$out"     --data_root data/LongBench/data     --world_size 8     --physical_length 16384     --chunk_size 64     --local_window 256     --topk 32     --answer_tokens "$answer"     --block_length 32     --merge --allow_empty_predictions | tee -a "$LOG/${name}_longbench.log"
}

run_longbench_all() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  kill_holds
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
    run_longbench_task "$name" "$cfg" "$ckpt" "${item%%:*}" "${item##*:}"
  done
}

# 1. Test A: Per-layer routing recall probe
run_probe "$A_NAME" "$A_CFG" "$A_CKPT"
run_probe "$B_NAME" "$B_CFG" "$B_CKPT"

# 2. Test B: Causal ablation on the 7 sparse layers
run_ablation "$A_NAME" "$A_CFG" "$A_CKPT" local_only
run_ablation "$A_NAME" "$A_CFG" "$A_CKPT" random_topk
run_ablation "$B_NAME" "$B_CFG" "$B_CKPT" local_only
run_ablation "$B_NAME" "$B_CFG" "$B_CKPT" random_topk

# 3. Test C: Full 16-task LongBench on both models
run_longbench_all "$A_NAME" "$A_CFG" "$A_CKPT"
run_longbench_all "$B_NAME" "$B_CFG" "$B_CKPT"

echo POST_NQBS_EVAL_DONE
