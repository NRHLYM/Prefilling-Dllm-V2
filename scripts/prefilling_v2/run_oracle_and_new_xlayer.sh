#!/bin/bash
# End-to-end pipeline:
#   Phase 1: LongBench GT-chunk oracle (oracle_chunk=topk, oracle_top1_all=top1)
#            + Full-Dense baseline (local_window=16384) on 4 representative QA tasks
#            for v2-nqbs-sft-dsw and v2-nqbs-sft-dsw-xlayer.
#   Phase 2: Train v2-nqbs-sft-dsw-lastdense (Layer 27 Dense Teacher -> 6 sparse layers)
#            + RULER (16k/32k/64k) + LongBench (16 tasks).
#   Phase 3: Train v2-nqbs-sft-dsw-chain (adjacent sparse chain 3->7->11->15->19->23->27)
#            + RULER (16k/32k/64k) + LongBench (16 tasks).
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
STEPS=$(cat "$LOG/nqbs_steps.txt")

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

# --- Phase 1 helpers: Full-Dense eval & GT-chunk Oracle (topk / top1) ---
run_fulldense_lb() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  local task=$4
  local answer=$5
  local out=outputs/${name}/longbench_fulldense/$task
  if [ -f "$out/metrics.json" ]; then
    echo "SKIP FULLDENSE_LB $name $task"
    return 0
  fi
  mkdir -p "$out"
  echo "FULLDENSE_LB $name $task $(date)"
  local pids=()
  for rank in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/eval_longbench_fastdllm_route.py       --training_config "$cfg"       --checkpoint "$ckpt"       --task "$task"       --output_dir "$out"       --data_root data/LongBench/data       --prompt_config data/LongBench/config/dataset2prompt.json       --rank "$rank"       --world_size 8       --device cuda:0       --physical_length 16384       --chunk_size 64       --local_window 16384       --topk 32       --answer_tokens "$answer"       --block_length 32       --threshold 0.9       --bootstrap confidence       > "$out/rank${rank}.log" 2>&1 &
    pids+=($!)
  done
  wait_ranks "${pids[@]}"
  python scripts/prefilling_v2/eval_longbench_fastdllm_route.py     --training_config "$cfg"     --task "$task"     --output_dir "$out"     --data_root data/LongBench/data     --world_size 8     --physical_length 16384     --chunk_size 64     --local_window 16384     --topk 32     --answer_tokens "$answer"     --block_length 32     --merge --allow_empty_predictions | tee -a "$LOG/${name}_lb_fulldense.log"
}

run_gt_oracle_lb() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  local variant=$4
  local task=$5
  local out=outputs/${name}/longbench_${variant}/$task
  if [ -f "$out/DONE" ]; then
    echo "SKIP GT_ORACLE $name $variant $task"
    return 0
  fi
  mkdir -p "$out"
  echo "GT_ORACLE $name $variant $task $(date)"
  local pids=()
  for rank in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/longbench_failure.py       --training_config "$cfg"       --checkpoint "$ckpt"       --data_root data/LongBench/data       --prompt_config data/LongBench/config/dataset2prompt.json       --output_dir "$out"       --task "$task"       --rank "$rank"       --world_size 8       --device cuda:0       --physical_length 16384       --chunk_size 64       --local_window 256       --topk 32       --block_length 32       --threshold 0.9       --oracle_variant "$variant"       > "$out/rank${rank}.log" 2>&1 &
    pids+=($!)
  done
  wait_ranks "${pids[@]}"
  touch "$out/DONE"
}

# --- Phase 2 & 3 helpers: Train, RULER, LongBench ---
train_one() {
  local cfg=$1
  local log=$2
  local ckpt=$3
  if [ -f "$ckpt/trainable_state.pt" ]; then
    echo "SKIP TRAIN $cfg"
    return 0
  fi
  kill_holds
  echo "TRAIN $cfg $(date)" | tee -a "$log"
  python -m torch.distributed.run --standalone --nproc_per_node=8     -m prefilling_v2.train_fulltext --config "$cfg"     >> "$log" 2>&1
  echo "TRAIN_END $cfg $(date)" | tee -a "$log"
}

eval_ruler() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  local out=outputs/${name}/ruler
  mkdir -p "$out"
  kill_holds
  for task in ruler_sn ruler_mkmq ruler_vt; do
    for length in 16384 32768 65536; do
      if [ -s "$out/len${length}/${task}/metrics.json" ]; then
        echo "SKIP RULER $name $task $length"
        continue
      fi
      echo "RULER $name $task $length $(date)"
      local pids=()
      for rank in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$rank python scripts/from_dense16k/eval_ruler.py           --mode eval           --training_config "$cfg"           --checkpoint "$ckpt"           --output_dir "$out"           --task "$task"           --max_seq_len "$length"           --num_samples 100           --rank "$rank"           --world_size 8           --device cuda:0           --block_length 32           --threshold 0.9           --bootstrap confidence           > "$out/${task}_${length}_r${rank}.log" 2>&1 &
        pids+=($!)
      done
      wait_ranks "${pids[@]}"
      python scripts/from_dense16k/eval_ruler.py         --mode merge         --output_dir "$out"         --task "$task"         --max_seq_len "$length"         --world_size 8         | tee -a "$LOG/${name}_ruler.log"
    done
  done
  python scripts/from_dense16k/eval_ruler.py     --mode summary     --output_dir "$out"     --lengths 16384 32768 65536     --tasks ruler_sn ruler_mkmq ruler_vt     | tee -a "$LOG/${name}_ruler.log"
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
    local task="${item%%:*}"
    local answer="${item##*:}"
    local out=outputs/${name}/longbench/$task
    if [ -f "$out/metrics.json" ]; then
      echo "SKIP LONGBENCH $name $task"
      continue
    fi
    mkdir -p "$out"
    echo "LONGBENCH $name $task $(date)"
    local pids=()
    for rank in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/eval_longbench_fastdllm_route.py         --training_config "$cfg"         --checkpoint "$ckpt"         --task "$task"         --output_dir "$out"         --data_root data/LongBench/data         --prompt_config data/LongBench/config/dataset2prompt.json         --rank "$rank"         --world_size 8         --device cuda:0         --physical_length 16384         --chunk_size 64         --local_window 256         --topk 32         --answer_tokens "$answer"         --block_length 32         --threshold 0.9         --bootstrap confidence         > "$out/rank${rank}.log" 2>&1 &
      pids+=($!)
    done
    wait_ranks "${pids[@]}"
    python scripts/prefilling_v2/eval_longbench_fastdllm_route.py       --training_config "$cfg"       --task "$task"       --output_dir "$out"       --data_root data/LongBench/data       --world_size 8       --physical_length 16384       --chunk_size 64       --local_window 256       --topk 32       --answer_tokens "$answer"       --block_length 32       --merge --allow_empty_predictions | tee -a "$LOG/${name}_longbench.log"
  done
}

# ==========================================================
# PHASE 1: LongBench Full-Dense + GT-chunk (topk & top1)
# ==========================================================
kill_holds
REP_TASKS=(hotpotqa:32 2wikimqa:32 musique:32 multifieldqa_en:64)
for model_name in v2-nqbs-sft-dsw v2-nqbs-sft-dsw-xlayer; do
  ckpt=outputs/${model_name}/step-${STEPS}
  for item in "${REP_TASKS[@]}"; do
    task="${item%%:*}"
    ans="${item##*:}"
    run_fulldense_lb "$model_name" "configs/${model_name}-fulldense-eval.json" "$ckpt" "$task" "$ans"
    run_gt_oracle_lb "$model_name" "configs/${model_name}.json" "$ckpt" oracle_chunk "$task"
    run_gt_oracle_lb "$model_name" "configs/${model_name}.json" "$ckpt" oracle_top1_all "$task"
  done
done
echo PHASE1_ORACLE_DONE

# ==========================================================
# PHASE 2: Setting 1 - Layer 27 Dense Teacher -> 6 sparse
# ==========================================================
LD_NAME=v2-nqbs-sft-dsw-lastdense
LD_CFG=configs/${LD_NAME}.json
LD_CKPT=outputs/${LD_NAME}/step-${STEPS}
train_one "$LD_CFG" "$LOG/nqbs_sft_dsw_lastdense.log" "$LD_CKPT"
test -f "$LD_CKPT/trainable_state.pt"
eval_ruler "$LD_NAME" "$LD_CFG" "$LD_CKPT"
run_longbench_all "$LD_NAME" "$LD_CFG" "$LD_CKPT"
echo PHASE2_LASTDENSE_DONE

# ==========================================================
# PHASE 3: Setting 2 - Adjacent Sparse Chain (3->7->...->27)
# ==========================================================
CH_NAME=v2-nqbs-sft-dsw-chain
CH_CFG=configs/${CH_NAME}.json
CH_CKPT=outputs/${CH_NAME}/step-${STEPS}
train_one "$CH_CFG" "$LOG/nqbs_sft_dsw_chain.log" "$CH_CKPT"
test -f "$CH_CKPT/trainable_state.pt"
eval_ruler "$CH_NAME" "$CH_CFG" "$CH_CKPT"
run_longbench_all "$CH_NAME" "$CH_CFG" "$CH_CKPT"
echo PHASE3_CHAIN_DONE
echo ALL_ORACLE_AND_NEW_XLAYER_DONE
