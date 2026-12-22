#!/bin/bash
# 3 new distillation settings based on Attention Sink probe + softkl-t1 breakthrough:
#   1. v2-nqbs-sft-dsw-lastdense-nosink-softkl  (Layer 27 Dense, drop 50% sink heads, soft_kl T=1.0, lam=0.25)
#   2. v2-nqbs-sft-dsw-l19-softkl               (Layer 19 Sparse Teacher -> L3,7,11,15, soft_kl T=1.0, lam=0.25)
#   3. v2-nqbs-sft-dsw-lastdense-nosink         (Layer 27 Dense, drop 50% sink heads, uniform top-32, lam=1.0)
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
    if not entry.name.isdigit(): continue
    try: raw = (entry / "cmdline").read_bytes()
    except OSError: continue
    if b"gpu_hold.py" in raw and b"python" in raw.split(b"\0")[0]:
        os.kill(int(entry.name), signal.SIGTERM)
        print("killed hold", entry.name)
PY
  sleep 5
}

wait_ranks() {
  local fail=0
  for pid in "$@"; do wait "$pid" || fail=1; done
  if [ "$fail" != 0 ]; then echo "a rank failed" >&2; exit 1; fi
}

run_one_model() {
  local name=$1
  local cfg=configs/${name}.json
  local ckpt=outputs/${name}/step-${STEPS}
  local tlog=$LOG/${name}_train.log

  if [ ! -f "$ckpt/trainable_state.pt" ]; then
    kill_holds
    echo "TRAIN $name $(date)" | tee -a "$tlog"
    python -m torch.distributed.run --standalone --nproc_per_node=8       -m prefilling_v2.train_fulltext --config "$cfg"       >> "$tlog" 2>&1
    echo "TRAIN_END $name $(date)" | tee -a "$tlog"
  fi
  test -f "$ckpt/trainable_state.pt"

  # RULER
  local rout=outputs/${name}/ruler
  mkdir -p "$rout"
  kill_holds
  for task in ruler_sn ruler_mkmq ruler_vt; do
    for length in 16384 32768 65536; do
      if [ -s "$rout/len${length}/${task}/metrics.json" ]; then continue; fi
      echo "RULER $name $task $length $(date)"
      local pids=()
      for rank in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$rank python scripts/from_dense16k/eval_ruler.py           --mode eval --training_config "$cfg" --checkpoint "$ckpt"           --output_dir "$rout" --task "$task" --max_seq_len "$length"           --num_samples 100 --rank "$rank" --world_size 8 --device cuda:0           --block_length 32 --threshold 0.9 --bootstrap confidence           > "$rout/${task}_${length}_r${rank}.log" 2>&1 &
        pids+=($!)
      done
      wait_ranks "${pids[@]}"
      python scripts/from_dense16k/eval_ruler.py         --mode merge --output_dir "$rout" --task "$task"         --max_seq_len "$length" --world_size 8         | tee -a "$LOG/${name}_ruler.log"
    done
  done
  python scripts/from_dense16k/eval_ruler.py     --mode summary --output_dir "$rout"     --lengths 16384 32768 65536 --tasks ruler_sn ruler_mkmq ruler_vt     | tee -a "$LOG/${name}_ruler.log"

  # LongBench 16 tasks
  kill_holds
  local tasks=(
    narrativeqa:128 qasper:128 multifieldqa_en:64 hotpotqa:32 2wikimqa:32 musique:32
    gov_report:512 qmsum:512 multi_news:512 samsum:128 trec:64 triviaqa:32
    passage_count:32 passage_retrieval_en:32 lcc:64 repobench-p:64
  )
  for item in "${tasks[@]}"; do
    local task="${item%%:*}"
    local answer="${item##*:}"
    local lb_out=outputs/${name}/longbench/$task
    if [ -f "$lb_out/metrics.json" ]; then continue; fi
    mkdir -p "$lb_out"
    echo "LONGBENCH $name $task $(date)"
    local pids=()
    for rank in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/eval_longbench_fastdllm_route.py         --training_config "$cfg" --checkpoint "$ckpt" --task "$task"         --output_dir "$lb_out" --data_root data/LongBench/data         --prompt_config data/LongBench/config/dataset2prompt.json         --rank "$rank" --world_size 8 --device cuda:0         --physical_length 16384 --chunk_size 64 --local_window 256 --topk 32         --answer_tokens "$answer" --block_length 32 --threshold 0.9 --bootstrap confidence         > "$lb_out/rank${rank}.log" 2>&1 &
      pids+=($!)
    done
    wait_ranks "${pids[@]}"
    python scripts/prefilling_v2/eval_longbench_fastdllm_route.py       --training_config "$cfg" --task "$task" --output_dir "$lb_out"       --data_root data/LongBench/data --world_size 8       --physical_length 16384 --chunk_size 64 --local_window 256 --topk 32       --answer_tokens "$answer" --block_length 32       --merge --allow_empty_predictions | tee -a "$LOG/${name}_longbench.log"
  done
  echo "MODEL_DONE $name $(date)"
}

run_one_model v2-nqbs-sft-dsw-lastdense-nosink-softkl
run_one_model v2-nqbs-sft-dsw-l19-softkl
run_one_model v2-nqbs-sft-dsw-lastdense-nosink
echo NEW_DISTILL_SUITE_DONE
