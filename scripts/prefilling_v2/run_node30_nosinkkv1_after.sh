#!/bin/bash
set -euo pipefail
cd /Data/prefilling-dllm/train
export CUDA_HOME=/Data/prefilling-dllm/node30_cuda128
export LD_LIBRARY_PATH=/Data/prefilling-dllm/node30_cuda128/lib64:/Data/prefilling-dllm/node30_pylibs/z3/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/Data/prefilling-dllm/node30_pylibs:/Data/prefilling-dllm/train
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_80"}'
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

LOG=/Data/prefilling-dllm/train/logs

echo "[$(date)] Waiting for run_node30_exp1_exp2.sh to finish..."
while pgrep -f 'run_node30_exp1_exp2.sh' >/dev/null 2>&1; do
  sleep 60
done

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

NAME=v2-nqbs-sft-dsw-softkl-t1-nosinkkv1
CFG=configs/v2-nqbs-sft-dsw-softkl-t1-nosinkkv1.json
CKPT=outputs/${NAME}/step-4109

if [ ! -f "$CKPT/trainable_state.pt" ]; then
  echo "[$(date)] TRAIN $NAME"
  python3 -m torch.distributed.run --standalone --nproc_per_node=8     -m prefilling_v2.train_fulltext --config "$CFG"     >> "$LOG/${NAME}_train.log" 2>&1
  echo "[$(date)] TRAIN_END $NAME"
fi

OUT=outputs/${NAME}/ruler
mkdir -p "$OUT"
for task in ruler_sn ruler_mkmq ruler_vt; do
  for length in 16384 32768 65536; do
    if [ -s "$OUT/len${length}/${task}/metrics.json" ]; then
      continue
    fi
    echo "[$(date)] RULER $NAME $task $length"
    pids=()
    for rank in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$rank python3 scripts/from_dense16k/eval_ruler.py         --mode eval --training_config "$CFG" --checkpoint "$CKPT"         --output_dir "$OUT" --task "$task" --max_seq_len "$length"         --num_samples 100 --rank "$rank" --world_size 8 --device cuda:0         --block_length 32 --threshold 0.9 --bootstrap confidence         > "$OUT/${task}_${length}_r${rank}.log" 2>&1 &
      pids+=($!)
    done
    wait_ranks "${pids[@]}"
    python3 scripts/from_dense16k/eval_ruler.py       --mode merge --output_dir "$OUT" --task "$task"       --max_seq_len "$length" --world_size 8 | tee -a "$LOG/${NAME}_ruler.log"
  done
done
python3 scripts/from_dense16k/eval_ruler.py   --mode summary --output_dir "$OUT" --lengths 16384 32768 65536   --tasks ruler_sn ruler_mkmq ruler_vt | tee -a "$LOG/${NAME}_ruler.log"

tasks_spec=(
  "narrativeqa:128" "qasper:128" "multifieldqa_en:64"
  "hotpotqa:32" "2wikimqa:32" "musique:32"
  "gov_report:512" "qmsum:512" "multi_news:512"
  "trec:64" "triviaqa:32" "samsum:128"
  "passage_count:32" "passage_retrieval_en:32" "lcc:64" "repobench-p:64"
)
for spec in "${tasks_spec[@]}"; do
  task=${spec%%:*}
  ans=${spec##*:}
  lb_out=outputs/${NAME}/longbench/$task
  if [ -f "$lb_out/metrics.json" ]; then
    continue
  fi
  mkdir -p "$lb_out"
  echo "[$(date)] LB $NAME $task"
  pids=()
  for rank in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$rank python3 scripts/prefilling_v2/eval_longbench_fastdllm_route.py       --training_config "$CFG" --checkpoint "$CKPT" --task "$task"       --output_dir "$lb_out" --data_root data/LongBench/data       --prompt_config data/LongBench/config/dataset2prompt.json       --rank "$rank" --world_size 8 --device cuda:0       --physical_length 16384 --chunk_size 64 --local_window 256 --topk 32       --answer_tokens "$ans" --block_length 32 --threshold 0.9 --bootstrap confidence       > "$lb_out/rank${rank}.log" 2>&1 &
    pids+=($!)
  done
  wait_ranks "${pids[@]}"
  python3 scripts/prefilling_v2/eval_longbench_fastdllm_route.py     --training_config "$CFG" --task "$task" --output_dir "$lb_out"     --data_root data/LongBench/data --world_size 8     --physical_length 16384 --chunk_size 64 --local_window 256 --topk 32     --answer_tokens "$ans" --block_length 32 --merge --allow_empty_predictions     | tee -a "$LOG/${NAME}_longbench.log"
done
echo "[$(date)] NODE30 NOSINKKV1 ALL DONE"
