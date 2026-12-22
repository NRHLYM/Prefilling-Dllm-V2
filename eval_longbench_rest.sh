#!/bin/bash
# Resume LongBench from gov_report. Completed examples are skipped.
set -u
cd /Data/prefilling-dllm/train
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:${PATH}"
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_80"}'
export PYTHONPATH=/Data/prefilling-dllm/train
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1
LOGDIR=logs/eval-step5000
mkdir -p "$LOGDIR"
echo "LB_RESUME $(date -Is)"

pip3 install --disable-pip-version-check rouge >>"$LOGDIR/rouge-pip.log" 2>&1 || {
  echo "PIP_FAIL"
  tail -n 20 "$LOGDIR/rouge-pip.log"
  exit 1
}
python3 - << 'PY'
import torch
from rouge import Rouge
ver = torch.__version__
print("torch", ver)
if not ver.startswith("2.8.0"):
    raise SystemExit(f"torch changed to {ver}")
Rouge()
print("rouge_ok")
PY

python3 - << 'PY'
import os, signal
for name in os.listdir("/proc"):
    if not name.isdigit():
        continue
    try:
        cmd = open(f"/proc/{name}/cmdline", "rb").read().replace(b"\x00", b" ").decode().strip()
    except OSError:
        continue
    if cmd.endswith("gpu_hold.py"):
        os.kill(int(name), signal.SIGTERM)
        print("killed hold", name, flush=True)
PY

CKPT=outputs/v2-noruler-1b/step-5000
CFG=configs/v2-noruler-1b.json

run8() {
  local name=$1
  shift
  local -a pids=()
  local rank
  for rank in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$rank "$@" --rank "$rank" --world_size 8 --device cuda:0 \
      >"$LOGDIR/${name}.r${rank}.log" 2>&1 &
    pids+=($!)
  done
  local fail=0 pid
  for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
  done
  if [[ $fail -ne 0 ]]; then
    echo "FAIL $name"
    return 1
  fi
  echo "OK $name"
}

declare -A ANSWERS=(
  [gov_report]=512
  [qmsum]=512
  [multi_news]=512
  [samsum]=128
  [trec]=64
  [triviaqa]=32
  [passage_count]=32
  [passage_retrieval_en]=32
  [lcc]=64
  [repobench-p]=64
)
for task in gov_report qmsum multi_news samsum trec triviaqa passage_count passage_retrieval_en lcc repobench-p; do
  echo "LONGBENCH_EVAL $task $(date -Is)"
  run8 "lb-${task}" python3 scripts/prefilling_v2/eval_longbench_fastdllm_route.py \
    --training_config "$CFG" \
    --checkpoint "$CKPT" \
    --task "$task" \
    --data_root data/LongBench/data \
    --prompt_config data/LongBench/config/dataset2prompt.json \
    --output_dir "outputs/v2-noruler-1b/longbench/${task}" \
    --physical_length 16384 \
    --chunk_size 64 \
    --local_window 256 \
    --topk 32 \
    --answer_tokens "${ANSWERS[$task]}" \
    --block_length 32 --threshold 0.9 --bootstrap confidence || exit 1
  python3 scripts/prefilling_v2/eval_longbench_fastdllm_route.py --merge \
    --task "$task" \
    --data_root data/LongBench/data \
    --output_dir "outputs/v2-noruler-1b/longbench/${task}" \
    --physical_length 16384 --chunk_size 64 --local_window 256 --topk 32 \
    --answer_tokens "${ANSWERS[$task]}" \
    >"$LOGDIR/lb-${task}.merge.json"
  echo "LONGBENCH_SCORE $task $(cat "$LOGDIR/lb-${task}.merge.json")"
done
echo "LB_DONE $(date -Is)"
