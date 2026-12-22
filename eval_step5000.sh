#!/bin/bash
# RULER (16k/32k/64k, three families) then LongBench-v1 English tasks.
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
echo "EVAL_START $(date -Is)"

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

echo "torch $(python3 -c 'import torch; print(torch.__version__)')"

# Packages used by RULER synthesis and LongBench code scoring.
# Do not let this resolve a new torch.
pip3 install --disable-pip-version-check nltk wonderwords pyyaml tenacity beautifulsoup4 html2text fuzzywuzzy >/tmp/eval-pip.log 2>&1 || {
  echo "PIP_FAIL"
  tail -n 30 /tmp/eval-pip.log
  exit 1
}
python3 - << 'PY'
import torch
ver = torch.__version__
print("torch_after_pip", ver)
if not ver.startswith("2.8.0"):
    raise SystemExit(f"torch changed to {ver}")
import fuzzywuzzy.fuzz, yaml, nltk, wonderwords
print("imports_ok")
PY

# LongBench files. The zip and prompt config are fetched by prep_eval_data.sh.
for _ in $(seq 1 120); do
  if [[ -f data/LongBench/config/dataset2prompt.json && -f data/LongBench/data/narrativeqa.jsonl && -f data/LongBench/data/gov_report.jsonl ]]; then
    break
  fi
  echo "waiting for LongBench data $(date -Is)"
  sleep 30
done
if [[ ! -f data/LongBench/config/dataset2prompt.json || ! -f data/LongBench/data/narrativeqa.jsonl ]]; then
  echo "LONGBENCH_DATA_MISSING"
  exit 1
fi

CKPT=outputs/v2-noruler-1b/step-5000
CFG=configs/v2-noruler-1b.json
if [[ ! -f $CKPT/checkpoint_manifest.json ]]; then
  echo "CKPT_MISSING $CKPT"
  exit 1
fi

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

echo "RULER_PREPARE $(date -Is)"
# Synthesis uses the network for NLTK data. Model files stay local.
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python3 scripts/from_dense16k/eval_ruler.py --mode prepare \
  --model_path /Data/prefilling-dllm/train/models/Dream-v0-Base-7B \
  --ruler_dir /Data/prefilling-dllm/train/third_party/RULER \
  --data_dir /Data/prefilling-dllm/data/ruler-probes \
  --lengths 16384 32768 65536 \
  --tasks ruler_sn ruler_mkmq ruler_vt \
  --num_samples 100 \
  >"$LOGDIR/ruler-prepare.log" 2>&1 || {
    echo "RULER_PREPARE_FAIL"
    tail -n 40 "$LOGDIR/ruler-prepare.log"
    exit 1
  }
python3 - << 'PY'
import torch
ver = torch.__version__
print("torch_after_prepare", ver)
if not ver.startswith("2.8.0"):
    raise SystemExit(f"torch changed to {ver}")
PY

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for length in 16384 32768 65536; do
  for task in ruler_sn ruler_mkmq ruler_vt; do
    echo "RULER_EVAL $task $length $(date -Is)"
    run8 "ruler-${task}-${length}" python3 scripts/from_dense16k/eval_ruler.py --mode eval \
      --training_config "$CFG" \
      --checkpoint "$CKPT" \
      --output_dir outputs/v2-noruler-1b/ruler \
      --data_dir /Data/prefilling-dllm/data/ruler-probes \
      --task "$task" \
      --max_seq_len "$length" \
      --block_length 32 --threshold 0.9 --bootstrap confidence || exit 1
    python3 scripts/from_dense16k/eval_ruler.py --mode merge \
      --output_dir outputs/v2-noruler-1b/ruler \
      --data_dir /Data/prefilling-dllm/data/ruler-probes \
      --task "$task" --max_seq_len "$length" \
      >"$LOGDIR/ruler-${task}-${length}.merge.json"
    echo "RULER_SCORE $task $length $(cat "$LOGDIR/ruler-${task}-${length}.merge.json")"
  done
done

declare -A ANSWERS=(
  [narrativeqa]=128
  [qasper]=128
  [multifieldqa_en]=64
  [hotpotqa]=32
  [2wikimqa]=32
  [musique]=32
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
for task in narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa musique gov_report qmsum multi_news samsum trec triviaqa passage_count passage_retrieval_en lcc repobench-p; do
  if [[ ! -f data/LongBench/data/${task}.jsonl ]]; then
    echo "MISSING_TASK $task"
    exit 1
  fi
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
echo "EVAL_DONE $(date -Is)"
