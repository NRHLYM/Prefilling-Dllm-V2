#!/bin/bash
# LongAlign answer-span SFT, then RULER, then LongBench.
# Two runs: the current route model, then layers 12-14 as dense attention.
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
DATA=/Data/prefilling-dllm/data/longalign
mkdir -p "$LOG" "$DATA"
SRC=$DATA/long.jsonl
OUT=$DATA/answer_span.jsonl

while pgrep -f 'curl .*longalign/long.jsonl' >/dev/null; do
  echo "waiting for LongAlign download $(date +%H:%M:%S) bytes=$(stat -c %s "$SRC" 2>/dev/null || echo 0)"
  sleep 30
done
if [ ! -s "$SRC" ]; then
  echo "missing $SRC" >&2
  cat "$LOG/longalign_download.log" >&2 || true
  exit 1
fi
python3 - << 'PY'
import json
from pathlib import Path
path = Path("/Data/prefilling-dllm/data/longalign/long.jsonl")
last = ""
with path.open(encoding="utf-8") as handle:
    for line in handle:
        if line.strip():
            last = line
json.loads(last)
print(f"source_bytes={path.stat().st_size}")
PY

python3 scripts/prefilling_v2/prepare_longalign_answer_span.py \
  --source "$SRC" \
  --output "$OUT" \
  --longbench /Data/prefilling-dllm/train/data/LongBench/data \
  --model /Data/prefilling-dllm/models/Dream-v0-Base-7B \
  | tee "$LOG/longalign_prepare.log"

python3 - << 'PY'
import json
from pathlib import Path
rows = [
    line for line in Path("/Data/prefilling-dllm/data/longalign/answer_span.jsonl").read_text().split("\n")
    if line.strip()
]
hold = min(128, max(1, len(rows) // 20))
steps = max(1, -(-(len(rows) - hold) // 8))
for name in ("v2-longalign-sft.json", "v2-longalign-sft-dense3.json"):
    path = Path("configs") / name
    cfg = json.loads(path.read_text())
    cfg["max_steps"] = steps
    path.write_text(json.dumps(cfg, indent=2) + "\n")
Path("/Data/prefilling-dllm/train/logs/longalign_steps.txt").write_text(str(steps) + "\n")
print(f"samples={len(rows)} holdout={hold} steps={steps}")
PY
STEPS=$(cat "$LOG/longalign_steps.txt")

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
    if b"gpu_hold.py" not in raw:
        continue
    os.kill(int(entry.name), signal.SIGTERM)
    print("killed hold", entry.name)
PY
sleep 5

train_one() {
  local cfg=$1
  local log=$2
  echo "TRAIN $cfg" | tee "$log"
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m prefilling_v2.train_fulltext --config "$cfg" \
    >> "$log" 2>&1
}

train_one configs/v2-longalign-sft.json "$LOG/longalign_sft_route.log"
train_one configs/v2-longalign-sft-dense3.json "$LOG/longalign_sft_dense3.log"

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
  local name=$1
  local cfg=$2
  local ckpt=$3
  local out=outputs/${name}/ruler
  mkdir -p "$out"
  for task in ruler_sn ruler_mkmq ruler_vt; do
    for length in 16384 32768 65536; do
      echo "RULER $name $task $length"
      local pids=()
      for rank in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$rank python scripts/from_dense16k/eval_ruler.py \
          --mode eval \
          --training_config "$cfg" \
          --checkpoint "$ckpt" \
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
        | tee -a "$LOG/${name}_ruler.log"
    done
  done
  python scripts/from_dense16k/eval_ruler.py \
    --mode summary \
    --output_dir "$out" \
    --lengths 16384 32768 65536 \
    --tasks ruler_sn ruler_mkmq ruler_vt \
    | tee -a "$LOG/${name}_ruler.log"
}

eval_longbench() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  local root=outputs/${name}/longbench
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
  done
}

ROUTE_CKPT=outputs/v2-longalign-sft/step-${STEPS}
DENSE_CKPT=outputs/v2-longalign-sft-dense3/step-${STEPS}
test -f "$ROUTE_CKPT/trainable_state.pt"
test -f "$DENSE_CKPT/trainable_state.pt"
eval_ruler v2-longalign-sft configs/v2-longalign-sft.json "$ROUTE_CKPT"
eval_ruler v2-longalign-sft-dense3 configs/v2-longalign-sft-dense3.json "$DENSE_CKPT"
eval_longbench v2-longalign-sft configs/v2-longalign-sft.json "$ROUTE_CKPT"
eval_longbench v2-longalign-sft-dense3 configs/v2-longalign-sft-dense3.json "$DENSE_CKPT"
echo LONGALIGN_SFT_DONE
