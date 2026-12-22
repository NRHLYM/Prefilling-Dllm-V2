#!/bin/bash
# Dense-sandwich (route layers 3,7,...,27 sparse, the other 21 dense) answer-span
# SFT on NQ + BookSum, each followed by RULER:
#   1. plain SFT
#   2. SFT + layer-27 -> earlier route layers chunk-selection distillation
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
DATA=/Data/prefilling-dllm/data/ldc
OUT=$DATA/nq_booksum_answer_span.jsonl
NQ=("$DATA/8k_16k_natural_questions_10_200_docs.jsonl.zst" "$DATA/16k_32k_natural_questions_10_200_docs.jsonl.zst")
BS=("$DATA/8k_16k_booksum.jsonl.zst" "$DATA/lt_8k_booksum.jsonl.zst")
while [ ! -f "$DATA/UPLOAD_DONE" ]; do
  echo "waiting for upload $(date +%H:%M:%S)"
  sleep 60
done
( while true; do touch /Data/prefilling-dllm/train/hold.pause; sleep 60; done ) &
PAUSE_LOOP=$!
trap 'kill "$PAUSE_LOOP" 2>/dev/null || true' EXIT

if [ ! -s "$OUT" ]; then
  python3 scripts/prefilling_v2/prepare_nq_booksum_answer_span.py \
    --nq "${NQ[@]}" --booksum "${BS[@]}" \
    --longbench data/LongBench/data --model /Data/prefilling-dllm/models/Dream-v0-Base-7B \
    --output "$OUT" --positions-only | tee "$LOG/nqbs_positions.json"
  SHUFFLE=$(python3 -c "
import json
d = json.load(open('$LOG/nqbs_positions.json'))
print('--shuffle-passages' if d['gold_rel_pos_deciles'][-1] > 0.15 else '')")
  echo "passage order flag: '${SHUFFLE}'"
  python3 scripts/prefilling_v2/prepare_nq_booksum_answer_span.py \
    --nq "${NQ[@]}" --booksum "${BS[@]}" \
    --longbench data/LongBench/data --model /Data/prefilling-dllm/models/Dream-v0-Base-7B \
    --output "$OUT.tmp" --nq-count 30000 --booksum-count 3000 $SHUFFLE \
    2>&1 | grep -v -i warn | tee "$LOG/nqbs_prepare.log"
  mv "$OUT.tmp" "$OUT"
fi

python3 - << 'PY'
import json
from pathlib import Path
rows = [
    line for line in Path("/Data/prefilling-dllm/data/ldc/nq_booksum_answer_span.jsonl").read_text().split("\n")
    if line.strip()
]
hold = min(128, max(1, len(rows) // 20))
steps = max(1, -(-(len(rows) - hold) // 8))
for name in ("v2-nqbs-sft-dsw.json", "v2-nqbs-sft-dsw-xlayer.json"):
    path = Path("configs") / name
    cfg = json.loads(path.read_text())
    cfg["max_steps"] = steps
    path.write_text(json.dumps(cfg, indent=2) + "\n")
Path("/Data/prefilling-dllm/train/logs/nqbs_steps.txt").write_text(str(steps) + "\n")
print(f"samples={len(rows)} holdout={hold} steps={steps}")
PY
STEPS=$(cat "$LOG/nqbs_steps.txt")

kill_holds() {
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
    if b"gpu_hold.py" in raw and b"python" in raw.split(b"\0")[0]:
        os.kill(int(entry.name), signal.SIGTERM)
        print("killed hold", entry.name)
PY
  sleep 5
}

train_one() {
  local cfg=$1
  local log=$2
  local ckpt=$3
  if [ -f "$ckpt/trainable_state.pt" ]; then
    echo "skip train $cfg"
    return 0
  fi
  kill_holds
  echo "TRAIN $cfg $(date)" | tee -a "$log"
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m prefilling_v2.train_fulltext --config "$cfg" \
    >> "$log" 2>&1
  echo "TRAIN_END $cfg $(date)" | tee -a "$log"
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
        echo "skip RULER $name $task $length"
        continue
      fi
      echo "RULER $name $task $length $(date)"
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

A_CKPT=outputs/v2-nqbs-sft-dsw/step-${STEPS}
B_CKPT=outputs/v2-nqbs-sft-dsw-xlayer/step-${STEPS}
train_one configs/v2-nqbs-sft-dsw.json "$LOG/nqbs_sft_dsw.log" "$A_CKPT"
test -f "$A_CKPT/trainable_state.pt"
eval_ruler v2-nqbs-sft-dsw configs/v2-nqbs-sft-dsw.json "$A_CKPT"
train_one configs/v2-nqbs-sft-dsw-xlayer.json "$LOG/nqbs_sft_dsw_xlayer.log" "$B_CKPT"
test -f "$B_CKPT/trainable_state.pt"
eval_ruler v2-nqbs-sft-dsw-xlayer configs/v2-nqbs-sft-dsw-xlayer.json "$B_CKPT"
echo NQBS_SFT_DONE
