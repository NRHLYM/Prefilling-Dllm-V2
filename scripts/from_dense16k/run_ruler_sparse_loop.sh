#!/bin/bash
# Three RULER runs of route + LongAlign, looping sparse (route) layers.
set -euo pipefail
cd /Data/prefilling-dllm/train
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_80"}'
export PYTHONPATH=/Data/prefilling-dllm/train
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

PAUSE=/root/tfl-loop/keepalive/hold.pause
( while true; do touch "$PAUSE"; sleep 30; done ) &
PAUSE_LOOP=$!
trap 'kill "$PAUSE_LOOP" 2>/dev/null || true' EXIT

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
    if b"gpu_hold.py" in raw and b"gpu_watch.py" not in raw:
        os.kill(int(entry.name), signal.SIGTERM)
        print("killed hold", entry.name, flush=True)
PY

for _ in $(seq 1 40); do
  max_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'BEGIN{m=0} {if ($1+0>m) m=$1+0} END{print m}')
  echo "gpu max used ${max_used} MiB"
  if [ "$max_used" -lt 2000 ]; then
    break
  fi
  sleep 5
done

CFG=configs/v2-longalign-sft.json
CKPT=outputs/v2-longalign-sft/step-1220
test -f "$CKPT/trainable_state.pt"

sanity() {
  local out=/tmp/ruler-loop-k1
  rm -rf "$out"
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=0 python3 scripts/from_dense16k/eval_ruler_sparse_loop.py \
    --loop all --loop-k 1 --loop-beta 0.0 \
    --mode eval \
    --training_config "$CFG" \
    --checkpoint "$CKPT" \
    --output_dir "$out" \
    --task ruler_sn \
    --max_seq_len 16384 \
    --num_samples 1 \
    --limit 1 \
    --rank 0 \
    --world_size 1 \
    --device cuda:0 \
    --block_length 32 \
    --threshold 0.9 \
    --bootstrap confidence
  python3 - << 'PY'
import json
from pathlib import Path
got = json.loads(Path("/tmp/ruler-loop-k1/len16384/ruler_sn/rank-0.jsonl").read_text().splitlines()[-1])
base = None
root = Path("/Data/prefilling-dllm/train/outputs/v2-longalign-sft/ruler/len16384/ruler_sn")
for shard in root.glob("rank-*.jsonl"):
    for line in shard.read_text().splitlines():
        row = json.loads(line)
        if row.get("index") == 0:
            base = row
if base is None:
    raise SystemExit("baseline index 0 missing")
print("k1", got["prediction"], "base", base["prediction"], flush=True)
if got["prediction"] != base["prediction"]:
    raise SystemExit("K=1 loop does not match the unlooped prediction")
print("k1 matches baseline", flush=True)
PY
}

run_which() {
  local which="$1"
  local out="outputs/v2-longalign-sft/ruler-loop-${which}"
  mkdir -p "$out"
  python3 - "$which" "$out" << 'PY'
import json, sys
which, out = sys.argv[1], sys.argv[2]
json.dump({"loop": which, "k": 3, "beta": 0.5, "checkpoint": "outputs/v2-longalign-sft/step-1220"}, open(out + "/loop_config.json", "w"), indent=2)
PY
  for task in ruler_sn ruler_mkmq ruler_vt; do
    for length in 16384 32768 65536; do
      if [ -f "$out/len${length}/${task}/metrics.json" ]; then
        echo "SKIP $which $task $length"
        continue
      fi
      echo "RULER $which $task $length"
      local pids=()
      for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$rank python3 scripts/from_dense16k/eval_ruler_sparse_loop.py \
          --loop "$which" --loop-k 3 --loop-beta 0.5 \
          --mode eval \
          --training_config "$CFG" \
          --checkpoint "$CKPT" \
          --output_dir "$out" \
          --task "$task" \
          --max_seq_len "$length" \
          --num_samples 100 \
          --rank "$rank" \
          --world_size 4 \
          --device cuda:0 \
          --block_length 32 \
          --threshold 0.9 \
          --bootstrap confidence \
          > "$out/${task}_${length}_r${rank}.log" 2>&1 &
        pids+=($!)
      done
      local fail=0
      for pid in "${pids[@]}"; do
        wait "$pid" || fail=1
      done
      if [ "$fail" != 0 ]; then
        echo "rank failed for $which $task $length" >&2
        exit 1
      fi
      python3 scripts/from_dense16k/eval_ruler_sparse_loop.py \
        --loop "$which" \
        --mode merge \
        --output_dir "$out" \
        --task "$task" \
        --max_seq_len "$length" \
        --num_samples 100 \
        | tee -a "$out/ruler.log"
    done
  done
  python3 scripts/from_dense16k/eval_ruler_sparse_loop.py \
    --loop "$which" \
    --mode summary \
    --output_dir "$out" \
    --lengths 16384 32768 65536 \
    --tasks ruler_sn ruler_mkmq ruler_vt \
    | tee -a "$out/ruler.log"
}

sanity
run_which all
run_which first
run_which last
echo ALL_DONE
