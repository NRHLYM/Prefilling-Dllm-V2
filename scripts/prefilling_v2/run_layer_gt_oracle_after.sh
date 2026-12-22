#!/bin/bash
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

echo "[$(date)] Waiting for run_lastdense_mean_after.sh to finish..."
while pgrep -f 'run_lastdense_mean_after.sh' >/dev/null 2>&1; do
  sleep 60
done
echo "[$(date)] run_lastdense_mean_after.sh finished. Starting shallow/deep GT-chunk oracle suite..."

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

run_layer_oracle() {
  local name=$1
  local cfg=$2
  local ckpt=$3
  local tag=$4
  local layers=$5
  local task=$6
  local out=outputs/${name}/longbench_oracle_top1_all_${tag}/${task}
  if [ -f "$out/DONE" ]; then
    echo "SKIP $name $tag $task"
    return 0
  fi
  mkdir -p "$out"
  echo "LAYER_GT_ORACLE $name $tag (layers=$layers) $task $(date)"
  local pids=()
  for rank in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$rank python scripts/prefilling_v2/longbench_failure.py       --training_config "$cfg"       --checkpoint "$ckpt"       --data_root data/LongBench/data       --prompt_config data/LongBench/config/dataset2prompt.json       --output_dir "$out"       --task "$task"       --rank "$rank"       --world_size 8       --device cuda:0       --physical_length 16384       --chunk_size 64       --local_window 256       --topk 32       --block_length 32       --threshold 0.9       --oracle_variant oracle_top1_all       --oracle_layers "$layers"       > "$out/rank${rank}.log" 2>&1 &
    pids+=($!)
  done
  wait_ranks "${pids[@]}"
  touch "$out/DONE"
}

kill_holds

for spec in "v2-nqbs-sft-dsw|configs/v2-nqbs-sft-dsw.json|outputs/v2-nqbs-sft-dsw/step-4109"             "v2-nqbs-sft-dsw-xlayer|configs/v2-nqbs-sft-dsw-xlayer.json|outputs/v2-nqbs-sft-dsw-xlayer/step-4109"; do
  IFS='|' read -r name cfg ckpt <<< "$spec"
  for lspec in "shallow|3,7,11" "deep|15,19,23,27"; do
    IFS='|' read -r tag layers <<< "$lspec"
    for task in hotpotqa 2wikimqa musique multifieldqa_en; do
      run_layer_oracle "$name" "$cfg" "$ckpt" "$tag" "$layers" "$task"
    done
  done
done

echo "[$(date)] Summarizing shallow vs deep vs all-7 GT-chunk oracle..."
python3 - << 'PY' | tee -a "$LOG/layer_gt_oracle_summary.log"
import json, glob
from pathlib import Path

models = ["v2-nqbs-sft-dsw", "v2-nqbs-sft-dsw-xlayer"]
tasks = ["hotpotqa", "2wikimqa", "musique", "multifieldqa_en"]
variants = [
    ("shallow", "longbench_oracle_top1_all_shallow"),
    ("deep", "longbench_oracle_top1_all_deep"),
    ("all7", "longbench_oracle_top1_all"),
]
for m in models:
    print(f"=== {m} ===")
    for t in tasks:
        row = [t]
        base_vals = []
        for label, vdir in variants:
            files = sorted(glob.glob(f"outputs/{m}/{vdir}/{t}/{t}-rank-*.jsonl"))
            b_sc, o_sc = [], []
            for fp in files:
                for line in open(fp):
                    d = json.loads(line)
                    if d.get("baseline_score") is not None and d.get("oracle_score") is not None:
                        b_sc.append(float(d["baseline_score"]))
                        o_sc.append(float(d["oracle_score"]))
            if b_sc and not base_vals:
                base_vals = b_sc
            if o_sc:
                row.append(f"{label}={100*sum(o_sc)/len(o_sc):.2f} (n={len(o_sc)})")
            else:
                row.append(f"{label}=NA")
        b_str = f"base={100*sum(base_vals)/len(base_vals):.2f}" if base_vals else "base=NA"
        print(f"  {t:16s} | {b_str:11s} | " + " | ".join(row[1:]))
PY
echo "[$(date)] ALL DONE"
