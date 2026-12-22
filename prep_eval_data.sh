#!/bin/bash
set -u
ROOT=/Data/prefilling-dllm/train
LOG=$ROOT/logs/prep_eval_data.log
mkdir -p "$ROOT/logs" "$ROOT/data/LongBench/config" "$ROOT/third_party"
exec >>"$LOG" 2>&1
echo "PREP_START $(date -Is)"

if [[ ! -f $ROOT/data/LongBench/data/narrativeqa.jsonl ]]; then
  echo "DOWNLOAD_ZIP $(date -Is)"
  curl -L --retry 3 --retry-delay 5 -o /tmp/longbench-data.zip \
    "https://hf-mirror.com/datasets/zai-org/LongBench/resolve/main/data.zip" || exit 1
  rm -rf /tmp/longbench-unzip
  mkdir -p /tmp/longbench-unzip
  unzip -q /tmp/longbench-data.zip -d /tmp/longbench-unzip
  echo "ZIP_TOP $(find /tmp/longbench-unzip -maxdepth 2 -type d | head)"
  src=$(find /tmp/longbench-unzip -name narrativeqa.jsonl -printf '%h\n' | head -n 1)
  if [[ -z "$src" ]]; then
    echo "ZIP_LAYOUT_UNKNOWN"
    find /tmp/longbench-unzip -maxdepth 3 | head -n 40
    exit 1
  fi
  mkdir -p "$ROOT/data/LongBench/data"
  cp -a "$src"/. "$ROOT/data/LongBench/data/"
  echo "ZIP_DONE $(ls "$ROOT/data/LongBench/data" | wc -l) files"
fi

if [[ ! -f $ROOT/data/LongBench/config/dataset2prompt.json ]]; then
  echo "DOWNLOAD_PROMPTS $(date -Is)"
  curl -fsSL -o "$ROOT/data/LongBench/config/dataset2prompt.json" \
    "https://raw.githubusercontent.com/THUDM/LongBench/main/config/dataset2prompt.json" \
    || curl -fsSL -o "$ROOT/data/LongBench/config/dataset2prompt.json" \
    "https://cdn.jsdelivr.net/gh/THUDM/LongBench@main/config/dataset2prompt.json" \
    || exit 1
fi

if [[ ! -f $ROOT/third_party/RULER/scripts/data/prepare.py ]]; then
  echo "CLONE_RULER $(date -Is)"
  git -c http.version=HTTP/1.1 clone --depth 1 https://github.com/NVIDIA/RULER.git "$ROOT/third_party/RULER" \
    || git -c http.version=HTTP/1.1 clone --depth 1 https://ghproxy.com/https://github.com/NVIDIA/RULER.git "$ROOT/third_party/RULER" \
    || exit 1
fi
echo "PREP_DONE $(date -Is)"
ls "$ROOT/data/LongBench/data" | head
python3 -c "import json; d=json.load(open('$ROOT/data/LongBench/config/dataset2prompt.json')); print('prompts', len(d))"
