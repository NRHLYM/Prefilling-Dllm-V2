#!/bin/bash
set -euo pipefail
LOG=/Data/prefilling-dllm/train/logs
echo WAIT_DEPS $(date -u +%FT%TZ)
for i in $(seq 1 120); do
  torch_ok=0
  nvcc_ok=0
  grep -q TORCH_DONE "$LOG/reinstall_torch.log" && torch_ok=1 || true
  grep -q NVCC_DONE "$LOG/reinstall_nvcc.log" && nvcc_ok=1 || true
  if [[ $torch_ok -eq 1 && $nvcc_ok -eq 1 ]]; then
    break
  fi
  if [[ $i -eq 120 ]]; then
    echo DEPS_TIMEOUT
    tail -n 30 "$LOG/reinstall_torch.log" || true
    tail -n 30 "$LOG/reinstall_nvcc.log" || true
    exit 1
  fi
  sleep 15
done
echo DEPS_READY $(date -u +%FT%TZ)
ln -sfn /usr/bin/python3 /usr/bin/python
python3 -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple /tmp/flash_attn.whl
python3 -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --no-deps "tilelang==0.1.16"
python3 -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple apache-tvm-ffi torch-c-dlpack-ext cloudpickle ml-dtypes z3-solver
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TILELANG_DEFAULT_TARGET="{\"kind\":\"cuda\",\"arch\":\"sm_80\"}"
export PYTHONPATH=/Data/prefilling-dllm/train
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python3 -c "import torch,flash_attn,tilelang; print(torch.__version__, flash_attn.__version__, tilelang.__version__)"
# free GPU 0 for the probe; other holds stay
python3 - << "PY"
import os, signal
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline","rb").read().replace(b"\x00", b" ").decode()
        env = open(f"/proc/{pid}/environ","rb").read().split(b"\x00")
    except Exception:
        continue
    if cmd.endswith("python3 /Data/prefilling-dllm/train/gpu_hold.py") or "gpu_hold.py" in cmd:
        if b"CUDA_VISIBLE_DEVICES=0" in env:
            print("kill hold", pid)
            os.kill(int(pid), signal.SIGKILL)
PY
cd /Data/prefilling-dllm/train
python3 layer_gt_hit.py
echo PROBE_EXIT $?
# put the GPU 0 hold back
CUDA_VISIBLE_DEVICES=0 setsid python3 /Data/prefilling-dllm/train/gpu_hold.py >/Data/prefilling-dllm/train/logs/hold_0.log 2>&1 &
echo HOLDS_RESTORED
