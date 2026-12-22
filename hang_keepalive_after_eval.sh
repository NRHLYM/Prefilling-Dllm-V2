#!/bin/bash
# After LongBench scoring exits, occupy every idle GPU again.
set -u
ROOT=/Data/prefilling-dllm/train
LOG=$ROOT/logs/hang_keepalive.log
exec >>"$LOG" 2>&1
echo "WAIT_EVAL $(date -Is)"
while ps -eo cmd | grep -q "[e]val_longbench_rest.sh" || ps -eo cmd | grep -q "[e]val_longbench_fastdllm_route.py"; do
  sleep 20
done
echo "EVAL_GONE $(date -Is)"
if [[ -f $ROOT/logs/hold_pause_refresh.pid ]]; then
  kill "$(cat "$ROOT/logs/hold_pause_refresh.pid")" 2>/dev/null || true
fi
rm -f "$ROOT/hold.pause"
if ! ps -eo cmd | grep -q "[g]pu_watch.py"; then
  echo "RESTART_WATCH $(date -Is)"
  setsid python3 "$ROOT/gpu_watch.py" </dev/null >>"$ROOT/logs/gpu_watch.log" 2>&1 &
fi
sleep 25
holds=$(ps -eo cmd | grep -c "[g]pu_hold.py" || true)
echo "HOLDS $holds $(date -Is)"
if [[ "$holds" -lt 8 ]]; then
  echo "START_HOLDS $(date -Is)"
  python3 - << 'PY'
import os, subprocess
root = "/Data/prefilling-dllm/train"
running = set()
for name in os.listdir("/proc"):
    if not name.isdigit():
        continue
    try:
        env = open(f"/proc/{name}/environ", "rb").read().split(b"\x00")
        cmd = open(f"/proc/{name}/cmdline", "rb").read().replace(b"\x00", b" ").decode()
    except OSError:
        continue
    if cmd.strip().endswith("gpu_hold.py"):
        for item in env:
            if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                running.add(item.split(b"=", 1)[1].decode())
for gpu in range(8):
    if str(gpu) in running:
        continue
    subprocess.Popen(
        ["python3", f"{root}/gpu_hold.py"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
        stdout=open(f"{root}/logs/gpu_hold.{gpu}.log", "a"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print("started", gpu, flush=True)
PY
  sleep 5
  holds=$(ps -eo cmd | grep -c "[g]pu_hold.py" || true)
  echo "HOLDS_AFTER $holds $(date -Is)"
fi
echo "KEEPALIVE_ON $(date -Is)"
