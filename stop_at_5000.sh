#!/bin/bash
# Stop stage 2 once the step-5000 checkpoint is durable, then evaluate.
set -u
ROOT=/Data/prefilling-dllm/train
LOG=$ROOT/logs/stop_at_5000.log
CKPT=$ROOT/outputs/v2-noruler-1b/step-5000/checkpoint_manifest.json
TRAINLOG=$ROOT/logs/v2-noruler-1b.log
mkdir -p "$ROOT/logs"
exec >>"$LOG" 2>&1
echo "STOPPER_START $(date -Is)"

train_alive() {
  ps -eo cmd | grep -q "[t]orch.distributed.run --standalone --nproc_per_node=8 -m prefilling_v2.train_fulltext"
}

while true; do
  if [[ -f "$CKPT" ]] && grep -q "rank=0 step=5010 " "$TRAINLOG"; then
    echo "CHECKPOINT_READY $(date -Is)"
    break
  fi
  if ! train_alive; then
    echo "TRAIN_EXITED_EARLY $(date -Is)"
    if [[ -f "$CKPT" ]]; then
      break
    fi
    echo "NO_CKPT_ABORT"
    exit 1
  fi
  sleep 20
done

touch "$ROOT/hold.pause"
python3 - << 'PY'
import os, signal, time
needles = (
    "torch.distributed.run --standalone --nproc_per_node=8 -m prefilling_v2.train_fulltext",
    "-m prefilling_v2.train_fulltext --config /Data/prefilling-dllm/train/configs/v2-noruler-1b.json",
)
pids = []
for name in os.listdir("/proc"):
    if not name.isdigit():
        continue
    try:
        cmd = open(f"/proc/{name}/cmdline", "rb").read().replace(b"\x00", b" ").decode()
    except OSError:
        continue
    if any(needle in cmd for needle in needles):
        pids.append(int(name))
print("KILL", pids, flush=True)
for pid in pids:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
alive = pids
for _ in range(90):
    alive = [pid for pid in pids if os.path.exists(f"/proc/{pid}")]
    if not alive:
        break
    time.sleep(1)
for pid in alive:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
print("KILL_DONE", alive, flush=True)
PY

# start_stage2.sh removes hold.pause when torchrun returns. Refresh after that.
sleep 5
touch "$ROOT/hold.pause"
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
echo "STOPPED $(date -Is)"
( while true; do touch "$ROOT/hold.pause"; sleep 30; done ) &
echo $! > "$ROOT/logs/hold_pause_refresh.pid"
set +e
bash "$ROOT/eval_step5000.sh"
status=$?
set -e
kill "$(cat "$ROOT/logs/hold_pause_refresh.pid")" 2>/dev/null || true
rm -f "$ROOT/hold.pause"
echo "EVAL_EXIT $status $(date -Is)"
exit $status
