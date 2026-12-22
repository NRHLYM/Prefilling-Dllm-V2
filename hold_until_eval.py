"""Keep GPUs occupied until scoring starts, then get out of the way."""

import os
import signal
import time

ROOT = "/Data/prefilling-dllm/train"
PAUSE = os.path.join(ROOT, "hold.pause")


def processes():
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            command = open(f"/proc/{name}/cmdline", "rb").read().replace(b"\x00", b" ").decode()
        except OSError:
            continue
        found.append((int(name), command))
    return found


def main() -> None:
    print("hold_until_eval", os.getpid(), flush=True)
    while True:
        rows = processes()
        script_alive = any("eval_step5000.sh" in command for _, command in rows)
        scoring = any(
            ("eval_ruler.py" in command and "--mode eval" in command)
            or "eval_longbench_fastdllm_route.py" in command
            for _, command in rows
        )
        if not script_alive and not scoring:
            try:
                os.remove(PAUSE)
            except FileNotFoundError:
                pass
            print("eval script gone", flush=True)
            return
        if scoring:
            open(PAUSE, "a").close()
            os.utime(PAUSE, None)
            for pid, command in rows:
                if command.strip().endswith("gpu_hold.py"):
                    try:
                        os.kill(pid, signal.SIGTERM)
                        print("killed hold", pid, flush=True)
                    except ProcessLookupError:
                        pass
        else:
            try:
                os.remove(PAUSE)
            except FileNotFoundError:
                pass
        time.sleep(1)


if __name__ == "__main__":
    main()
