"""Yield watchdog for the 24/7 queue (D-039; since 2026-12-02).

The queue runs around the clock but gives way to the Studio's interactive LLM services
(TurboBlade gateway/bridge, WEM demo and anything else on Ollama). The GPU has no process
priorities on macOS, so instead of `nice` the running `et` job is frozen:

* soft yield: while an `ollama runner` uses CPU (= is generating; idle runners use ~0),
  the `et run-window|eval|rescore` process gets SIGSTOP; after IDLE_S seconds without
  Ollama activity it gets SIGCONT and continues exactly where it stopped (seeds are fixed,
  so outputs do not change; only tokens_per_s in meta.json includes the pause).
* hard yield: while a large model needs the memory (an MLX server: mlx-serve, paged-moe,
  mlx_lm.server; or an Ollama model >= BIG_GB), the queue is stopped completely with
  `queue-window.sh stop` (frees the ~20 GB of the 9B model) and restarted with
  `queue-window.sh start --force` after HARD_CLEAR_S seconds without such a model.
* manual pause: while ~/.config/entropytrail/queue-paused exists (`queue-window.sh pause`),
  the watchdog does nothing except never leaving a job frozen.

Run by the LaunchAgent de.entropytrail.queue-yield (KeepAlive). Log lines start with `yield:`.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOW = ROOT / "scripts" / "queue-window.sh"
FLAG = Path.home() / ".config" / "entropytrail" / "queue-paused"
LOG = Path.home() / "Library" / "Logs" / "entropytrail-queue.log"
POLL_S = 1.0
BUSY_CPU_S = 0.03        # Ollama runner CPU seconds per poll that count as "generating"
IDLE_S = 60.0            # Ollama quiet this long -> continue the job
BIG_GB = 60.0            # an Ollama model at least this large needs the memory
HARD_CLEAR_S = 300.0     # no large model this long -> restart the queue
MLX_SERVERS = re.compile(r"mlx-serve|paged-moe|paged_moe|mlx_lm[. ]server")
ET_JOB = re.compile(r"/et (run-window|eval|rescore)\b")


def log(msg: str) -> None:
    with LOG.open("a") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} yield: {msg}\n")


def processes() -> list[tuple[int, float, str]]:
    out = subprocess.run(["ps", "-Ao", "pid=,time=,command="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, t, cmd = parts
        rows.append((int(pid), cpu_seconds(t), cmd))
    return rows


def cpu_seconds(t: str) -> float:
    # ps time: [[dd-]hh:]mm:ss.cc
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    secs = 0.0
    for part in t.split(":"):
        secs = secs * 60 + float(part)
    return days * 86400 + secs


def ollama_big() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=2) as r:
            models = json.load(r).get("models", [])
    except Exception:
        return False
    return any(m.get("size", 0) >= BIG_GB * 1e9 for m in models)


def queue_loaded() -> bool:
    return subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/de.entropytrail.queue"],
                          capture_output=True).returncode == 0


def signal_all(pids: list[int], sig: int) -> None:
    for p in pids:
        try:
            os.kill(p, sig)
        except ProcessLookupError:
            pass


class Watchdog:
    def __init__(self) -> None:
        self.last_cpu: dict[int, float] = {}
        self.last_busy = 0.0
        self.frozen: set[int] = set()
        self.hard_stopped = False
        self.last_hard = 0.0

    def step(self, now: float) -> None:
        procs = processes()
        et = [p for p, _, c in procs if ET_JOB.search(c)]
        runners = {p: t for p, t, c in procs if "ollama runner" in c}
        busy = any(t - self.last_cpu.get(p, t) >= BUSY_CPU_S for p, t in runners.items())
        self.last_cpu = runners
        if busy:
            self.last_busy = now

        if FLAG.exists():
            self.thaw(et, "manual pause flag set")
            return

        hard = bool(any(MLX_SERVERS.search(c) for _, _, c in procs)) or ollama_big()
        if hard:
            self.last_hard = now
            if not self.hard_stopped and (queue_loaded() or et):
                self.thaw(et, None)
                subprocess.run(["/bin/zsh", str(WINDOW), "stop"], capture_output=True)
                self.hard_stopped = True
                log("large model needs the memory -> queue stopped")
            return
        if self.hard_stopped and now - self.last_hard >= HARD_CLEAR_S:
            subprocess.run(["/bin/zsh", str(WINDOW), "start", "--force"], capture_output=True)
            self.hard_stopped = False
            log("large model gone -> queue restarted")
            return

        if busy:
            new = [p for p in et if p not in self.frozen]
            if new:
                signal_all(new, signal.SIGSTOP)
                self.frozen.update(new)
                log(f"Ollama busy -> job frozen (pid {', '.join(map(str, new))})")
        elif self.frozen and now - self.last_busy >= IDLE_S:
            self.thaw(et, f"Ollama idle {int(IDLE_S)} s")
        self.frozen &= set(et)

    def thaw(self, et: list[int], reason: str | None) -> None:
        if self.frozen:
            signal_all(sorted(self.frozen), signal.SIGCONT)
            if reason:
                log(f"{reason} -> job continued (pid {', '.join(map(str, sorted(self.frozen)))})")
            self.frozen.clear()


def main() -> None:
    dog = Watchdog()
    # never leave a job frozen by an earlier watchdog that died
    signal_all([p for p, _, c in processes() if ET_JOB.search(c)], signal.SIGCONT)

    def bye(*_):
        dog.thaw([], "watchdog exiting")
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    log("watchdog started")
    while True:
        try:
            dog.step(time.monotonic())
        except Exception as e:  # keep running; never leave the job frozen on errors
            dog.thaw([], f"error {type(e).__name__}: {e}")
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
