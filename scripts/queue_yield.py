"""Yield watchdog for the 24/7 queue (D-039; since 2026-12-02).

The queue runs around the clock but gives way to the Studio's interactive LLM services
(TurboBlade gateway/bridge, WEM demo and anything else on Ollama). The GPU has no process
priorities on macOS, so instead of `nice` the running `et` job pauses:

* soft yield: while Ollama serves a request (a client connection to 127.0.0.1:11434 is open
  and an `ollama runner` uses CPU; idle runners show CPU noise, so both are required),
  the pause file of src/entropytrail/pause.py exists: the running `et` job waits at its
  next safe point (after the current token, unit or eval batch) with the GPU idle; IDLE_S
  seconds after Ollama falls quiet the file is removed and the job continues where it
  stopped. Outputs do not change; the pause is not counted in tokens_per_s. (SIGSTOP is
  not safe for MLX: the GPU then times out waiting for the frozen process, 2026-12-02.)
* hard yield: while a large model needs the memory (an MLX server: mlx-serve, paged-moe,
  mlx_lm.server; or an Ollama model >= BIG_GB), the queue is stopped completely with
  `queue-window.sh stop` (frees the ~20 GB of the 9B model) and restarted with
  `queue-window.sh start --force` after HARD_CLEAR_S seconds without such a model.
* manual pause: while ~/.config/entropytrail/queue-paused exists (`queue-window.sh pause`),
  the watchdog does nothing except never leaving the pause file behind.

Run by the LaunchAgent de.entropytrail.queue-yield (KeepAlive). Log lines start with `yield:`.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from entropytrail.pause import PAUSE_FILE  # noqa: E402  (stdlib-only module)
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


_tags: dict[str, float] = {}
_tags_at = -1e9


def model_sizes(now: float) -> dict[str, float]:
    """Model sizes in bytes from /api/tags (cached 5 min). Not /api/ps: that makes Ollama
    query every runner's status, which costs runner CPU and would read as "generating"."""
    global _tags, _tags_at
    if now - _tags_at > 300:
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
                _tags = {m["name"]: float(m.get("size", 0)) for m in json.load(r).get("models", [])}
            _tags_at = now
        except Exception:
            pass
    return _tags


def ollama_big(runner_cmds: list[str], now: float) -> bool:
    """A loaded Ollama model (= running runner) whose weights are >= BIG_GB."""
    sizes = model_sizes(now)
    for c in runner_cmds:
        m = re.search(r"--model (\S+)", c)
        if m:
            name = m.group(1)
            size = sizes.get(name, sizes.get(name + ":latest", 0.0))
            if size >= BIG_GB * 1e9:
                return True
    return False


def ollama_connections() -> int:
    """Open client connections to the Ollama server (an active request, streamed or not).
    lsof sees the server sockets of the user-owned ollama process (checked 2026-12-02)."""
    out = subprocess.run(["lsof", "-nP", "-iTCP:11434", "-sTCP:ESTABLISHED", "-Fcn"],
                         capture_output=True, text=True).stdout
    cmd, n = "", 0
    for line in out.splitlines():
        if line.startswith("c"):
            cmd = line[1:]
        elif line.startswith("n") and cmd == "ollama" and line.split("->")[0].endswith(":11434"):
            n += 1
    return n


def queue_loaded() -> bool:
    return subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/de.entropytrail.queue"],
                          capture_output=True).returncode == 0


def set_pause(on: bool) -> None:
    if on:
        PAUSE_FILE.parent.mkdir(parents=True, exist_ok=True)
        PAUSE_FILE.touch()
    else:
        PAUSE_FILE.unlink(missing_ok=True)


class Watchdog:
    def __init__(self) -> None:
        self.last_cpu: dict[int, float] = {}
        self.last_busy = 0.0
        self.paused = False
        self.hard_stopped = False
        self.restart_after = False
        self.last_hard = 0.0

    def step(self, now: float) -> None:
        procs = processes()
        et = [p for p, _, c in procs if ET_JOB.search(c)]
        runners = {p: t for p, t, c in procs if "ollama runner" in c}
        busy = (any(t - self.last_cpu.get(p, t) >= BUSY_CPU_S for p, t in runners.items())
                and ollama_connections() > 0)
        self.last_cpu = runners
        if busy:
            self.last_busy = now

        if FLAG.exists():
            self.resume("manual pause flag set")
            return

        runner_cmds = [c for _, _, c in procs if "ollama runner" in c]
        hard = bool(any(MLX_SERVERS.search(c) for _, _, c in procs)) or ollama_big(runner_cmds, now)
        if hard:
            self.last_hard = now
            if not self.hard_stopped and (queue_loaded() or et):
                # restart later only if a job was actually running (a finished queue stays finished)
                self.restart_after = bool(et)
                self.resume(None)
                subprocess.run(["/bin/zsh", str(WINDOW), "stop"], capture_output=True)
                self.hard_stopped = True
                log("large model needs the memory -> queue stopped")
            return
        if self.hard_stopped and now - self.last_hard >= HARD_CLEAR_S:
            self.hard_stopped = False
            if self.restart_after:
                subprocess.run(["/bin/zsh", str(WINDOW), "start", "--force"], capture_output=True)
                log("large model gone -> queue restarted")
            else:
                log("large model gone -> queue was idle, not restarted")
            return

        if busy and not self.paused:
            set_pause(True)
            self.paused = True
            log("Ollama busy -> job pauses at its next token")
        elif self.paused and not busy and now - self.last_busy >= IDLE_S:
            self.resume(f"Ollama idle {int(IDLE_S)} s")

    def resume(self, reason: str | None) -> None:
        if self.paused or PAUSE_FILE.exists():
            set_pause(False)
            if reason and self.paused:
                log(f"{reason} -> job continues")
            self.paused = False


def main() -> None:
    dog = Watchdog()
    # never leave a pause behind from an earlier watchdog that died
    set_pause(False)

    def bye(*_):
        dog.resume("watchdog exiting")
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    log("watchdog started")
    while True:
        try:
            dog.step(time.monotonic())
        except Exception as e:  # keep running; never leave a pause behind on errors
            dog.resume(f"error {type(e).__name__}: {e}")
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
