"""Cooperative pause for queue jobs (yield watchdog, scripts/queue_yield.py).

While the pause file exists, a running job waits at its next safe point: between tokens
(after the token's statistics have been evaluated), between rescored units and between
evaluation batches. The GPU is idle meanwhile; the model stays in memory. Freezing the
process with SIGSTOP instead is not safe for MLX: the GPU then waits on a sync event of the
frozen process and macOS aborts the command buffer (kIOGPUCommandBufferCallbackErrorTimeout).
Outputs are unaffected (sampling state lives on the device and does not depend on time).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

PAUSE_FILE = Path(os.environ.get("ET_PAUSE_FILE", "~/.config/entropytrail/yield-pause")).expanduser()


def wait_if_paused(should_stop: Callable[[], bool] | None = None, poll_s: float = 0.5) -> float:
    """Block while the pause file exists; return the seconds spent waiting.

    Returns early when ``should_stop()`` becomes true so a deadline still ends the run."""
    if not PAUSE_FILE.exists():
        return 0.0
    t0 = time.monotonic()
    while PAUSE_FILE.exists():
        if should_stop is not None and should_stop():
            break
        time.sleep(poll_s)
    return time.monotonic() - t0
