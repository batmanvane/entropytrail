# Scheduling on the Mac Studio

## 24/7 queue (since 2026-11-24, D-039)

All generation and evaluation runs through one job queue: the user LaunchAgent
`de.entropytrail.queue` (RunAtLoad, KeepAlive while unfinished) runs
`scripts/queue_runner.py`, which works through `ops/queue.txt` top to bottom (format in the
script's docstring). Jobs repeat until nothing is left, then the next starts; finished units
are never recomputed. A job never starts while another `et run-window` is active, a job with
no new finished unit for 2 h is killed and restarted, and a refused attempt (e.g. dirty git
tree) is retried every 10 min — so keep the tree clean. Append jobs at the end at any time;
the file is re-read before every job. Ollama stays running and idle.

    cp ops/launchd/de.entropytrail.queue.plist ~/Library/LaunchAgents/
    launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/de.entropytrail.queue.plist
    launchctl kickstart gui/$(id -u)/de.entropytrail.queue     # restart after appending jobs to a finished queue
    # pause: launchctl bootout gui/$(id -u)/de.entropytrail.queue  (kills the running job; it is redone)
    tail -f ~/Library/Logs/entropytrail-queue.log

## Yield to the Studio's LLM services (since 2026-12-02)

The queue runs around the clock but gives way to interactive use of the Studio (TurboBlade
gateway/bridge, WEM demo, anything on Ollama). macOS has no GPU priorities, so the LaunchAgent
`de.entropytrail.queue-yield` (KeepAlive) runs `scripts/queue_yield.py`, which polls every second:

- **soft yield:** while an `ollama runner` uses CPU (it is generating), the running `et` job
  gets SIGSTOP; after 60 s without Ollama activity it gets SIGCONT and continues where it
  stopped. Outputs are unchanged (fixed seeds); `tokens_per_s` in meta.json includes pauses.
  The 9B model (~20 GB) stays in memory meanwhile.
- **hard yield:** while a large model needs the memory (an MLX server such as mlx-serve or
  paged-moe, or an Ollama model >= 60 GB), the queue is stopped with `queue-window.sh stop`
  and restarted 5 min after that model is gone.
- **manual pause:** `scripts/queue-window.sh pause` (sets ~/.config/entropytrail/queue-paused,
  the watchdog then leaves the queue off) and `scripts/queue-window.sh resume`.

Log lines start with `yield:` / `window:`. Install:

    cp ops/launchd/de.entropytrail.queue-yield.plist ~/Library/LaunchAgents/
    launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/de.entropytrail.queue-yield.plist

Fallback, night window only (used 2026-12-02 for a few hours): the LaunchAgents
`ops/launchd/de.entropytrail.queue-{start,stop}.plist` call `queue-window.sh start` at 23:00
(skipped outside 23-06 without `--force`) and `stop` at 06:00; unload the yield agent then.

The night daemon and the day agent below are inert while `ET_NIGHT_ENABLED=0` and
`ET_DAY_GRID=0` (no fork plan) in `ops/night.env`. The night daemon can be removed with
`sudo launchctl bootout system/de.entropytrail.night`.

# Night scheduling (Mac Studio, until 2026-11-24)

A root LaunchDaemon `de.entropytrail.night` runs `scripts/night-studio.sh` daily at 23:00.
The script first checks the window (only 23:00-05:59; a missed 23:00 fired by launchd
after wake is skipped) and that `/Volumes/Models` and `/Volumes/Data` are mounted, then
stops the system Ollama daemon (`com.robert.ollama`), runs
`uv run --frozen --offline et run-window ... --until 06:00` as user robert, and restarts
Ollama on every exit path after it was stopped (EXIT trap), including failures. A skipped
night or an unmounted volume exits without touching Ollama.

`et run-window` refuses to run when the repository has uncommitted changes (the night run
does not pass `--allow-dirty`); the reason is in the night log, and no runlog entry is
written in that case. Commit before the window starts.

## Install

    sudo cp /Users/robert/projects/entropytrail/ops/launchd/de.entropytrail.night.plist /Library/LaunchDaemons/
    sudo chown root:wheel /Library/LaunchDaemons/de.entropytrail.night.plist
    sudo launchctl bootstrap system /Library/LaunchDaemons/de.entropytrail.night.plist

## Uninstall / pause the series

    sudo launchctl bootout system/de.entropytrail.night
    sudo rm /Library/LaunchDaemons/de.entropytrail.night.plist   # only for uninstall

`bootout` alone pauses the series (the plist stays; re-enable with `bootstrap`).

## Change the queue

Edit `ops/night.env` (`ET_CONDITION`, `ET_PROMPTS`, `ET_SAMPLES`, optional `ET_PROMPT_IDS`,
space-separated). It is read at every start; no launchd reload needed.

## Check

    tail -n 50 ~/Library/Logs/entropytrail-night.log
    tail -n 20 /Volumes/Data/entropytrail/runlog.jsonl     # adjust if ENTROPYTRAIL_DATA differs
    curl -s 127.0.0.1:11434/api/version                    # Ollama must be back up

Manual start for a test: `sudo launchctl kickstart system/de.entropytrail.night`.
Dry run (no side effects): `ET_DRY_RUN=1 bash scripts/night-studio.sh`.

## Fork queue (WP5)

Set `ET_FORK_PLAN=results/forks/plan-pilot.json` (path relative to the repo) in
`ops/night.env` to run the rollouts of a fork plan instead of the grid; `ET_PROMPT_IDS`
must then be empty. The plan file must be committed (the run refuses a dirty tree).
Progress: `grep '"kind": "forks"' /Volumes/Data/entropytrail/runlog.jsonl | tail`.
Set `ET_FORK_PLAN=` again to return to the grid queue.

## Morning job after fork nights

A user LaunchAgent `de.entropytrail.morning` runs `scripts/morning_forks.py` daily at 06:30
(after the night's 06:00 end and the 06:05 watchdog). While `ET_FORK_PLAN` is set it runs
`et eval --forks` for the plan's prompts, rewrites `results/forks/importance-<plan>.csv`,
appends an automatic entry to `docs/JOURNAL.md` and commits exactly these two files (no
push). It skips if a night run is still active, does not commit if either file had
uncommitted changes, and stops once it has written "fork <plan>: complete". It never
commits other files, so a dirty tree still blocks the night (by design). Log:
`~/Library/Logs/entropytrail-morning.log`. Test without writing: `ET_MORNING_DRY=1 uv run
--group eval --group analysis python scripts/morning_forks.py`.

    cp ops/launchd/de.entropytrail.morning.plist ~/Library/LaunchAgents/
    launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/de.entropytrail.morning.plist
    # remove: launchctl bootout gui/$(id -u)/de.entropytrail.morning

## Day runs (fork plans or a grid queue)

A user LaunchAgent `de.entropytrail.day` runs `scripts/day-studio.sh` daily at 07:15 (after
the 06:30 morning job). While `ET_FORK_PLAN` is set it runs `et run-window --fork-plan …
--until 22:45`; otherwise, with `ET_DAY_GRID=1`, it runs the grid queue of `ops/night.env`
(`--samples`, optional `--prompt-ids`) until 22:45 with Ollama left running but idle (D-018); loading a large Ollama model during
the day competes for memory with the 9B (~23 GB). It skips outside 07:00-21:59, when neither
queue is set, or when another `et run-window` is active, and its own watchdog kills the
run's process tree at 22:50, so it never overlaps the 23:00 night run. Unfinished rollouts
are discarded and redone, as at night. Log: `~/Library/Logs/entropytrail-day.log`.

    cp ops/launchd/de.entropytrail.day.plist ~/Library/LaunchAgents/
    launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/de.entropytrail.day.plist
    launchctl kickstart gui/$(id -u)/de.entropytrail.day      # start now
    # pause: launchctl bootout gui/$(id -u)/de.entropytrail.day

## Watchdog

`--until 06:00` is only checked between tokens. If the run blocks elsewhere (first night:
a macOS privacy prompt for the external volumes), the watchdog terminates it at 06:05
(TERM, KILL after 30 s) and Ollama is restarted. If the log shows a long gap after
"night start", check the Studio screen for a permission dialog; diagnose a hanging
process with `sample <pid>` (main thread in `__open` = blocked file access).
