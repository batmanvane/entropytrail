#!/bin/zsh
# Control of the queue agent de.entropytrail.queue (D-039).
#   queue-window.sh start [--force]  enable + load the queue; without --force only inside
#                                    23:00-05:59 (night-window mode, see ops/README.md)
#   queue-window.sh stop             disable + unload the queue and stop a running et job
#                                    (SIGCONT first, then SIGINT; its unfinished rollout or
#                                    unit is redone later); frees the model's memory
#   queue-window.sh pause            manual pause: set the flag that keeps the yield
#                                    watchdog (scripts/queue_yield.py) from restarting, then stop
#   queue-window.sh resume           remove the flag and start --force
set -u
U=gui/$(id -u)
SVC=$U/de.entropytrail.queue
PLIST=$HOME/Library/LaunchAgents/de.entropytrail.queue.plist
FLAG=$HOME/.config/entropytrail/queue-paused
JOBS="/et (run-window|eval|rescore)"
log() { print "$(date '+%Y-%m-%dT%H:%M:%S') window: $*" >> $HOME/Library/Logs/entropytrail-queue.log }
start() {
  launchctl enable $SVC
  launchctl print $SVC >/dev/null 2>&1 || launchctl bootstrap $U $PLIST
  log "queue started${1:+ ($1)}"
}
stop() {
  launchctl disable $SVC
  launchctl bootout $SVC 2>/dev/null
  pkill -CONT -f "$JOBS" 2>/dev/null
  pkill -INT -f "$JOBS" 2>/dev/null
  for i in {1..30}; do pgrep -f "$JOBS" >/dev/null || break; sleep 2; done
  pkill -KILL -f "$JOBS" 2>/dev/null
  log "queue stopped${1:+ ($1)}"
}
case ${1:-} in
  start)
    if [[ ${2:-} != --force ]]; then
      h=$(date +%H)
      if (( 10#$h >= 6 && 10#$h < 23 )); then log "start skipped (outside 23-06, hour $h)"; exit 0; fi
    fi
    start ;;
  stop) stop ;;
  pause) mkdir -p ${FLAG:h}; touch $FLAG; stop "manual pause" ;;
  resume) rm -f $FLAG; start "manual resume" ;;
  *) print "usage: $0 start [--force]|stop|pause|resume" >&2; exit 2 ;;
esac
