#!/bin/zsh
# Night window for the 24/7 queue (D-039): run only 23:00-05:59, free the GPU memory by day.
#   queue-window.sh start   enable + load de.entropytrail.queue (only inside the window, so a
#                           23:00 call fired late by launchd after wake at daytime is skipped)
#   queue-window.sh stop    disable + unload the queue and stop a running job (SIGINT; the
#                           unfinished rollout or unit is redone next night)
# Called by the LaunchAgents de.entropytrail.queue-start (23:00) and -stop (06:00).
set -u
U=gui/$(id -u)
SVC=$U/de.entropytrail.queue
PLIST=$HOME/Library/LaunchAgents/de.entropytrail.queue.plist
log() { print "$(date '+%Y-%m-%dT%H:%M:%S') window: $*" >> $HOME/Library/Logs/entropytrail-queue.log }
case ${1:-} in
  start)
    h=$(date +%H)
    if (( 10#$h >= 6 && 10#$h < 23 )); then log "start skipped (outside 23-06, hour $h)"; exit 0; fi
    launchctl enable $SVC
    launchctl print $SVC >/dev/null 2>&1 || launchctl bootstrap $U $PLIST
    log "queue started" ;;
  stop)
    launchctl disable $SVC
    launchctl bootout $SVC 2>/dev/null
    pkill -INT -f "et (run-window|eval|rescore)" 2>/dev/null
    for i in {1..30}; do pgrep -f "et (run-window|eval|rescore)" >/dev/null || break; sleep 2; done
    pkill -KILL -f "et (run-window|eval|rescore)" 2>/dev/null
    log "queue stopped for the day" ;;
  *) print "usage: $0 start|stop" >&2; exit 2 ;;
esac
