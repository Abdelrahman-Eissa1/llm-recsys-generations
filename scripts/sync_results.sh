#!/usr/bin/env bash
# Copies the raw model answers to a backup folder every 5 minutes while a long run is going,
# so a run on a short-lived machine can be resumed elsewhere (the runner skips finished calls).
# Usage: bash scripts/sync_results.sh /path/to/backup_folder
DST=${1:-results/backup}
mkdir -p "$DST"
while true; do
  cp results/raw/*.jsonl "$DST"/ 2>/dev/null
  cp results/logs/queue.log "$DST"/ 2>/dev/null
  sleep 300
done
