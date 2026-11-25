#!/bin/bash
# usage: watch16.sh "name1,name2,..." LABEL [POLL_SECONDS]
# Exits (printing LABEL and the status tail) when every named job is done, or as soon as a NEW
# FAILED line appears anywhere in the V16 status file (printing it). Names may be empty: then it
# only watches for failures.
ST="/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v16/queue/status.txt"
NAMES="$1"; LABEL="$2"; POLL="${3:-600}"
touch "$ST"
f0=$(grep -c " FAILED " "$ST")
while true; do
  f=$(grep -c " FAILED " "$ST")
  if [ "$f" -gt "$f0" ]; then date; echo "NEW FAILED:"; grep " FAILED " "$ST" | tail -n $((f - f0)); exit 0; fi
  if [ -n "$NAMES" ]; then
    left=0
    IFS=',' read -ra arr <<< "$NAMES"
    for n in "${arr[@]}"; do grep -q " done $n\$" "$ST" || left=$((left + 1)); done
    if [ "$left" -eq 0 ]; then date; echo "$LABEL"; tail -n 4 "$ST"; exit 0; fi
  fi
  sleep "$POLL"
done
