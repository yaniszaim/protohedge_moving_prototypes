#!/bin/bash
# usage: watch_jobs.sh NAMES_FILE LABEL [POLL_SECONDS]
# Exit when every job named in NAMES_FILE is done (prints LABEL), or as soon as a new FAILED line appears.
S="/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad"
ST="/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15/queue/status.txt"
NAMES="$1"; LABEL="$2"; POLL="${3:-600}"
f0=$(grep -c " FAILED " "$ST")
while true; do
  left=0
  while read -r n; do [ -z "$n" ] && continue; grep -q " done $n\$" "$ST" || left=$((left + 1)); done < "$NAMES"
  f=$(grep -c " FAILED " "$ST")
  if [ "$f" -gt "$f0" ]; then date; echo "new FAILED:"; grep " FAILED " "$ST" | tail -n $((f - f0)); exit 0; fi
  if [ "$left" -eq 0 ]; then date; echo "$LABEL"; tail -n 4 "$ST"; exit 0; fi
  sleep "$POLL"
done
