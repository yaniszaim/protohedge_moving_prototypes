#!/bin/bash
# Exit when every Gate 2 decision-input job (gate2_input_jobs.txt) is done, or when a new FAILED line appears.
S="/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad"
ST="/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15/queue/status.txt"
f0=$(grep -c " FAILED " "$ST")
while true; do
  left=0
  while read -r n; do grep -q " done $n\$" "$ST" || left=$((left + 1)); done < "$S/gate2_input_jobs.txt"
  f=$(grep -c " FAILED " "$ST")
  if [ "$f" -gt "$f0" ]; then date; echo "new FAILED:"; grep " FAILED " "$ST" | tail -n $((f - f0)); exit 0; fi
  if [ "$left" -eq 0 ]; then date; echo "gate2-inputs-done"; tail -n 4 "$ST"; exit 0; fi
  sleep 600
done
