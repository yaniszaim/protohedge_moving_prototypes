#!/bin/bash
# list pending job names in file order (not started), with deps
Q="/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15/queue"
awk -F'\t' 'NR==FNR { split($0,a," "); if (a[3]=="start"||a[3]=="FAILED") seen[a[4]]=1; next } { if (!($1 in seen)) print NR": "$1"\t["$2"]" }' "$Q/status.txt" "$Q/jobs.txt"
