#!/bin/zsh
# Gate 1 SV (plan section 5; STAGE_LOG 2026-11-13 13:05): v15.py summarize --set dev, after backing up
# the summary files it overwrites. Prints the Gate 1 block and the SV plain k-means frontier per replicate.
set -e
R="/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15/summary"
S=/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad
TS=$(date +%Y%m%d-%H%M%S)
for f in summary_dev.json rows_dev.csv diagnostics.csv; do
  [ -f "$R/$f" ] && cp -p "$R/$f" "$R/${f%.*}_prev-$TS.${f##*.}"
done
cd "/Users/yaniszaim/deephedging moveable prototypes/v15"
/opt/anaconda3/envs/ph_tf213/bin/python v15.py summarize --set dev > "$S/summarize_dev_$TS.txt" 2>&1
grep -v "^WARNING\|oneDNN\|cpu_feature" "$S/summarize_dev_$TS.txt" | grep -E "^sv |Gate 1" | head -n 40
/opt/anaconda3/envs/ph_tf213/bin/python - "$R/summary_dev.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(json.dumps(d["gate1"], indent=1))
for c in d["conditions"]:
    if c["env"] == "sv" and not c["moving"] and not c["null"]:
        print(c["layer"], c["placement"], "K=%d" % c["k"], "n=%d" % c["n"], "mean %+.2f%%" % (100 * c["mean_rel_gap"]),
              {r: "%+.2f%%" % (100 * v) for r, v in c["rel_by_rep"].items()})
PY
ls -la "$R"
