#!/bin/bash
# Compare `jobs` output of v15.py and the snapw candidate for every stage and Stage 4 flag combination,
# then compare snapfit on the development set with the official summary file.
S="/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad"
V="/Users/yaniszaim/deephedging moveable prototypes/v15"
PY=/opt/anaconda3/envs/ph_tf213/bin/python
cp "$S/v15_snapw_candidate.py" "$V/_v15_snapw_candidate.py"
cd "$V"
J() { "$PY" "$1" jobs "${@:2}" 2>/dev/null; }
fail=0
while IFS= read -r flags; do
  [ -z "$flags" ] && continue
  read -r -a F <<< "$flags"
  a=$(J v15.py "${F[@]}"); b=$(J _v15_snapw_candidate.py "${F[@]}")
  if [ "$a" == "$b" ] && [ -n "$a" ]; then echo "same ($(echo "$a" | wc -l | tr -d ' ') lines): $flags"; else echo "DIFFERENT or empty: $flags"; fail=1; fi
done <<'FLAGS'
--stage 1
--stage 1 --envs bs
--stage 2a --kstar bs:50
--stage 2b --kstar bs:50,sv:50 --step 0.1
--stage 3 --kstar bs:50,sv:50 --step 0.1
--stage 4 --kstar bs:50,sv:100
--stage 4 --kstar bs:50,sv:50 --step 0.1 --block30 add
--stage 4 --kstar bs:50 --step 0.1 --block30 only
--stage 4 --kstar bs:50,sv:50 --step 0.1 --block30 add --sv-k500
--stage 4 --kstar bs:50,sv:50 --step 0.1 --random-kstar
--stage 4 --kstar bs:50,sv:50 --step 0.1 --random-kstar --block30 add --sv-k500 --snap bs:50,sv:50,bs:30
--stage 4 --kstar bs:50,sv:50 --step 0.1 --random-kstar --block30 add --snap bs:50,bs:30
FLAGS
d=$(J _v15_snapw_candidate.py --stage 4 --kstar bs:50,sv:50 --step 0.1 --random-kstar --block30 add --snap bs:50,bs:30)
if [ "$d" == "$(cat "$S/stage4_decided.txt")" ]; then echo "candidate reproduces stage4_decided.txt"; else echo "DIFFERENT from stage4_decided.txt"; fail=1; fi
# snapfit (dev) via the candidate, written into the scratchpad, against the official summary
"$PY" - <<'PYEOF'
import argparse, json, pathlib, sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import _v15_snapw_candidate as c
OUT = pathlib.Path("/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad/preview/snapw_check")
OUT.mkdir(parents=True, exist_ok=True)
orig = c.repro.write_json
c.repro.write_json = lambda path, obj: orig(OUT / pathlib.Path(path).name, obj)
c.cmd_snapfit(argparse.Namespace(set="dev", step="0.1"))
a = json.load(open(OUT / "snapfit_dev.json"))
b = json.load(open(c.ROOT / "summary" / "snapfit_dev.json"))
print("snapfit dev identical to the official file:", a == b)
print("bank_path snapw:", c.bank_path("sv", "r4", "snapw", 50), "| snap:", c.bank_path("sv", "r4", "snap", 50))
PYEOF
rm -f "$V/_v15_snapw_candidate.py"; rm -rf "$V/__pycache__/_v15_snapw_candidate"*
ls "$V/__pycache__" 2>/dev/null | grep -i candidate || echo "no candidate bytecode left"
exit $fail
