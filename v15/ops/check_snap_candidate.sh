#!/bin/bash
S="/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad"
D="/Users/yaniszaim/deephedging moveable prototypes/v15"
cp "$S/v15_snap_candidate.py" "$D/_v15_snap_candidate.py"
cd "$D" || exit 1
J() { /opt/anaconda3/envs/ph_tf213/bin/python _v15_snap_candidate.py jobs --stage 4 --step 0.1 "$@"; }
short() { sed 's#cd "/Users/yaniszaim/deephedging moveable prototypes/v15" && /opt/anaconda3/envs/ph_tf213/bin/python v15.py#…#g'; }
J --kstar bs:50,sv:100 | cmp - "$S/stage4_now.txt" && echo "default: identical"
J --kstar bs:50,sv:100 --block30 add | cmp - "$S/stage4_block30_add.txt" && echo "block30 add: identical"
J --kstar bs:50,sv:100 --block30 only | cmp - "$S/stage4_block30_only.txt" && echo "block30 only: identical"
J --kstar bs:50,sv:50 --block30 add --sv-k500 | cmp - "$S/stage4_add_sv500.txt" && echo "block30 add + sv-k500: identical"
J --kstar bs:50,sv:50 --random-kstar | cmp - "$S/stage4_random_kstar.txt" && echo "random-kstar: identical"
J --kstar bs:50,sv:50 --block30 add --sv-k500 --random-kstar | cmp - "$S/stage4_all_flags.txt" && echo "all flags: identical"
J --kstar bs:50,sv:50 --block30 add --sv-k500 --random-kstar --snap bs:50,sv:50,bs:30 > "$S/stage4_all_flags_snap.txt"
echo "--- with --snap bs:50,sv:50,bs:30: $(wc -l < "$S/stage4_all_flags.txt") -> $(wc -l < "$S/stage4_all_flags_snap.txt") lines"
diff "$S/stage4_all_flags.txt" "$S/stage4_all_flags_snap.txt" | grep '^[<>]' | cut -c1-2 | sort | uniq -c
grep -E '^(snapbank4|arm)-(bs|sv)-c1.*snap' "$S/stage4_all_flags_snap.txt" | short | cut -c1-400
echo "--- block30 only + snap bs:50,bs:30 (K* snap must not appear):"
J --kstar bs:50 --block30 only --snap bs:50,bs:30 | grep -c snap
echo "--- default + snap sv:50 only:"
J --kstar bs:50,sv:50 --snap sv:50 | grep snap | cut -f1 | head -n 3
/opt/anaconda3/envs/ph_tf213/bin/python _v15_snap_candidate.py extract-snap --help > /dev/null && echo "extract-snap parses"
rm -f "$D/_v15_snap_candidate.py"
ls "$D" | grep -c candidate
