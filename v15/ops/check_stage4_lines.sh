#!/bin/bash
S="/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad"
cd "/Users/yaniszaim/deephedging moveable prototypes/v15" || exit 1
J() { /opt/anaconda3/envs/ph_tf213/bin/python v15.py jobs --stage 4 --step 0.1 "$@"; }
short() { sed 's#cd "/Users/yaniszaim/deephedging moveable prototypes/v15" && /opt/anaconda3/envs/ph_tf213/bin/python v15.py#…#g'; }
J --kstar bs:50,sv:100 > "$S/chk_now.txt"; cmp "$S/chk_now.txt" "$S/stage4_now.txt" && echo "default: identical"
J --kstar bs:50,sv:100 --block30 add > "$S/chk_add.txt"; cmp "$S/chk_add.txt" "$S/stage4_block30_add.txt" && echo "block30 add: identical"
J --kstar bs:50,sv:100 --block30 only > "$S/chk_only.txt"; cmp "$S/chk_only.txt" "$S/stage4_block30_only.txt" && echo "block30 only: identical"
J --kstar bs:50,sv:50 --block30 add --sv-k500 > "$S/chk_500.txt"; cmp "$S/chk_500.txt" "$S/stage4_add_sv500.txt" && echo "block30 add + sv-k500: identical"
J --kstar bs:50,sv:100 --block30 only --random-kstar > "$S/chk_only_r.txt"; cmp "$S/chk_only_r.txt" "$S/stage4_block30_only.txt" && echo "block30 only + random-kstar: identical (no K* arms in 'only')"
J --kstar bs:50,sv:50 > "$S/chk_base50.txt"
J --kstar bs:50,sv:50 --random-kstar > "$S/stage4_random_kstar.txt"
echo "--- default vs --random-kstar at bs:50,sv:50: $(wc -l < "$S/chk_base50.txt") -> $(wc -l < "$S/stage4_random_kstar.txt") lines"
diff "$S/chk_base50.txt" "$S/stage4_random_kstar.txt" | grep '^[<>]' | cut -c1-2 | sort | uniq -c
diff "$S/chk_base50.txt" "$S/stage4_random_kstar.txt" | grep -E '(bs|sv)-c1' | short | cut -c1-330
J --kstar bs:50,sv:50 --block30 add --sv-k500 --random-kstar > "$S/stage4_all_flags.txt"
echo "--- all flags: $(wc -l < "$S/stage4_all_flags.txt") lines, $(grep -c '^arm-' "$S/stage4_all_flags.txt") arm fits, $(grep -c '^dh-' "$S/stage4_all_flags.txt") DH fits"
grep -E '^banks4-(bs|sv)-c1' "$S/stage4_all_flags.txt" | short
grep -E '^arm-(bs|sv)-c1' "$S/stage4_all_flags.txt" | cut -f1 | tr '\n' ' '; echo
