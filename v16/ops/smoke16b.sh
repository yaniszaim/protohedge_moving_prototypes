#!/bin/bash
cd "/Users/yaniszaim/deephedging moveable prototypes/v16"
PY=/opt/anaconda3/envs/ph_tf213/bin/python
R=/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad/v16_smoke
O="--root $R --samples 300"
F="WARNING\|oneDNN\|cpu_feature\|rebuild\|Tensorflow version\|RuntimeWarning\|return float\|ret = ret"
echo "== faithful (smoke pak1 K10)"; $PY v16.py faithful --env bs --rep paper --placement pak1 --k 10 $O 2>&1 | grep "x1a_top3_err\|x1c_self_err\|x1d_usage\|x1e_top1\|check_identity\|effective\|outside\|dist_to_real_median\|Error\|error"
echo "== faithful on a V15 c1 arm (snap K30): V15 weights in the V16 layer"; $PY v16.py faithful --env bs --rep c1 --placement snap --k 30 $O 2>&1 | grep "check_identity\|x1c_self_err\|outside\|dist_to_real_median\|\"U\"\|Error\|error"
echo "== resdiag (V15 banks, BS paper)"; $PY v16.py resdiag --env bs --rep paper --banks kmeans:10,kmeans:30,kmeans:100 $O 2>&1 | grep "R_norm\|Error\|error"
echo "== delta (k20-paper, paper)"; $PY v16.py delta --env bs --rep k20-paper $O 2>&1 | grep "minus\|Error"; $PY v16.py delta --env bs --rep paper $O 2>&1 | grep "minus\|Error"
echo "== mech (smoke SV moving ls fw)"; $PY v16.py mech --env sv --rep paper --placement kmeans --k 50 --moving --step 0.1 --init ls --metric fw $O 2>&1 | grep "percentile\|frac\|label_vs\|Error\|error"
echo "== jobs listing"; $PY v16.py jobs --blocks 2bs,2sv-banks,2select,2fix-bs,1,4bs,1select,1follow,2fix-sv,2static-select,2mov,4select,5dh | awk -F'\t' '{print $1}' | sed 's/-\(paper\|r[0-9]\|c[0-9]*\)-.*//' | sort | uniq -c
