#!/bin/bash
# V16 smoke test: every new code path, scratch root, 300 paths, 2 epochs
set -e
cd "/Users/yaniszaim/deephedging moveable prototypes/v16"
PY=/opt/anaconda3/envs/ph_tf213/bin/python
R=/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad/v16_smoke
O="--root $R --samples 300"
echo "== 1 banks (BS paper K10): pak, kcenter, tfk"; $PY v16.py bank --env bs --rep paper --kind pak --ks 10 --lams 0.5,1,2 $O
$PY v16.py bank --env bs --rep paper --kind kcenter --ks 10 $O
$PY v16.py bank --env bs --rep paper --kind tfk --ks 10 $O
echo "== 2 diagnose pak1 K10"; $PY v16.py diagnose --env bs --rep paper --placement pak1 --k 10 $O | tail -5
echo "== 3 train+evaluate fixed pak1 K10"; $PY v16.py train --env bs --rep paper --placement pak1 --k 10 --epochs 2 $O | tail -4
$PY v16.py evaluate --env bs --rep paper --placement pak1 --k 10 $O | tail -6
echo "== 4 SV moving kmeans K50 ls fw"; $PY v16.py train --env sv --rep paper --placement kmeans --k 50 --moving --step 0.1 --init ls --metric fw --epochs 2 $O | grep -i "LS init\|trainable\|weight_layout\|feature_weights\|best_val" | head
$PY v16.py evaluate --env sv --rep paper --placement kmeans --k 50 --moving --step 0.1 --init ls --metric fw $O | tail -8
echo "== 5 own-state bank + warm refit"; $PY v16.py snapbank --env sv --rep paper --kind own --k 50 --init ls --metric fw $O | tail -2
$PY v16.py train --env sv --rep paper --placement own --k 50 --init ls --metric fw --epochs 2 $O | grep -i "warm start\|trainable" | head -3
$PY v16.py evaluate --env sv --rep paper --placement own --k 50 --init ls --metric fw $O | tail -4
echo "== 6 tfk moving + tfown bank + refit"; $PY v16.py train --env bs --rep paper --placement tfk --k 10 --moving --step 0.1 --epochs 2 $O | tail -2
$PY v16.py evaluate --env bs --rep paper --placement tfk --k 10 --moving --step 0.1 $O | tail -3
$PY v16.py snapbank --env bs --rep paper --kind tfown --k 10 $O | tail -1
$PY v16.py train --env bs --rep paper --placement tfown --k 10 --epochs 2 $O | grep -i "warm start" | head -2
echo "== 7 c9: DH, bank, fixed arm"; $PY v16.py train-dh --env bs --rep c9 --epochs 2 $O | tail -2
$PY v16.py bank --env bs --rep c9 --kind kmeans --ks 10 $O | tail -1
$PY v16.py train --env bs --rep c9 --placement kmeans --k 10 --epochs 2 $O | tail -1
$PY v16.py evaluate --env bs --rep c9 --placement kmeans --k 10 $O | tail -4
echo "== 8 cost world k20-paper: DH, bank, fixed arm, delta-hedge world check"; $PY v16.py train-dh --env bs --rep k20-paper --epochs 2 $O | tail -1
$PY v16.py bank --env bs --rep k20-paper --kind kmeans --ks 10 $O | tail -1
$PY v16.py train --env bs --rep k20-paper --placement kmeans --k 10 --epochs 2 $O | tail -1
$PY v16.py evaluate --env bs --rep k20-paper --placement kmeans --k 10 $O | tail -4
echo "SMOKE OK"
