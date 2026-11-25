#!/bin/zsh
# One reproduction chain: vanilla DH -> prototypes -> ProtoHedge -> evaluation.
# Usage: run_chain.sh <env bs|sv> <rep> <dh_threads> <ph_threads> [profile]
set -e
ENV=$1; REP=$2; TDH=$3; TPH=$4; PROFILE=${5:-paper800}
HERE=${0:A:h}
PY=/opt/anaconda3/envs/ph_tf213/bin/python
LOG="$HERE/../.deephedging_real_runs/protohedge_repro_tf/$PROFILE/logs"
mkdir -p "$LOG"
cd "$HERE"
echo "$(date '+%F %T') start $ENV $REP" >> "$LOG/chain_status.txt"
$PY repro.py train-dh --env $ENV --rep $REP --profile $PROFILE --threads $TDH > "$LOG/${ENV}_${REP}_dh.log" 2>&1
$PY repro.py extract  --env $ENV --rep $REP --profile $PROFILE --threads $TDH > "$LOG/${ENV}_${REP}_extract.log" 2>&1
$PY repro.py train-ph --env $ENV --rep $REP --profile $PROFILE --threads $TPH > "$LOG/${ENV}_${REP}_ph.log" 2>&1
$PY repro.py evaluate --env $ENV --rep $REP --profile $PROFILE --threads $TPH > "$LOG/${ENV}_${REP}_eval.log" 2>&1
echo "$(date '+%F %T') done $ENV $REP" >> "$LOG/chain_status.txt"
