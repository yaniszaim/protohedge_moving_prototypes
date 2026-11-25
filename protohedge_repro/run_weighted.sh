#!/bin/zsh
# Weighted-distance ProtoHedge arm for one replicate.
# Usage: run_weighted.sh <env> <rep> <after_chain 0|1> [profile]
# Waits for the replicate's prototype bank (and, if after_chain=1, for the
# MLP chain to finish) before training, so it reuses the same vanilla agent
# and bank as the released-code arm.
ENV=$1; REP=$2; AFTER=$3; PROFILE=${4:-paper800}
HERE=${0:A:h}
PY=/opt/anaconda3/envs/ph_tf213/bin/python
ROOT="$HERE/../.deephedging_real_runs/protohedge_repro_tf/$PROFILE"
LOG="$ROOT/logs"
K=$([ "$ENV" = bs ] && echo 100 || echo 500)
BANK="$ROOT/$ENV/$REP/prototypes/prototypes_${ENV}_${K}.pkl"
until [ -f "$BANK" ] && [ -f "$ROOT/$ENV/$REP/prototypes/extraction.json" ]; do sleep 60; done
if [ "$AFTER" = 1 ]; then until grep -q "done $ENV $REP" "$LOG/chain_status.txt" 2>/dev/null; do sleep 60; done; fi
cd "$HERE"
echo "$(date '+%F %T') start weighted $ENV $REP" >> "$LOG/chain_status.txt"
$PY repro_variants.py train --env $ENV --rep $REP --profile $PROFILE --threads 1 > "$LOG/${ENV}_${REP}_phw.log" 2>&1 && \
$PY repro_variants.py evaluate --env $ENV --rep $REP --profile $PROFILE --threads 1 > "$LOG/${ENV}_${REP}_phw_eval.log" 2>&1 && \
echo "$(date '+%F %T') done weighted $ENV $REP" >> "$LOG/chain_status.txt" || \
echo "$(date '+%F %T') FAILED weighted $ENV $REP" >> "$LOG/chain_status.txt"
