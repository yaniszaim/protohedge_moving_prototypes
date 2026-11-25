#!/bin/zsh
# One encoder-free ProtoHedge arm (repro_variants.py) for one replicate,
# reusing the replicate's vanilla agent and prototype bank.
# Usage: run_variant.sh <variant weighted|plain> <env> <rep> [profile]
VARIANT=$1; ENV=$2; REP=$3; PROFILE=${4:-paper800}
HERE=${0:A:h}
PY=/opt/anaconda3/envs/ph_tf213/bin/python
LOG="$HERE/../.deephedging_real_runs/protohedge_repro_tf/$PROFILE/logs"
TAG=$([ "$VARIANT" = plain ] && echo php || echo phw)
cd "$HERE"
echo "$(date '+%F %T') start $VARIANT $ENV $REP" >> "$LOG/chain_status.txt"
$PY repro_variants.py train --variant $VARIANT --env $ENV --rep $REP --profile $PROFILE --threads 1 > "$LOG/${ENV}_${REP}_${TAG}.log" 2>&1 && \
$PY repro_variants.py evaluate --variant $VARIANT --env $ENV --rep $REP --profile $PROFILE --threads 1 > "$LOG/${ENV}_${REP}_${TAG}_eval.log" 2>&1 && \
echo "$(date '+%F %T') done $VARIANT $ENV $REP" >> "$LOG/chain_status.txt" || \
echo "$(date '+%F %T') FAILED $VARIANT $ENV $REP" >> "$LOG/chain_status.txt"
