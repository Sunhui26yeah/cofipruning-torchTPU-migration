#!/bin/bash
# TPU smoke attempt: (1) smoke.sh with the L2 harness and an HLO dump whose file count is sampled every 5 s;
# (2) the same smoke with TORCH_TPU_ENABLE_DEBUG_CHECKS=1. Usage: tpu_smoke.sh <code_dir> <out_root>
CODE=$1; OUT=$2; HERE=$(dirname $(readlink -f $0))
mkdir -p $OUT
export WANDB_DISABLED=true COFI_WRAPPER=$HERE/log_wrapper.py COFI_L2_STEP=${COFI_L2_STEP:-151}
DUMP=$OUT/hlo_dump; mkdir -p $DUMP
( while true; do echo "$(date +%s) $(ls $DUMP 2>/dev/null | grep -c after_optimizations.txt)"; sleep 5; done ) > $OUT/hlo_count.txt &
SAMPLER=$!
XLA_FLAGS="--xla_dump_hlo_as_text --xla_dump_to=$DUMP" bash $HERE/smoke.sh $CODE $OUT/main > $OUT/driver_main.log 2>&1
kill $SAMPLER
cat $OUT/driver_main.log
TORCH_TPU_ENABLE_DEBUG_CHECKS=1 COFI_L2_STEP= bash $HERE/smoke.sh $CODE $OUT/debug > $OUT/driver_debug.log 2>&1
cat $OUT/driver_debug.log
echo TPU_SMOKE_DONE
