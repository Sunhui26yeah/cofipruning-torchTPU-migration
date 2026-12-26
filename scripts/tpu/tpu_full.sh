#!/bin/bash
# TPU full run: full.sh with the L2 harness (device audit / CPU-op audit / profiler at step 301 of each stage, eval counts),
# plus a sampler of tpu-info (duty cycle, HBM) and host RSS every 120 s. Usage: tpu_full.sh <code_dir> <out_root>
CODE=$1; OUT=$2; HERE=$(dirname $(readlink -f $0))
mkdir -p $OUT
export WANDB_DISABLED=true COFI_WRAPPER=$HERE/log_wrapper.py COFI_L2_STEP=${COFI_L2_STEP:-301}
( while true; do
    echo "=== $(date -u +%FT%TZ) $(date +%s)"
    tpu-info 2>&1 | grep -A3 -E "Duty Cycle" | tail -2
    ps -C python3 -o rss=,etimes=,args= | grep log_wrapper | awk '{print "RSS_KB", $1, "ETIME_S", $2}'
    sleep 120
  done ) > $OUT/utilization.log 2>&1 &
SAMPLER=$!
bash $HERE/full.sh $CODE $OUT > $OUT/driver.log 2>&1
kill $SAMPLER
cat $OUT/driver.log
echo TPU_FULL_DONE
