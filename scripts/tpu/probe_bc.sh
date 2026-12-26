#!/bin/bash
# Probe for issue #7: stages B and C of the full run (same arguments as full.sh), starting from an existing stage-A
# teacher. Usage: probe_bc.sh <code_dir> <out_root> <teacher_best_dir>
CODE=$1; OUT=$2; TEACHER=$3; HERE=$(dirname $(readlink -f $0))
export WANDB_DISABLED=true COFI_WRAPPER=$HERE/log_wrapper.py COFI_L2_STEP=${COFI_L2_STEP:-301}
cd $CODE; mkdir -p $OUT
COMMON="--task_name MRPC --model_name_or_path bert-base-uncased --do_train --do_eval --max_seq_length 128 --per_device_eval_batch_size 32 --overwrite_output_dir --save_steps 0 --eval_steps 50 --evaluation_strategy steps --seed 57 --logging_steps 100"
echo "STAGE_B_START $(date -u +%FT%TZ) teacher=$TEACHER"
python3 $COFI_WRAPPER --output_dir $OUT/prune --ex_name MRPC_sparsity0.95 $COMMON \
  --per_device_train_batch_size 32 --learning_rate 2e-5 --reg_learning_rate 0.01 --num_train_epochs 100 \
  --pruning_type structured_heads+structured_mlp+hidden+layer --pretrained_pruned_model None --target_sparsity 0.95 \
  --freeze_embeddings --do_distill --do_layer_distill --distillation_path $TEACHER \
  --distill_ce_loss_alpha 0.1 --distill_loss_alpha 0.9 --distill_temp 2 --scheduler_type linear \
  --layer_distill_version 4 --prepruning_finetune_epochs 4 --lagrangian_warmup_epochs 20 --sparsity_epsilon 0.01 > $OUT/stageB.log 2>&1
echo "STAGE_B_EXIT $? $(date -u +%FT%TZ)"
python3 $COFI_WRAPPER --output_dir $OUT/ft --ex_name MRPC_sparsity0.95 $COMMON \
  --per_device_train_batch_size 64 --learning_rate 3e-5 --reg_learning_rate 0.01 --num_train_epochs 20 \
  --pruning_type None --pretrained_pruned_model $OUT/prune/best --target_sparsity 0.95 \
  --freeze_embeddings --do_distill --do_layer_distill --distillation_path $TEACHER \
  --distill_ce_loss_alpha 0.1 --distill_loss_alpha 0.9 --distill_temp 2 --scheduler_type none \
  --layer_distill_version 4 --prepruning_finetune_epochs 4 --lagrangian_warmup_epochs 20 > $OUT/stageC.log 2>&1
echo "STAGE_C_EXIT $? $(date -u +%FT%TZ)"
echo PROBE_DONE
