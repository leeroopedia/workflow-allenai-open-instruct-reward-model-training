#!/bin/bash
# Launch distributed reward model training with Accelerate + DeepSpeed.
#
# Usage:
#   bash scripts/launch_distributed.sh
#   bash scripts/launch_distributed.sh --num_processes 8
#
# Customize by editing the training arguments below or passing them
# as additional arguments after the script.

set -euo pipefail

NUM_PROCESSES=${NUM_PROCESSES:-8}
DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-"config/deepspeed_zero3.json"}
CONFIG=${CONFIG:-"config/default.yaml"}

echo "============================================"
echo "Reward Model Training - Distributed Launch"
echo "============================================"
echo "  Processes: ${NUM_PROCESSES}"
echo "  DeepSpeed config: ${DEEPSPEED_CONFIG}"
echo "  Training config: ${CONFIG}"
echo "============================================"

accelerate launch \
    --mixed_precision bf16 \
    --num_processes "${NUM_PROCESSES}" \
    --use_deepspeed \
    --deepspeed_config_file "${DEEPSPEED_CONFIG}" \
    scripts/train.py \
    --config "${CONFIG}" \
    "$@"
