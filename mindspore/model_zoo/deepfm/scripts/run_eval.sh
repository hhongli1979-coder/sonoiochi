#!/bin/bash

export DEVICE_ID=$1
DATA_URL=$2
CHECKPOINT_PATH=$3
export SLOG_PRINT_TO_STDOUT=0

python -u eval.py \
    --dataset_path=$DATA_URL \
    --checkpoint_path=$CHECKPOINT_PATH > eval_output.log 2>&1 &